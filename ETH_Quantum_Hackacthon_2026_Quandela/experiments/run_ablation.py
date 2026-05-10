"""
Photo Fridge — multi-seed swap-harness ablation runner.

Trains three models for N_SEEDS independent seeds each:
  1. C_PINN          — flat classical PINN, the strong absolute baseline
  2. Q_PINN          — MerLin sandwich with quantum middle (the candidate)
  3. Matched MLP     — same sandwich, classical MLP middle (the control)

Outputs (all relative to repo root):
  results/pred_<model>_seed<NN>_e<E>_grid<NX>x<NT>.csv  per-seed prediction grid
  results/metrics_all.csv                                per-seed metrics (30 rows)
  results/metrics_summary.csv                            per-model mean / std
  artifacts/<model>_pred.png                             mean prediction (themed)
  artifacts/<model>_err.png                              mean error map (themed)
  artifacts/ground_truth.png                             analytic truth (themed)
  artifacts/results.json                                 summary used by dashboard
  artifacts/results.js                                   window.RESULTS for dashboard
"""
from __future__ import annotations
import csv, json, time, math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import merlin as ML

# ---------------------------- config ----------------------------
N_SEEDS = 5
EPOCHS = 5000
GRID_NX = 60
GRID_NT = 60
ALPHA = 0.1

torch.set_default_dtype(torch.float32)
DEVICE = torch.device("cpu")  # MerLin 0.3.x has CPU-only quirks
DTYPE = torch.float32

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"
ARTIFACTS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

# ---------------------------- Photo Fridge theme ----------------------------
YELLOW = "#FFCD00"
YELLOW_DEEP = "#E6B800"
INK = "#0B0B0E"
GREY1 = "#6E6E76"
GREY3 = "#ECECEE"
WHITE = "#FFFFFF"

# Sequential: white → soft yellow → yellow → deep yellow → ink (for predictions in [0,1])
pf_seq = LinearSegmentedColormap.from_list(
    "pf_seq", [WHITE, "#FFF4B8", YELLOW, YELLOW_DEEP, "#5C4F0E", INK]
)
# Diverging: ink ← grey ← white → yellow → deep yellow (for signed errors)
pf_div = LinearSegmentedColormap.from_list(
    "pf_div", [INK, "#3A3A3F", "#9C9CA3", WHITE, YELLOW, YELLOW_DEEP]
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "DejaVu Sans", "Arial"],
    "axes.titleweight": "bold",
    "axes.titlesize": 11,
    "axes.titlecolor": INK,
    "axes.labelsize": 10,
    "axes.labelcolor": GREY1,
    "axes.edgecolor": GREY3,
    "axes.linewidth": 0.8,
    "xtick.color": GREY1,
    "ytick.color": GREY1,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": False,
    "savefig.facecolor": WHITE,
    "savefig.dpi": 130,
})

FAMILY_COLOR = {"classical": INK, "quantum": YELLOW, "control": GREY1}

# How many of each model's trainable params are *photonic* (quantum) — the rest are classical.
# Used by the dashboard's Classical-vs-Quantum bar chart.
QUANTUM_PARAMS = {"classical_mlp": 0, "merlin_qpinn": 40, "matched_mlp": 0}


def build_blocks(slug: str, params_info: dict) -> list:
    """Return ordered list of {name, params, type} blocks for the dashboard chart."""
    bd = params_info.get("breakdown")
    if slug == "classical_mlp":
        return [{"name": "flat MLP", "params": params_info["total"], "type": "classical"}]
    if slug == "merlin_qpinn":
        return [
            {"name": "feature_map",  "params": bd["feature_map"], "type": "classical"},
            {"name": "MerLin layer", "params": bd["middle"],      "type": "quantum"},
            {"name": "readout",      "params": bd["readout"],     "type": "classical"},
        ]
    if slug == "matched_mlp":
        return [
            {"name": "feature_map",     "params": bd["feature_map"], "type": "classical"},
            {"name": "tiny MLP middle", "params": bd["middle"],      "type": "classical"},
            {"name": "readout",         "params": bd["readout"],     "type": "classical"},
        ]
    # fallback (single classical block)
    return [{"name": slug, "params": params_info["total"], "type": "classical"}]


# ---------------------------- problem ----------------------------
def exact_u(x, t):
    return torch.exp(-ALPHA * math.pi**2 * t) * torch.sin(math.pi * x)


def sample_interior(n):
    x = torch.rand(n, 1, device=DEVICE, dtype=DTYPE)
    t = torch.rand(n, 1, device=DEVICE, dtype=DTYPE)
    xt = torch.cat([x, t], dim=1)
    xt.requires_grad_(True)
    return xt


def sample_initial(n):
    x = torch.rand(n, 1, device=DEVICE, dtype=DTYPE)
    return torch.cat([x, torch.zeros_like(x)], dim=1)


def sample_boundary(n):
    half = n // 2
    t = torch.rand(n, 1, device=DEVICE, dtype=DTYPE)
    x0 = torch.zeros(half, 1, device=DEVICE, dtype=DTYPE)
    x1 = torch.ones(n - half, 1, device=DEVICE, dtype=DTYPE)
    x = torch.cat([x0, x1], dim=0)
    return torch.cat([x, t], dim=1)


def grads(y, x):
    return torch.autograd.grad(
        y, x, grad_outputs=torch.ones_like(y),
        create_graph=True, retain_graph=True,
    )[0]


# ---------------------------- swap harness ----------------------------
class HeatPINN(nn.Module):
    def __init__(self, middle_block, feature_size: int = 4, hidden: int = 16):
        super().__init__()
        self.feature_map = nn.Sequential(
            nn.Linear(2, hidden), nn.Tanh(),
            nn.Linear(hidden, feature_size),
        )
        self.middle = middle_block
        self.readout = nn.Sequential(
            nn.Linear(feature_size, hidden), nn.Tanh(),
            nn.Linear(hidden, 2),
        )

    def forward(self, xt):
        x = xt[:, 0:1]
        z = self.feature_map(xt)
        q = self.middle(z)
        out = self.readout(q)
        u = x * (1.0 - x) * out[:, 0:1]
        ux_hat = out[:, 1:2]
        return u, ux_hat


class MatchedMLPBlock(nn.Module):
    """Tiny classical 4 -> 4 -> 4 MLP, ~40 params, matches the MerLin layer."""
    def __init__(self, dim: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim), nn.Tanh(),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return self.net(x)


class FlatMLPPINN(nn.Module):
    def __init__(self, hidden: int = 32, depth: int = 4):
        super().__init__()
        layers = [nn.Linear(2, hidden), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, xt):
        return self.net(xt)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ---------------------------- training ----------------------------
def train_sandwich(model, *, epochs=EPOCHS, lr=1e-2, n_f=64, n_i=64, n_b=64,
                   lambda_f=1.0, lambda_c=0.1, lambda_i=10.0, lambda_b=1.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    history = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        xt_f = sample_interior(n_f); xt_i = sample_initial(n_i); xt_b = sample_boundary(n_b)
        u_f, ux_hat = model(xt_f)
        gu = grads(u_f, xt_f); u_x = gu[:, 0:1]; u_t = gu[:, 1:2]
        gux = grads(ux_hat, xt_f); ux_hat_x = gux[:, 0:1]
        r_f = u_t - ALPHA * ux_hat_x
        r_c = u_x - ux_hat
        u_i, _ = model(xt_i); xi = xt_i[:, 0:1]; ti = xt_i[:, 1:2]
        u_b, _ = model(xt_b)
        loss = (lambda_f * mse(r_f, torch.zeros_like(r_f))
                + lambda_c * mse(r_c, torch.zeros_like(r_c))
                + lambda_i * mse(u_i, exact_u(xi, ti))
                + lambda_b * mse(u_b, torch.zeros_like(u_b)))
        loss.backward()
        opt.step()
        if ep == 1 or ep % 25 == 0:
            history.append([ep, float(loss.item())])
    return history, time.time() - t0


def train_flat(model, *, epochs=EPOCHS, lr=1e-3, n_f=256, n_i=128, n_b=128,
               lambda_pde=1.0, lambda_ic=10.0, lambda_bc=10.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    history = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        xt_f = sample_interior(n_f); xt_i = sample_initial(n_i); xt_b = sample_boundary(n_b)
        u = model(xt_f)
        g = grads(u, xt_f); u_x = g[:, 0:1]; u_t = g[:, 1:2]
        g2 = grads(u_x, xt_f); u_xx = g2[:, 0:1]
        r = u_t - ALPHA * u_xx
        u_i = model(xt_i); xi = xt_i[:, 0:1]; ti = xt_i[:, 1:2]
        u_b = model(xt_b)
        loss = (lambda_pde * mse(r, torch.zeros_like(r))
                + lambda_ic * mse(u_i, exact_u(xi, ti))
                + lambda_bc * mse(u_b, torch.zeros_like(u_b)))
        loss.backward()
        opt.step()
        if ep == 1 or ep % 25 == 0:
            history.append([ep, float(loss.item())])
    return history, time.time() - t0


# ---------------------------- evaluation ----------------------------
def predict_grid(model, kind: str, nx=GRID_NX, nt=GRID_NT):
    x = torch.linspace(0, 1, nx, device=DEVICE, dtype=DTYPE).reshape(-1, 1)
    t = torch.linspace(0, 1, nt, device=DEVICE, dtype=DTYPE).reshape(-1, 1)
    X, T = torch.meshgrid(x.squeeze(), t.squeeze(), indexing="ij")
    xt = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)
    with torch.no_grad():
        if kind == "sandwich":
            u_pred, _ = model(xt)
        else:
            u_pred = model(xt)
    u_pred = u_pred.reshape(nx, nt).cpu().numpy()
    u_true = exact_u(X, T).cpu().numpy()
    rel_l2 = float(np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true))
    max_abs = float(np.max(np.abs(u_pred - u_true)))
    return X.cpu().numpy(), T.cpu().numpy(), u_pred, u_true, rel_l2, max_abs


def pde_residual_true(model, kind: str, n: int = 2000):
    xt = sample_interior(n)
    if kind == "sandwich":
        u, _ = model(xt)
    else:
        u = model(xt)
    g = grads(u, xt); u_x = g[:, 0:1]; u_t = g[:, 1:2]
    g2 = grads(u_x, xt); u_xx = g2[:, 0:1]
    r = (u_t - ALPHA * u_xx).detach()
    return float(r.abs().mean()), float(r.abs().max())


# ---------------------------- I/O ----------------------------
def csv_pred_path(slug: str, seed: int) -> Path:
    return RESULTS / f"pred_{slug}_seed{seed:02d}_e{EPOCHS}_grid{GRID_NX}x{GRID_NT}.csv"


def save_pred_csv(path: Path, X, T, u_pred):
    flatX, flatT, flatU = X.reshape(-1), T.reshape(-1), u_pred.reshape(-1)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "t", "u_pred"])
        for xi, ti, ui in zip(flatX, flatT, flatU):
            w.writerow([f"{float(xi):.6f}", f"{float(ti):.6f}", f"{float(ui):.6e}"])


# ---------------------------- plotting ----------------------------
def _polish_axes(ax):
    for spine in ax.spines.values():
        spine.set_color(GREY3)
    ax.tick_params(colors=GREY1)


def save_pred_png(slug: str, name: str, X, T, u_mean):
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    im = ax.contourf(T, X, u_mean, levels=30, cmap=pf_seq, vmin=0, vmax=1)
    ax.set_xlabel("t"); ax.set_ylabel("x")
    ax.set_title(f"{name} — mean prediction (n={N_SEEDS})", color=INK, pad=10)
    _polish_axes(ax)
    cbar = plt.colorbar(im, ax=ax)
    cbar.outline.set_edgecolor(GREY3)
    cbar.ax.tick_params(colors=GREY1)
    plt.tight_layout()
    fig.savefig(ARTIFACTS / f"{slug}_pred.png")
    plt.close(fig)


def save_err_png(slug: str, name: str, X, T, u_mean, u_true, vmax: float | None = None):
    err = u_mean - u_true
    if vmax is None:
        vmax = max(np.abs(err).max(), 1e-9)
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    im = ax.contourf(T, X, err, levels=30, cmap=pf_div, vmin=-vmax, vmax=vmax)
    ax.set_xlabel("t"); ax.set_ylabel("x")
    ax.set_title(f"{name} — error (mean − truth)", color=INK, pad=10)
    _polish_axes(ax)
    cbar = plt.colorbar(im, ax=ax)
    cbar.outline.set_edgecolor(GREY3)
    cbar.ax.tick_params(colors=GREY1)
    plt.tight_layout()
    fig.savefig(ARTIFACTS / f"{slug}_err.png")
    plt.close(fig)


def save_truth_png(X, T, u_true):
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    im = ax.contourf(T, X, u_true, levels=30, cmap=pf_seq, vmin=0, vmax=1)
    ax.set_xlabel("t"); ax.set_ylabel("x")
    ax.set_title("Analytic ground truth — u(x,t) = e^(−απ²t) sin(πx)", color=INK, pad=10)
    _polish_axes(ax)
    cbar = plt.colorbar(im, ax=ax)
    cbar.outline.set_edgecolor(GREY3)
    cbar.ax.tick_params(colors=GREY1)
    plt.tight_layout()
    fig.savefig(ARTIFACTS / "ground_truth.png")
    plt.close(fig)


# ---------------------------- main ----------------------------
def main():
    SPECS = [
        ("classical_mlp", "C_PINN", "classical",
            lambda: FlatMLPPINN(),
            train_flat, "flat"),
        ("merlin_qpinn",  "Q_PINN", "quantum",
            lambda: HeatPINN(ML.QuantumLayer.simple(input_size=4, output_size=4)),
            train_sandwich, "sandwich"),
        ("matched_mlp",   "Matched MLP", "control",
            lambda: HeatPINN(MatchedMLPBlock()),
            train_sandwich, "sandwich"),
    ]

    # ground-truth grid for plotting + reference
    x = torch.linspace(0, 1, GRID_NX, device=DEVICE, dtype=DTYPE).reshape(-1, 1)
    t = torch.linspace(0, 1, GRID_NT, device=DEVICE, dtype=DTYPE).reshape(-1, 1)
    X, T = torch.meshgrid(x.squeeze(), t.squeeze(), indexing="ij")
    Xn = X.cpu().numpy(); Tn = T.cpu().numpy()
    u_true = exact_u(X, T).cpu().numpy()
    save_truth_png(Xn, Tn, u_true)

    metrics = []                     # one row per (model, seed)
    pred_stack = defaultdict(list)   # slug -> list[u_pred]
    history_stack = defaultdict(list)
    params_info = {}
    u_mean_stack = {}                # slug -> (name, mean prediction grid) for shared-vmax error rendering

    for slug, name, family, build, train_fn, kind in SPECS:
        print(f"\n=== {name} ({slug}) — {N_SEEDS} seeds ===")
        for seed in range(N_SEEDS):
            torch.manual_seed(seed); np.random.seed(seed)
            model = build()

            if isinstance(model, HeatPINN):
                bd = {
                    "feature_map": n_params(model.feature_map),
                    "middle":      n_params(model.middle),
                    "readout":     n_params(model.readout),
                }
                total = sum(bd.values())
            else:
                bd = None
                total = n_params(model)
            if seed == 0:
                params_info[slug] = {"total": total, "breakdown": bd}

            history, tt = train_fn(model)
            X_, T_, u_pred, _, rel_l2, max_abs = predict_grid(model, kind)
            res_mean, res_max = pde_residual_true(model, kind)

            pred_stack[slug].append(u_pred)
            history_stack[slug].append(history)
            save_pred_csv(csv_pred_path(slug, seed), X_, T_, u_pred)

            metrics.append({
                "model": slug, "name": name, "family": family, "seed": seed,
                "params": total, "rel_l2": rel_l2, "max_abs": max_abs,
                "pde_res_mean": res_mean, "pde_res_max": res_max,
                "train_time_s": tt, "epochs": EPOCHS,
            })
            print(f"  seed {seed:02d} | rel_l2={rel_l2:.4e}  max_abs={max_abs:.4e}  "
                  f"res_mean={res_mean:.4e}  t={tt:.2f}s")

    # ---------------- aggregate ----------------
    summary = {}
    for slug, name, family, *_ in SPECS:
        rows = [m for m in metrics if m["model"] == slug]

        def agg(key):
            vals = np.array([r[key] for r in rows], dtype=float)
            return float(vals.mean()), float(vals.std(ddof=1))

        rel_l2_m,   rel_l2_s   = agg("rel_l2")
        max_abs_m,  max_abs_s  = agg("max_abs")
        res_mean_m, res_mean_s = agg("pde_res_mean")
        res_max_m,  res_max_s  = agg("pde_res_max")
        time_m,     time_s     = agg("train_time_s")

        u_mean = np.mean(pred_stack[slug], axis=0)
        save_pred_png(slug, name, Xn, Tn, u_mean)
        # Defer error-map rendering until we know the shared vmax across all models
        u_mean_stack[slug] = (name, u_mean)

        ep_to_vals = defaultdict(list)
        for h in history_stack[slug]:
            for ep, v in h:
                ep_to_vals[ep].append(v)
        mean_curve = sorted([[ep, float(np.mean(vs))] for ep, vs in ep_to_vals.items()])

        params_with_split = dict(params_info[slug])
        params_with_split["quantum_params"] = QUANTUM_PARAMS.get(slug, 0)
        params_with_split["classical_params"] = params_with_split["total"] - params_with_split["quantum_params"]
        params_with_split["blocks"] = build_blocks(slug, params_info[slug])
        params_with_split["blocks"] = build_blocks(slug, params_info[slug])

        summary[slug] = {
            "id": slug, "name": name, "family": family,
            "color": FAMILY_COLOR[family],
            "params": params_with_split,
            "rel_l2":      {"mean": rel_l2_m,   "std": rel_l2_s,   "n_seeds": N_SEEDS},
            "max_abs":     {"mean": max_abs_m,  "std": max_abs_s,  "n_seeds": N_SEEDS},
            "pde_residual": {"mean": res_mean_m, "std": res_mean_s,
                              "max": res_max_m, "max_std": res_max_s,
                              "n_seeds": N_SEEDS},
            "training": {
                "time_s": {"mean": time_m, "std": time_s},
                "epochs": EPOCHS, "device": str(DEVICE),
                "curve_mean": mean_curve,
            },
            "artifacts": {
                "pred": f"artifacts/{slug}_pred.png",
                "err":  f"artifacts/{slug}_err.png",
            },
        }

    # ---------------- error maps with shared vmax ----------------
    if u_mean_stack:
        global_vmax = max(np.abs(um - u_true).max() for _, um in u_mean_stack.values())
        global_vmax = float(max(global_vmax, 1e-9))
        print(f"\nshared error-map vmax = ±{global_vmax:.4e}")
        for slug, (nm, um) in u_mean_stack.items():
            save_err_png(slug, nm, Xn, Tn, um, u_true, vmax=global_vmax)

    # ---------------- save metrics CSVs ----------------
    metrics_all = RESULTS / "metrics_all.csv"
    with open(metrics_all, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "name", "family", "seed", "params",
                    "rel_l2", "max_abs", "pde_res_mean", "pde_res_max",
                    "train_time_s", "epochs"])
        for m in metrics:
            w.writerow([m["model"], m["name"], m["family"], m["seed"], m["params"],
                        f"{m['rel_l2']:.6e}", f"{m['max_abs']:.6e}",
                        f"{m['pde_res_mean']:.6e}", f"{m['pde_res_max']:.6e}",
                        f"{m['train_time_s']:.4f}", m["epochs"]])
    print(f"\nSaved {metrics_all}")

    metrics_summary = RESULTS / "metrics_summary.csv"
    with open(metrics_summary, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "name", "family", "n_seeds", "params",
                    "rel_l2_mean", "rel_l2_std",
                    "max_abs_mean", "max_abs_std",
                    "pde_res_mean", "pde_res_std",
                    "train_time_mean_s", "train_time_std_s"])
        for slug, name, family, *_ in SPECS:
            s = summary[slug]
            w.writerow([slug, name, family, N_SEEDS, s["params"]["total"],
                        f"{s['rel_l2']['mean']:.6e}",   f"{s['rel_l2']['std']:.6e}",
                        f"{s['max_abs']['mean']:.6e}",  f"{s['max_abs']['std']:.6e}",
                        f"{s['pde_residual']['mean']:.6e}", f"{s['pde_residual']['std']:.6e}",
                        f"{s['training']['time_s']['mean']:.4f}",
                        f"{s['training']['time_s']['std']:.4f}"])
    print(f"Saved {metrics_summary}")

    # ---------------- save results.json + results.js ----------------
    rj = ARTIFACTS / "results.json"
    with open(rj, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {rj}")

    rjs = ARTIFACTS / "results.js"
    arr = list(summary.values())
    with open(rjs, "w") as f:
        f.write("// Auto-generated by experiments/run_ablation.py — do not edit by hand.\n")
        f.write(f"window.RESULTS = {json.dumps(arr, indent=2)};\n")
    print(f"Saved {rjs}")


if __name__ == "__main__":
    main()
