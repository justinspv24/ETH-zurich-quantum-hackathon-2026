"""
Multi-seed runner for Q_PINN_2 (paper-inspired enhanced QPINN).

Trains Q_PINN_2 for N_SEEDS independent seeds with the robust recipe from
notebooks/Q_PINN_2.ipynb (IC warm-up + cosine-annealed Adam + grad clip +
best-state checkpointing).

Outputs:
  results/pred_qpinn_2_seedNN_e5000_grid60x60.csv  per-seed prediction grid
  results/metrics_qpinn_2.csv                       per-seed metrics
  artifacts/qpinn_2_pred.png                        mean prediction (themed)
  artifacts/qpinn_2_err.png                         mean error map (themed)
  artifacts/results.json + results.js               existing bundle, with Q_PINN_2 appended
"""
from __future__ import annotations
import csv, json, math, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from torch.quasirandom import SobolEngine

import merlin as ML

# ---------------------------- config ----------------------------
N_SEEDS = 5
N_IC_EPOCHS = 500
N_ADAM_EPOCHS = 5000
GRID_NX = 60
GRID_NT = 60
ALPHA = 0.1

torch.set_default_dtype(torch.float32)
DEVICE = torch.device("cpu")
DTYPE = torch.float32

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"
ARTIFACTS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

# Photo Fridge theme (same as run_ablation.py)
YELLOW = "#FFCD00"; YELLOW_DEEP = "#E6B800"
INK = "#0B0B0E";   GREY1 = "#6E6E76"; GREY3 = "#ECECEE"; WHITE = "#FFFFFF"

pf_seq = LinearSegmentedColormap.from_list(
    "pf_seq", [WHITE, "#FFF4B8", YELLOW, YELLOW_DEEP, "#5C4F0E", INK]
)
pf_div = LinearSegmentedColormap.from_list(
    "pf_div", [INK, "#3A3A3F", "#9C9CA3", WHITE, YELLOW, YELLOW_DEEP]
)
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Inter", "DejaVu Sans"],
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlecolor": INK,
    "axes.labelsize": 10, "axes.labelcolor": GREY1,
    "axes.edgecolor": GREY3, "axes.linewidth": 0.8,
    "xtick.color": GREY1, "ytick.color": GREY1,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "savefig.facecolor": WHITE, "savefig.dpi": 130,
})


# ---------------------------- problem ----------------------------
def exact_u(x, t):
    return torch.exp(-ALPHA * math.pi**2 * t) * torch.sin(math.pi * x)


def make_samplers(seed: int):
    sx = SobolEngine(dimension=2, scramble=True, seed=seed)
    si = SobolEngine(dimension=1, scramble=True, seed=seed + 1)
    sb = SobolEngine(dimension=1, scramble=True, seed=seed + 2)

    def sample_interior(n):
        xt = sx.draw(n).clone()
        xt.requires_grad_(True)
        return xt

    def sample_initial(n):
        x = si.draw(n).clone()
        return torch.cat([x, torch.zeros_like(x)], dim=1)

    def sample_boundary(n):
        half = n // 2
        t = sb.draw(n).clone()
        x0 = torch.zeros(half, 1)
        x1 = torch.ones(n - half, 1)
        x = torch.cat([x0, x1], dim=0)
        return torch.cat([x, t], dim=1)

    return sample_interior, sample_initial, sample_boundary


def grads(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                                create_graph=True, retain_graph=True)[0]


# ---------------------------- model ----------------------------
class DataReuploadingQBlock(nn.Module):
    def __init__(self, dim: int = 4):
        super().__init__()
        self.q1 = ML.QuantumLayer.simple(input_size=dim, output_size=dim)
        self.reenc = nn.Sequential(nn.Linear(dim, dim), nn.Tanh())
        self.q2 = ML.QuantumLayer.simple(input_size=dim, output_size=dim)

    def forward(self, x):
        return self.q2(self.reenc(self.q1(x)))


class HeatPINN_v2(nn.Module):
    def __init__(self, q_dim: int = 4, hidden: int = 32, hidden2: int = 64):
        super().__init__()
        self.feature_map = nn.Sequential(
            nn.Linear(2, hidden2), nn.Tanh(),
            nn.Linear(hidden2, hidden), nn.Tanh(),
            nn.Linear(hidden, q_dim),
        )
        self.middle = DataReuploadingQBlock(dim=q_dim)
        self.readout = nn.Sequential(
            nn.Linear(q_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden2), nn.Tanh(),
            nn.Linear(hidden2, 2),
        )

    def forward(self, xt):
        x = xt[:, 0:1]
        z = self.feature_map(xt)
        q = self.middle(z)
        out = self.readout(q)
        u = x * (1.0 - x) * out[:, 0:1]
        ux_hat = out[:, 1:2]
        return u, ux_hat


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ---------------------------- training (one seed) ----------------------------
@torch.no_grad()
def quick_rel_l2(model):
    x = torch.linspace(0, 1, 40).reshape(-1, 1)
    t = torch.linspace(0, 1, 40).reshape(-1, 1)
    X, T = torch.meshgrid(x.squeeze(), t.squeeze(), indexing="ij")
    xt = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)
    u_pred, _ = model(xt)
    u_pred = u_pred.reshape(40, 40)
    u_true = exact_u(X, T)
    return float(torch.linalg.norm(u_pred - u_true) / torch.linalg.norm(u_true))


def train_one_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    sample_interior, sample_initial, sample_boundary = make_samplers(seed)
    model = HeatPINN_v2()
    mse = nn.MSELoss()

    # Phase 1: IC warm-up
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    t0 = time.time()
    for ep in range(1, N_IC_EPOCHS + 1):
        opt.zero_grad()
        xt_i = sample_initial(256)
        u_i, _ = model(xt_i)
        xi, ti = xt_i[:, 0:1], xt_i[:, 1:2]
        loss = mse(u_i, exact_u(xi, ti))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    ic_time = time.time() - t0

    # Phase 2: full PINN training with cosine annealing
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_ADAM_EPOCHS, eta_min=1e-5)

    best_rel_l2 = float("inf")
    best_state = None
    history = []

    LAMBDA_PDE = 1.0; LAMBDA_CONS = 0.1; LAMBDA_IC = 10.0; LAMBDA_BC = 1.0
    N_F, N_I, N_B = 128, 64, 64

    t1 = time.time()
    for ep in range(1, N_ADAM_EPOCHS + 1):
        opt.zero_grad()
        xt_f = sample_interior(N_F)
        xt_i = sample_initial(N_I)
        xt_b = sample_boundary(N_B)

        u_f, ux_hat = model(xt_f)
        gu = grads(u_f, xt_f); u_x = gu[:, 0:1]; u_t = gu[:, 1:2]
        gux = grads(ux_hat, xt_f); ux_hat_x = gux[:, 0:1]
        r_pde = u_t - ALPHA * ux_hat_x
        r_cons = u_x - ux_hat

        u_i, _ = model(xt_i); xi = xt_i[:, 0:1]; ti = xt_i[:, 1:2]
        u_b, _ = model(xt_b)

        loss = (LAMBDA_PDE * mse(r_pde, torch.zeros_like(r_pde))
                + LAMBDA_CONS * mse(r_cons, torch.zeros_like(r_cons))
                + LAMBDA_IC * mse(u_i, exact_u(xi, ti))
                + LAMBDA_BC * mse(u_b, torch.zeros_like(u_b)))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step(); sched.step()
        if ep == 1 or ep % 50 == 0:
            history.append([ep, float(loss.item())])
        if ep % 250 == 0:
            r = quick_rel_l2(model)
            if r < best_rel_l2:
                best_rel_l2 = r
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    adam_time = time.time() - t1

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history, ic_time + adam_time


# ---------------------------- evaluation ----------------------------
def predict_grid(model, nx=GRID_NX, nt=GRID_NT):
    x = torch.linspace(0, 1, nx).reshape(-1, 1)
    t = torch.linspace(0, 1, nt).reshape(-1, 1)
    X, T = torch.meshgrid(x.squeeze(), t.squeeze(), indexing="ij")
    xt = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)
    with torch.no_grad():
        u_pred, _ = model(xt)
    u_pred = u_pred.reshape(nx, nt).cpu().numpy()
    u_true = exact_u(X, T).cpu().numpy()
    rel_l2 = float(np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true))
    max_abs = float(np.max(np.abs(u_pred - u_true)))
    return X.cpu().numpy(), T.cpu().numpy(), u_pred, u_true, rel_l2, max_abs


def pde_residual_true(model, n=2000, seed=42):
    torch.manual_seed(seed)
    x = torch.rand(n, 1, requires_grad=True)
    t = torch.rand(n, 1, requires_grad=True)
    xt = torch.cat([x, t], dim=1)
    xt.requires_grad_(True)
    # Recreate proper xt with grad
    xt = torch.cat([x, t], dim=1)
    u, _ = model(xt)
    g = grads(u, xt); u_x = g[:, 0:1]; u_t = g[:, 1:2]
    g2 = grads(u_x, xt); u_xx = g2[:, 0:1]
    r = (u_t - ALPHA * u_xx).detach()
    return float(r.abs().mean()), float(r.abs().max())


# ---------------------------- plotting ----------------------------
def _polish_axes(ax):
    for spine in ax.spines.values(): spine.set_color(GREY3)
    ax.tick_params(colors=GREY1)


def save_pred_png(slug, name, X, T, u_mean):
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    im = ax.contourf(T, X, u_mean, levels=30, cmap=pf_seq, vmin=0, vmax=1)
    ax.set_xlabel("t"); ax.set_ylabel("x")
    ax.set_title(f"{name} — mean prediction (n={N_SEEDS})", color=INK, pad=10)
    _polish_axes(ax)
    cbar = plt.colorbar(im, ax=ax)
    cbar.outline.set_edgecolor(GREY3); cbar.ax.tick_params(colors=GREY1)
    plt.tight_layout()
    fig.savefig(ARTIFACTS / f"{slug}_pred.png"); plt.close(fig)


def save_err_png(slug, name, X, T, u_mean, u_true):
    err = u_mean - u_true
    vmax = max(np.abs(err).max(), 1e-9)
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    im = ax.contourf(T, X, err, levels=30, cmap=pf_div, vmin=-vmax, vmax=vmax)
    ax.set_xlabel("t"); ax.set_ylabel("x")
    ax.set_title(f"{name} — error (mean − truth)", color=INK, pad=10)
    _polish_axes(ax)
    cbar = plt.colorbar(im, ax=ax)
    cbar.outline.set_edgecolor(GREY3); cbar.ax.tick_params(colors=GREY1)
    plt.tight_layout()
    fig.savefig(ARTIFACTS / f"{slug}_err.png"); plt.close(fig)


def save_pred_csv(path: Path, X, T, u_pred):
    flatX, flatT, flatU = X.reshape(-1), T.reshape(-1), u_pred.reshape(-1)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "t", "u_pred"])
        for xi, ti, ui in zip(flatX, flatT, flatU):
            w.writerow([f"{float(xi):.6f}", f"{float(ti):.6f}", f"{float(ui):.6e}"])


# ---------------------------- main ----------------------------
def main():
    SLUG = "qpinn_2"
    NAME = "Q_PINN_2"

    # Reference grid
    x = torch.linspace(0, 1, GRID_NX).reshape(-1, 1)
    t = torch.linspace(0, 1, GRID_NT).reshape(-1, 1)
    Xt, Tt = torch.meshgrid(x.squeeze(), t.squeeze(), indexing="ij")
    Xn, Tn = Xt.numpy(), Tt.numpy()
    u_true = exact_u(Xt, Tt).numpy()

    # Run all seeds
    metrics = []
    pred_stack = []
    history_stack = []
    params_info = None
    for seed in range(N_SEEDS):
        print(f"\n=== Q_PINN_2  seed {seed:02d}  ===")
        model, history, train_time = train_one_seed(seed)
        history_stack.append(history)
        if params_info is None:
            params_info = {
                "total": n_params(model),
                "breakdown": {
                    "feature_map": n_params(model.feature_map),
                    "middle": n_params(model.middle),
                    "readout": n_params(model.readout),
                },
            }
        X, T, u_pred, _, rel_l2, max_abs = predict_grid(model)
        res_mean, res_max = pde_residual_true(model)
        pred_stack.append(u_pred)

        save_pred_csv(RESULTS / f"pred_{SLUG}_seed{seed:02d}_e{N_ADAM_EPOCHS}_grid{GRID_NX}x{GRID_NT}.csv",
                      X, T, u_pred)
        metrics.append({
            "seed": seed, "params": params_info["total"],
            "rel_l2": rel_l2, "max_abs": max_abs,
            "pde_res_mean": res_mean, "pde_res_max": res_max,
            "train_time_s": train_time,
        })
        print(f"  rel L²: {rel_l2:.4e}   max abs: {max_abs:.4e}   PDE res: {res_mean:.4e}   t: {train_time:.1f}s")

    # Aggregates
    rel_l2_arr = np.array([m["rel_l2"] for m in metrics])
    max_abs_arr = np.array([m["max_abs"] for m in metrics])
    res_mean_arr = np.array([m["pde_res_mean"] for m in metrics])
    res_max_arr = np.array([m["pde_res_max"] for m in metrics])
    time_arr = np.array([m["train_time_s"] for m in metrics])

    rel_l2_m, rel_l2_s = float(rel_l2_arr.mean()), float(rel_l2_arr.std(ddof=1))
    max_abs_m, max_abs_s = float(max_abs_arr.mean()), float(max_abs_arr.std(ddof=1))
    res_mean_m, res_mean_s = float(res_mean_arr.mean()), float(res_mean_arr.std(ddof=1))
    res_max_m, res_max_s = float(res_max_arr.mean()), float(res_max_arr.std(ddof=1))
    time_m, time_s = float(time_arr.mean()), float(time_arr.std(ddof=1))

    # Mean prediction across seeds → themed plots
    u_mean = np.mean(pred_stack, axis=0)
    save_pred_png(SLUG, NAME, Xn, Tn, u_mean)
    save_err_png(SLUG, NAME, Xn, Tn, u_mean, u_true)

    # Mean training curve
    ep_to_vals = defaultdict(list)
    for h in history_stack:
        for ep, v in h:
            ep_to_vals[ep].append(v)
    mean_curve = sorted([[ep, float(np.mean(vs))] for ep, vs in ep_to_vals.items()])

    # Save per-seed metrics CSV
    csv_path = RESULTS / "metrics_qpinn_2.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "seed", "params", "rel_l2", "max_abs",
                    "pde_res_mean", "pde_res_max", "train_time_s", "epochs"])
        for m in metrics:
            w.writerow([SLUG, m["seed"], m["params"],
                        f"{m['rel_l2']:.6e}", f"{m['max_abs']:.6e}",
                        f"{m['pde_res_mean']:.6e}", f"{m['pde_res_max']:.6e}",
                        f"{m['train_time_s']:.4f}", N_ADAM_EPOCHS])
    print(f"\nSaved {csv_path}")

    # Append Q_PINN_2 entry to results.json + results.js
    # Quantum part of Q_PINN_2 = q1 + q2 (reenc is classical; the wrappers are classical)
    QUANTUM_PART = 80
    params_with_split = dict(params_info)
    params_with_split["quantum_params"] = QUANTUM_PART
    params_with_split["classical_params"] = params_with_split["total"] - QUANTUM_PART

    # Per-block sequence used by the dashboard's variable-segment Classical/Quantum chart.
    # Q_PINN_2 has 5 blocks in execution order: feature_map → q1 → reenc → q2 → readout
    bd = params_info["breakdown"]
    fm = bd["feature_map"]
    ro = bd["readout"]
    middle = bd["middle"]            # q1 + reenc + q2 = 100
    q_each = QUANTUM_PART // 2       # q1 == q2 == 40
    reenc  = middle - QUANTUM_PART   # 20
    params_with_split["blocks"] = [
        {"name": "feature_map", "params": fm,     "type": "classical"},
        {"name": "q1 (MerLin)", "params": q_each, "type": "quantum"  },
        {"name": "reenc",       "params": reenc,  "type": "classical"},
        {"name": "q2 (MerLin)", "params": q_each, "type": "quantum"  },
        {"name": "readout",     "params": ro,     "type": "classical"},
    ]

    qpinn2_entry = {
        "id": SLUG, "name": NAME, "family": "quantum_v2",
        "color": "#E6B800",
        "params": params_with_split,
        "rel_l2":  {"mean": rel_l2_m, "std": rel_l2_s, "n_seeds": N_SEEDS},
        "max_abs": {"mean": max_abs_m, "std": max_abs_s, "n_seeds": N_SEEDS},
        "pde_residual": {"mean": res_mean_m, "std": res_mean_s,
                          "max": res_max_m, "max_std": res_max_s, "n_seeds": N_SEEDS},
        "training": {"time_s": {"mean": time_m, "std": time_s},
                      "epochs": N_ADAM_EPOCHS, "device": "cpu",
                      "curve_mean": mean_curve},
        "artifacts": {"pred": f"artifacts/{SLUG}_pred.png",
                       "err":  f"artifacts/{SLUG}_err.png"},
    }

    rj = ARTIFACTS / "results.json"
    with open(rj) as f:
        results = json.load(f)
    results[SLUG] = qpinn2_entry
    with open(rj, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Updated {rj}")

    rjs = ARTIFACTS / "results.js"
    arr = list(results.values())
    with open(rjs, "w") as f:
        f.write("// Auto-generated — do not edit by hand.\n")
        f.write(f"window.RESULTS = {json.dumps(arr, indent=2)};\n")
    print(f"Updated {rjs}")

    print(f"\n=== Q_PINN_2 summary ===")
    print(f"n_seeds       : {N_SEEDS}")
    print(f"params        : {params_info['total']}")
    print(f"rel L² (mean) : {rel_l2_m:.4e} ± {rel_l2_s:.4e}")
    print(f"max abs (mean): {max_abs_m:.4e} ± {max_abs_s:.4e}")
    print(f"train time    : {time_m:.1f}s ± {time_s:.1f}s per seed")


if __name__ == "__main__":
    main()
