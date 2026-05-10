"""
Unified two-phase runner for all 6 Photo Fridge models.

Same hyper-parameters everywhere:
    EPOCHS_TOTAL = 5000
    lr = 1e-3
    N_SEEDS = 3
    sampling = uniform random (per epoch)

Phase 1: train each model for 500 epochs, save artifacts, regenerate results.js.
Phase 2: continue training each model from 500 → 5000 epochs (same in-memory state),
         save final artifacts, regenerate results.js.

After Phase 1, the dashboard can be refreshed and will show 500-epoch numbers.
After Phase 2, refresh again to see 5000-epoch numbers + full training curves.

Models (in declaration order):
    classical_mlp   C_PINN       flat MLP, direct 2nd-order autograd
    auxiliary_pinn  A_C_PINN     flat MLP, paper-style auxiliary derivative
    merlin_qpinn    A_Q_PINN     sandwich, MerLin simple(4,4) middle, hard BC
    matched_mlp     C_MLP_M      sandwich, classical 4→4→4 middle, hard BC
    cust_q_pinn     Cust_Q_PINN  3-photon, 5-mode native MerLin circuit, hard BC
    qpinn_2         H_QPINN      sandwich, two stacked MerLin layers + classical mix, hard BC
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

import merlin as ML
import perceval as pcvl

# ------------------------------------------------------------------ config
N_SEEDS         = 3
EPOCHS_PHASE1   = 500
EPOCHS_TOTAL    = 5000
LR              = 1e-3
GRID_NX = GRID_NT = 60
ALPHA = 0.1

torch.set_default_dtype(torch.float32)
DEVICE = torch.device("cpu")
DTYPE  = torch.float32

ROOT      = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
RESULTS   = ROOT / "results"
ARTIFACTS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

# ------------------------------------------------------------------ theme (Photo Fridge violet)
VIOLET      = "#5648ED"
VIOLET_DEEP = "#3A2DC7"
INK         = "#0B0B0E"
GREY1       = "#6E6E76"
GREY3       = "#ECECEE"
WHITE       = "#FFFFFF"

pf_seq = LinearSegmentedColormap.from_list(
    "pf_seq", [WHITE, "#E8E5FA", VIOLET, VIOLET_DEEP, "#211774", INK]
)
pf_div = LinearSegmentedColormap.from_list(
    "pf_div", [INK, "#3A3A3F", "#9C9CA3", WHITE, VIOLET, VIOLET_DEEP]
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

# ------------------------------------------------------------------ problem
def exact_u(x, t):
    return torch.exp(-ALPHA * math.pi**2 * t) * torch.sin(math.pi * x)

def sample_interior(n):
    x = torch.rand(n, 1, device=DEVICE, dtype=DTYPE)
    t = torch.rand(n, 1, device=DEVICE, dtype=DTYPE)
    xt = torch.cat([x, t], dim=1); xt.requires_grad_(True)
    return xt

def sample_initial(n):
    x = torch.rand(n, 1, device=DEVICE, dtype=DTYPE)
    return torch.cat([x, torch.zeros_like(x)], dim=1)

def sample_boundary(n):
    half = n // 2
    t  = torch.rand(n, 1, device=DEVICE, dtype=DTYPE)
    x0 = torch.zeros(half, 1, device=DEVICE, dtype=DTYPE)
    x1 = torch.ones(n - half, 1, device=DEVICE, dtype=DTYPE)
    x  = torch.cat([x0, x1], dim=0)
    return torch.cat([x, t], dim=1)

def grads(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                                create_graph=True, retain_graph=True)[0]


# ------------------------------------------------------------------ helpers for Cust_Q_PINN
N_PHOTONS = 3

def balanced_input_state(n_modes, n_photons=N_PHOTONS):
    return [1] * n_photons + [0] * (n_modes - n_photons)

def add_fixed_brickwork(circ, n_modes):
    for m in range(0, n_modes - 1, 2):
        circ.add((m, m + 1), pcvl.BS.Rx(theta=np.pi / 2))
    for m in range(1, n_modes - 1, 2):
        circ.add((m, m + 1), pcvl.BS.Rx(theta=np.pi / 2))

def add_trainable_brickwork(circ, n_modes, block_name):
    for j, m in enumerate(range(0, n_modes - 1, 2)):
        circ.add((m, m + 1), pcvl.BS.Rx(
            theta=pcvl.P(f"gamma_{block_name}_even_{j}"),
            phi_tr=pcvl.P(f"phi_{block_name}_even_{j}"),
        ))
    for j, m in enumerate(range(1, n_modes - 1, 2)):
        circ.add((m, m + 1), pcvl.BS.Rx(
            theta=pcvl.P(f"gamma_{block_name}_odd_{j}"),
            phi_tr=pcvl.P(f"phi_{block_name}_odd_{j}"),
        ))

def orthogonal_relative_patterns(n_modes):
    if n_modes < 3:
        raise ValueError("need at least 3 modes")
    if n_modes == 3:
        return [1, -1, 0], [1, 1, -2]
    k = n_modes // 2
    middle = [0] if n_modes % 2 else []
    vx = [1] * k + middle + [-1] * k
    a = []
    for _ in range(k // 2):
        a.extend([1, -1])
    if k % 2:
        a.append(0)
    vt = a + middle + [-v for v in a]
    return vx, vt

def positive_equivalent_pattern(rel):
    offset = -min(rel)
    return [int(v + offset) for v in rel]

def add_repeated_phase_encoding(circ, parameter, positive_pattern):
    for mode, repeats in enumerate(positive_pattern):
        for _ in range(repeats):
            circ.add(mode, pcvl.PS(parameter))

def build_orthogonal_encoding_circuit(n_modes):
    x = pcvl.P("input0"); t = pcvl.P("input1")
    vx_rel, vt_rel = orthogonal_relative_patterns(n_modes)
    vx_pos = positive_equivalent_pattern(vx_rel)
    vt_pos = positive_equivalent_pattern(vt_rel)
    circ = pcvl.Circuit(n_modes, name=f"DV_native_{N_PHOTONS}photons_{n_modes}modes")
    add_fixed_brickwork(circ, n_modes)
    add_repeated_phase_encoding(circ, x, vx_pos)
    add_trainable_brickwork(circ, n_modes, block_name="U1")
    add_repeated_phase_encoding(circ, t, vt_pos)
    add_trainable_brickwork(circ, n_modes, block_name="U2")
    return circ


# ------------------------------------------------------------------ models
class DirectPINN(nn.Module):
    """C_PINN — flat MLP, direct 2nd-order autograd."""
    def __init__(self, hidden=32, depth=4):
        super().__init__()
        layers = [nn.Linear(2, hidden), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, xt):
        return self.net(xt)


class AuxPINN(nn.Module):
    """A_C_PINN — flat MLP, paper-style auxiliary derivative output."""
    def __init__(self, hidden=32, depth=4):
        super().__init__()
        layers = [nn.Linear(2, hidden), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers.append(nn.Linear(hidden, 2))
        self.net = nn.Sequential(*layers)
    def forward(self, xt):
        y = self.net(xt)
        return y[:, 0:1], y[:, 1:2]


class HeatPINN(nn.Module):
    """Sandwich with swappable middle block, hard BC, auxiliary derivative."""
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
        z = self.feature_map(xt); q = self.middle(z); out = self.readout(q)
        u = x * (1.0 - x) * out[:, 0:1]
        ux_hat = out[:, 1:2]
        return u, ux_hat


class MatchedMLPBlock(nn.Module):
    """C_MLP_M — tiny classical 4 → 4 → 4 MLP, ~40 params."""
    def __init__(self, dim=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, dim))
    def forward(self, x):
        return self.net(x)


class ReproducedCircuitMiddle(nn.Module):
    """H_QPINN's middle — two stacked MerLin simple layers with classical mixing."""
    def __init__(self, dim=4):
        super().__init__()
        self.q1 = ML.QuantumLayer.simple(input_size=dim, output_size=dim)
        self.mix = nn.Linear(dim, dim)
        self.q2 = ML.QuantumLayer.simple(input_size=dim, output_size=dim)
    def forward(self, x):
        return self.q2(self.mix(self.q1(x)))


class MerlinHeatQPINNCustom(nn.Module):
    """Cust_Q_PINN — 3-photon, n-mode native MerLin circuit with orthogonal encoding."""
    def __init__(self, n_modes=5, hidden=16):
        super().__init__()
        self.n_modes = n_modes
        self.input_state = balanced_input_state(n_modes)
        self.x_pattern, self.t_pattern = orthogonal_relative_patterns(n_modes)
        self.feature_map = nn.Sequential(
            nn.Linear(2, hidden), nn.Tanh(),
            nn.Linear(hidden, 2), nn.Tanh(),
        )
        circ = build_orthogonal_encoding_circuit(n_modes)
        self.quantum = ML.QuantumLayer(
            input_size=2, circuit=circ,
            input_parameters=["input"],
            trainable_parameters=["gamma", "phi"],
            input_state=self.input_state,
            measurement_strategy=ML.MeasurementStrategy.probs(ML.ComputationSpace.FOCK),
        )
        self.readout = nn.Sequential(
            nn.Linear(self.quantum.output_size, hidden), nn.Tanh(),
            nn.Linear(hidden, 2),
        )
    def forward(self, xt):
        x = xt[:, 0:1]
        z = math.pi * self.feature_map(xt)
        q = self.quantum(z).to(xt.device)
        out = self.readout(q)
        q_u    = out[:, 0:1]
        ux_hat = out[:, 1:2]
        u = x * (1.0 - x) * q_u
        return u, ux_hat


# ------------------------------------------------------------------ training fns
LAMBDA_F, LAMBDA_C, LAMBDA_I, LAMBDA_B = 1.0, 0.1, 10.0, 1.0
LAMBDA_BC_FLAT = 10.0  # flat models without hard BC need stronger boundary weight
N_F_FLAT, N_I_FLAT, N_B_FLAT = 256, 128, 128
N_F_S,   N_I_S,   N_B_S    = 64,  64,  64

def train_direct(model, *, start_epoch, target_epoch, lr=LR):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    history = []
    for ep in range(start_epoch + 1, target_epoch + 1):
        opt.zero_grad()
        xt_f = sample_interior(N_F_FLAT); xt_i = sample_initial(N_I_FLAT); xt_b = sample_boundary(N_B_FLAT)
        u = model(xt_f)
        g  = grads(u,   xt_f); u_x = g[:, 0:1]; u_t = g[:, 1:2]
        g2 = grads(u_x, xt_f); u_xx = g2[:, 0:1]
        r = u_t - ALPHA * u_xx
        u_i = model(xt_i); xi, ti = xt_i[:, 0:1], xt_i[:, 1:2]
        u_b = model(xt_b)
        loss = (LAMBDA_F * mse(r, torch.zeros_like(r))
                + LAMBDA_I * mse(u_i, exact_u(xi, ti))
                + LAMBDA_BC_FLAT * mse(u_b, torch.zeros_like(u_b)))
        loss.backward(); opt.step()
        if ep == 1 or ep % 25 == 0:
            history.append([ep, float(loss.item())])
    return history


def train_aux_flat(model, *, start_epoch, target_epoch, lr=LR):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    history = []
    for ep in range(start_epoch + 1, target_epoch + 1):
        opt.zero_grad()
        xt_f = sample_interior(N_F_FLAT); xt_i = sample_initial(N_I_FLAT); xt_b = sample_boundary(N_B_FLAT)
        u, ux_hat = model(xt_f)
        gu  = grads(u,      xt_f); u_x = gu[:, 0:1]; u_t = gu[:, 1:2]
        gux = grads(ux_hat, xt_f); ux_hat_x = gux[:, 0:1]
        r_f = u_t - ALPHA * ux_hat_x
        r_c = u_x - ux_hat
        u_i, _ = model(xt_i); xi, ti = xt_i[:, 0:1], xt_i[:, 1:2]
        u_b, _ = model(xt_b)
        loss = (LAMBDA_F * mse(r_f, torch.zeros_like(r_f))
                + LAMBDA_C * mse(r_c, torch.zeros_like(r_c))
                + LAMBDA_I * mse(u_i, exact_u(xi, ti))
                + LAMBDA_BC_FLAT * mse(u_b, torch.zeros_like(u_b)))
        loss.backward(); opt.step()
        if ep == 1 or ep % 25 == 0:
            history.append([ep, float(loss.item())])
    return history


def train_sandwich(model, *, start_epoch, target_epoch, lr=LR):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    history = []
    for ep in range(start_epoch + 1, target_epoch + 1):
        opt.zero_grad()
        xt_f = sample_interior(N_F_S); xt_i = sample_initial(N_I_S); xt_b = sample_boundary(N_B_S)
        u_f, ux_hat = model(xt_f)
        gu  = grads(u_f, xt_f); u_x = gu[:, 0:1]; u_t = gu[:, 1:2]
        gux = grads(ux_hat, xt_f); ux_hat_x = gux[:, 0:1]
        r_f = u_t - ALPHA * ux_hat_x
        r_c = u_x - ux_hat
        u_i, _ = model(xt_i); xi, ti = xt_i[:, 0:1], xt_i[:, 1:2]
        u_b, _ = model(xt_b)
        loss = (LAMBDA_F * mse(r_f, torch.zeros_like(r_f))
                + LAMBDA_C * mse(r_c, torch.zeros_like(r_c))
                + LAMBDA_I * mse(u_i, exact_u(xi, ti))
                + LAMBDA_B * mse(u_b, torch.zeros_like(u_b)))
        loss.backward(); opt.step()
        if ep == 1 or ep % 25 == 0:
            history.append([ep, float(loss.item())])
    return history


# ------------------------------------------------------------------ eval / IO
def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def predict_grid(model, kind, nx=GRID_NX, nt=GRID_NT):
    x = torch.linspace(0, 1, nx, device=DEVICE, dtype=DTYPE).reshape(-1, 1)
    t = torch.linspace(0, 1, nt, device=DEVICE, dtype=DTYPE).reshape(-1, 1)
    X, T = torch.meshgrid(x.squeeze(), t.squeeze(), indexing="ij")
    xt = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)
    with torch.no_grad():
        if kind == "direct":
            u_pred = model(xt)
        else:
            u_pred, _ = model(xt)
    u_pred = u_pred.reshape(nx, nt).cpu().numpy()
    u_true = exact_u(X, T).cpu().numpy()
    rel_l2 = float(np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true))
    max_abs = float(np.max(np.abs(u_pred - u_true)))
    return X.cpu().numpy(), T.cpu().numpy(), u_pred, u_true, rel_l2, max_abs


def pde_residual_true(model, kind, n=2000):
    xt = sample_interior(n)
    if kind == "direct":
        u = model(xt)
    else:
        u, _ = model(xt)
    g  = grads(u,   xt); u_x = g[:, 0:1]; u_t = g[:, 1:2]
    g2 = grads(u_x, xt); u_xx = g2[:, 0:1]
    r = (u_t - ALPHA * u_xx).detach()
    return float(r.abs().mean()), float(r.abs().max())


def save_pred_csv(path, X, T, u_pred):
    fX, fT, fU = X.reshape(-1), T.reshape(-1), u_pred.reshape(-1)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "t", "u_pred"])
        for xi, ti, ui in zip(fX, fT, fU):
            w.writerow([f"{float(xi):.6f}", f"{float(ti):.6f}", f"{float(ui):.6e}"])


def _polish_axes(ax):
    for sp in ax.spines.values(): sp.set_color(GREY3)
    ax.tick_params(colors=GREY1)


def save_pred_png(slug, name, X, T, u_mean, suffix=""):
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    im = ax.contourf(T, X, u_mean, levels=30, cmap=pf_seq, vmin=0, vmax=1)
    ax.set_xlabel("t"); ax.set_ylabel("x")
    ax.set_title(f"{name} — mean prediction (n={N_SEEDS})", color=INK, pad=10)
    _polish_axes(ax)
    cbar = plt.colorbar(im, ax=ax); cbar.outline.set_edgecolor(GREY3); cbar.ax.tick_params(colors=GREY1)
    plt.tight_layout()
    fig.savefig(ARTIFACTS / f"{slug}_pred{suffix}.png"); plt.close(fig)


def save_err_png(slug, name, X, T, u_mean, u_true, suffix=""):
    err = u_mean - u_true
    vmax = max(np.abs(err).max(), 1e-9)
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    im = ax.contourf(T, X, err, levels=30, cmap=pf_div, vmin=-vmax, vmax=vmax)
    ax.set_xlabel("t"); ax.set_ylabel("x")
    ax.set_title(f"{name} — error (mean − truth)", color=INK, pad=10)
    _polish_axes(ax)
    cbar = plt.colorbar(im, ax=ax); cbar.outline.set_edgecolor(GREY3); cbar.ax.tick_params(colors=GREY1)
    plt.tight_layout()
    fig.savefig(ARTIFACTS / f"{slug}_err{suffix}.png"); plt.close(fig)


def save_truth_png(X, T, u_true):
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    im = ax.contourf(T, X, u_true, levels=30, cmap=pf_seq, vmin=0, vmax=1)
    ax.set_xlabel("t"); ax.set_ylabel("x")
    ax.set_title("Analytic ground truth — u(x,t) = e^(−απ²t) sin(πx)", color=INK, pad=10)
    _polish_axes(ax)
    cbar = plt.colorbar(im, ax=ax); cbar.outline.set_edgecolor(GREY3); cbar.ax.tick_params(colors=GREY1)
    plt.tight_layout()
    fig.savefig(ARTIFACTS / "ground_truth.png"); plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    # truth grid
    x = torch.linspace(0, 1, GRID_NX).reshape(-1, 1)
    t = torch.linspace(0, 1, GRID_NT).reshape(-1, 1)
    X, T = torch.meshgrid(x.squeeze(), t.squeeze(), indexing="ij")
    Xn, Tn = X.cpu().numpy(), T.cpu().numpy()
    u_true_np = exact_u(X, T).cpu().numpy()
    save_truth_png(Xn, Tn, u_true_np)

    # 6 model specs:  (slug, name, family, color, build_fn, train_fn, kind, blocks_fn)
    SPECS = [
        ("classical_mlp", "C_PINN",       "classical",  "#FFFFFF",
            lambda: DirectPINN(),
            train_direct, "direct",
            lambda total: [{"name": "C_PINN (flat, direct autograd)", "params": total, "type": "classical"}]),

        ("auxiliary_pinn", "A_C_PINN",    "classical",  "#3A2DC7",
            lambda: AuxPINN(),
            train_aux_flat, "aux_flat",
            lambda total: [{"name": "A_C_PINN (flat, aux deriv)", "params": total, "type": "classical"}]),

        ("merlin_qpinn",  "A_Q_PINN",     "quantum",    "#5648ED",
            lambda: HeatPINN(ML.QuantumLayer.simple(input_size=4, output_size=4)),
            train_sandwich, "sandwich",
            lambda total: [
                {"name": "feature_map",  "params": 116, "type": "classical"},
                {"name": "MerLin layer", "params":  40, "type": "quantum"},
                {"name": "readout",      "params": 114, "type": "classical"},
            ]),

        ("matched_mlp",   "C_MLP_M",      "control",    "#9A91F4",
            lambda: HeatPINN(MatchedMLPBlock()),
            train_sandwich, "sandwich",
            lambda total: [
                {"name": "feature_map",     "params": 116, "type": "classical"},
                {"name": "tiny MLP middle", "params":  40, "type": "classical"},
                {"name": "readout",         "params": 114, "type": "classical"},
            ]),

        ("cust_q_pinn",   "Cust_Q_PINN",  "quantum",    "#5648ED",
            lambda: MerlinHeatQPINNCustom(n_modes=5),
            train_sandwich, "sandwich",
            None),  # blocks computed dynamically below

        ("qpinn_2",       "H_QPINN",      "quantum_v2", "#3A2DC7",
            lambda: HeatPINN(ReproducedCircuitMiddle(dim=4), feature_size=4, hidden=48),
            train_sandwich, "sandwich",
            None),
    ]

    # ---------------- Phase 1: train all to 500 epochs ----------------
    print(f"\n=== Phase 1: train all 6 models to {EPOCHS_PHASE1} epochs ===\n")
    state = {}  # slug -> {seeds: [(seed, model, history)], params_info, kind, name, family, color, blocks}

    for slug, name, family, color, build, train_fn, kind, blocks_fn in SPECS:
        seeds_data = []
        print(f"--- {name} ({slug}) ---")
        for seed in range(N_SEEDS):
            torch.manual_seed(seed); np.random.seed(seed)
            model = build()
            t0 = time.time()
            hist = train_fn(model, start_epoch=0, target_epoch=EPOCHS_PHASE1)
            tt = time.time() - t0
            seeds_data.append({"seed": seed, "model": model, "history": hist, "phase1_time": tt})
            print(f"  seed {seed}: phase1 in {tt:.1f}s")
        # build params info from first model
        m0 = seeds_data[0]["model"]
        params_info = {"total": n_params(m0), "breakdown": None}
        if isinstance(m0, HeatPINN):
            params_info["breakdown"] = {
                "feature_map": n_params(m0.feature_map),
                "middle":      n_params(m0.middle),
                "readout":     n_params(m0.readout),
            }
        elif isinstance(m0, MerlinHeatQPINNCustom):
            params_info["breakdown"] = {
                "feature_map": n_params(m0.feature_map),
                "middle":      n_params(m0.quantum),
                "readout":     n_params(m0.readout),
            }
        # blocks
        if blocks_fn is not None:
            blocks = blocks_fn(params_info["total"])
        else:
            bd = params_info["breakdown"]
            if slug == "cust_q_pinn":
                blocks = [
                    {"name": "feature_map",                       "params": bd["feature_map"], "type": "classical"},
                    {"name": "3-photon, 5-mode native MerLin",    "params": bd["middle"],      "type": "quantum"},
                    {"name": f"readout ({m0.quantum.output_size}→16→2)", "params": bd["readout"], "type": "classical"},
                ]
            elif slug == "qpinn_2":
                # For H_QPINN: feature_map(cls) → q1(quantum) → mix(cls) → q2(quantum) → readout(cls)
                q1 = n_params(m0.middle.q1)
                q2 = n_params(m0.middle.q2)
                mix = n_params(m0.middle.mix)
                blocks = [
                    {"name": "feature_map", "params": bd["feature_map"], "type": "classical"},
                    {"name": "q1 (MerLin)", "params": q1, "type": "quantum"},
                    {"name": "mix",         "params": mix,"type": "classical"},
                    {"name": "q2 (MerLin)", "params": q2, "type": "quantum"},
                    {"name": "readout",     "params": bd["readout"], "type": "classical"},
                ]
            else:
                blocks = []
        state[slug] = {
            "name": name, "family": family, "color": color, "kind": kind,
            "params": params_info, "blocks": blocks, "seeds": seeds_data,
        }

    # save Phase 1 artifacts and write 500-epoch results.js
    write_results(state, X=Xn, T=Tn, u_true=u_true_np, epoch_marker=EPOCHS_PHASE1, suffix="_500")
    print(f"\n>>> Phase 1 done. results.js updated with {EPOCHS_PHASE1}-epoch numbers. <<<\n")

    # ---------------- Phase 2: continue to 5000 epochs ----------------
    print(f"\n=== Phase 2: continue all 6 models to {EPOCHS_TOTAL} epochs ===\n")
    for slug, name, family, color, build, train_fn, kind, blocks_fn in SPECS:
        sd = state[slug]
        print(f"--- {name} ({slug}) ---")
        for entry in sd["seeds"]:
            seed = entry["seed"]; model = entry["model"]
            t0 = time.time()
            hist2 = train_fn(model, start_epoch=EPOCHS_PHASE1, target_epoch=EPOCHS_TOTAL)
            tt = time.time() - t0
            entry["history"].extend(hist2)
            entry["phase2_time"] = tt
            print(f"  seed {seed}: phase2 in {tt:.1f}s")

    write_results(state, X=Xn, T=Tn, u_true=u_true_np, epoch_marker=EPOCHS_TOTAL, suffix="")
    print(f"\n>>> Phase 2 done. results.js updated with {EPOCHS_TOTAL}-epoch numbers. <<<\n")


def write_results(state, *, X, T, u_true, epoch_marker, suffix):
    """Compute metrics + render PNGs at the current epoch and write results.js."""
    summary = {}
    for slug, sd in state.items():
        name = sd["name"]; kind = sd["kind"]
        # eval each seed
        rel_l2s = []; max_abs_s = []; res_means = []; res_maxs = []; preds = []
        for entry in sd["seeds"]:
            X_, T_, u_pred, _, rl2, ma = predict_grid(entry["model"], kind)
            rm, rx = pde_residual_true(entry["model"], kind)
            rel_l2s.append(rl2); max_abs_s.append(ma)
            res_means.append(rm); res_maxs.append(rx)
            preds.append(u_pred)
            # save per-seed CSV at this epoch checkpoint
            csv_path = RESULTS / f"pred_{slug}_seed{entry['seed']:02d}_e{epoch_marker:04d}_grid{X.shape[0]}x{X.shape[1]}.csv"
            save_pred_csv(csv_path, X_, T_, u_pred)

        u_mean = np.mean(preds, axis=0)
        save_pred_png(slug, name, X, T, u_mean)         # latest -> e.g. cust_q_pinn_pred.png
        save_err_png (slug, name, X, T, u_mean, u_true)

        # aggregate
        def agg(a):
            a = np.array(a, dtype=float)
            return float(a.mean()), (float(a.std(ddof=1)) if len(a) > 1 else 0.0)
        rl2_m, rl2_s = agg(rel_l2s)
        ma_m,  ma_s  = agg(max_abs_s)
        rm_m,  rm_s  = agg(res_means)
        rx_m,  rx_s  = agg(res_maxs)
        # mean training curve across seeds
        curve_buckets = defaultdict(list)
        for entry in sd["seeds"]:
            for ep, v in entry["history"]:
                curve_buckets[ep].append(v)
        mean_curve = sorted([[ep, float(np.mean(vs))] for ep, vs in curve_buckets.items()])
        # times
        time_total = []
        for entry in sd["seeds"]:
            t1 = entry.get("phase1_time", 0.0); t2 = entry.get("phase2_time", 0.0)
            time_total.append(t1 + t2)
        time_m, time_s = agg(time_total)

        # quantum-vs-classical split derived from blocks
        qp = sum(b["params"] for b in sd["blocks"] if b["type"] == "quantum")
        cp = sum(b["params"] for b in sd["blocks"] if b["type"] == "classical")
        params_info = dict(sd["params"])
        params_info["quantum_params"]   = qp
        params_info["classical_params"] = cp
        params_info["blocks"]           = sd["blocks"]

        summary[slug] = {
            "id": slug, "name": name, "family": sd["family"], "color": sd["color"],
            "params": params_info,
            "rel_l2":      {"mean": rl2_m, "std": rl2_s, "n_seeds": N_SEEDS},
            "max_abs":     {"mean": ma_m,  "std": ma_s,  "n_seeds": N_SEEDS},
            "pde_residual":{"mean": rm_m,  "std": rm_s,
                              "max": rx_m, "max_std": rx_s, "n_seeds": N_SEEDS},
            "training": {
                "time_s":     {"mean": time_m, "std": time_s},
                "epochs":     epoch_marker,
                "epochs_max": EPOCHS_TOTAL,
                "device":     str(DEVICE),
                "lr":         LR,
                "curve_mean": mean_curve,
            },
            "artifacts": {"pred": f"artifacts/{slug}_pred.png",
                           "err":  f"artifacts/{slug}_err.png"},
        }

    # write results.json + results.js
    with open(ARTIFACTS / "results.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(ARTIFACTS / "results.js", "w") as f:
        f.write("// Auto-generated by experiments/run_all_six.py\n")
        f.write(f"window.RESULTS = {json.dumps(list(summary.values()), indent=2)};\n")

    # console table
    print(f"\n{'slug':<18s} {'name':<14s} {'params':>7s} {'rel L²':>11s} {'± std':>10s}")
    print("-" * 66)
    for slug, m in summary.items():
        rl2 = m["rel_l2"]
        print(f"{slug:<18s} {m['name']:<14s} {m['params']['total']:>7d} "
              f"{rl2['mean']:>11.3e} {rl2['std']:>10.3e}")


if __name__ == "__main__":
    main()
