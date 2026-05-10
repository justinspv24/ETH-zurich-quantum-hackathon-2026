"""
Phase 2 — Auxiliary-derivative ablation.

Trains Q_PINN twice per seed:
  AUX     — current model (returns [u, û_x], residual uses ∂(û_x)/∂x)
  DIRECT  — same architecture but readout outputs only u; residual uses
            direct 2nd-order autograd (∂²u/∂x² through the MerLin layer)

Reports mean rel L² ± std for each, and how many DIRECT runs failed.
"""
from __future__ import annotations
import json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import merlin as ML

torch.set_default_dtype(torch.float32)
DEVICE = torch.device("cpu")
ALPHA = 0.1
EPOCHS = 1500
N_SEEDS = 3
GRID_NX = GRID_NT = 60

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def exact_u(x, t):
    return torch.exp(-ALPHA * math.pi**2 * t) * torch.sin(math.pi * x)


def sample_interior(n):
    x = torch.rand(n, 1); t = torch.rand(n, 1)
    xt = torch.cat([x, t], dim=1); xt.requires_grad_(True)
    return xt

def sample_initial(n):
    x = torch.rand(n, 1)
    return torch.cat([x, torch.zeros_like(x)], dim=1)

def sample_boundary(n):
    half = n // 2
    t = torch.rand(n, 1)
    x0 = torch.zeros(half, 1); x1 = torch.ones(n - half, 1)
    x = torch.cat([x0, x1], dim=0)
    return torch.cat([x, t], dim=1)

def grads(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                                create_graph=True, retain_graph=True)[0]


class HeatPINN_aux(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_map = nn.Sequential(nn.Linear(2,16), nn.Tanh(), nn.Linear(16,4))
        self.middle = ML.QuantumLayer.simple(input_size=4, output_size=4)
        self.readout = nn.Sequential(nn.Linear(4,16), nn.Tanh(), nn.Linear(16,2))
    def forward(self, xt):
        x = xt[:, 0:1]
        z = self.feature_map(xt); q = self.middle(z); out = self.readout(q)
        return x * (1.0 - x) * out[:, 0:1], out[:, 1:2]


class HeatPINN_direct(nn.Module):
    """Readout outputs only u — no auxiliary derivative."""
    def __init__(self):
        super().__init__()
        self.feature_map = nn.Sequential(nn.Linear(2,16), nn.Tanh(), nn.Linear(16,4))
        self.middle = ML.QuantumLayer.simple(input_size=4, output_size=4)
        self.readout = nn.Sequential(nn.Linear(4,16), nn.Tanh(), nn.Linear(16,1))
    def forward(self, xt):
        x = xt[:, 0:1]
        z = self.feature_map(xt); q = self.middle(z); out = self.readout(q)
        return x * (1.0 - x) * out


def train_aux(model, epochs):
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    mse = nn.MSELoss()
    for _ in range(epochs):
        opt.zero_grad()
        xt_f = sample_interior(64); xt_i = sample_initial(64); xt_b = sample_boundary(64)
        u_f, ux_hat = model(xt_f)
        gu  = grads(u_f, xt_f); u_x = gu[:, 0:1]; u_t = gu[:, 1:2]
        gux = grads(ux_hat, xt_f); ux_hat_x = gux[:, 0:1]
        r_f, r_c = u_t - ALPHA*ux_hat_x, u_x - ux_hat
        u_i, _ = model(xt_i); xi, ti = xt_i[:, 0:1], xt_i[:, 1:2]
        u_b, _ = model(xt_b)
        loss = (mse(r_f, torch.zeros_like(r_f))
                + 0.1*mse(r_c, torch.zeros_like(r_c))
                + 10.0*mse(u_i, exact_u(xi, ti))
                + 1.0 *mse(u_b, torch.zeros_like(u_b)))
        loss.backward(); opt.step()


def train_direct(model, epochs):
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    mse = nn.MSELoss()
    for _ in range(epochs):
        opt.zero_grad()
        xt_f = sample_interior(64); xt_i = sample_initial(64); xt_b = sample_boundary(64)
        u = model(xt_f)
        g  = grads(u,   xt_f); u_x = g[:, 0:1]; u_t = g[:, 1:2]
        g2 = grads(u_x, xt_f); u_xx = g2[:, 0:1]
        r = u_t - ALPHA * u_xx
        u_i = model(xt_i); xi, ti = xt_i[:, 0:1], xt_i[:, 1:2]
        u_b = model(xt_b)
        loss = (mse(r, torch.zeros_like(r))
                + 10.0*mse(u_i, exact_u(xi, ti))
                + 1.0 *mse(u_b, torch.zeros_like(u_b)))
        loss.backward(); opt.step()


@torch.no_grad()
def rel_l2(model, kind):
    x = torch.linspace(0, 1, GRID_NX).reshape(-1, 1)
    t = torch.linspace(0, 1, GRID_NT).reshape(-1, 1)
    X, T = torch.meshgrid(x.squeeze(), t.squeeze(), indexing='ij')
    xt = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)
    u_pred = model(xt)[0] if kind == "aux" else model(xt)
    u_pred = u_pred.reshape(GRID_NX, GRID_NT).numpy()
    u_true = exact_u(X, T).numpy()
    return float(np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true))


def main():
    print("Phase 2 — auxiliary-derivative ablation")
    aux_vals, direct_vals = [], []
    direct_failed = 0
    for seed in range(N_SEEDS):
        print(f"\n--- seed {seed} ---")

        torch.manual_seed(seed); np.random.seed(seed)
        m = HeatPINN_aux()
        t0 = time.time()
        try:
            train_aux(m, EPOCHS)
            r = rel_l2(m, "aux")
            aux_vals.append(r)
            print(f"  AUX    : rel L² = {r:.4e}   ({time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"  AUX    : FAILED — {type(e).__name__}: {e}")

        torch.manual_seed(seed); np.random.seed(seed)
        m = HeatPINN_direct()
        t0 = time.time()
        try:
            train_direct(m, EPOCHS)
            r = rel_l2(m, "direct")
            direct_vals.append(r)
            print(f"  DIRECT : rel L² = {r:.4e}   ({time.time()-t0:.1f}s)")
        except Exception as e:
            direct_failed += 1
            print(f"  DIRECT : FAILED — {type(e).__name__}: {e}")

    av = np.array(aux_vals); dv = np.array(direct_vals)
    print("\n" + "=" * 50)
    print(f"AUX    mean ± std = {av.mean():.4e} ± {av.std(ddof=1) if len(av)>1 else 0:.4e}   n={len(av)}")
    if len(dv):
        print(f"DIRECT mean ± std = {dv.mean():.4e} ± {dv.std(ddof=1) if len(dv)>1 else 0:.4e}   n={len(dv)}   ({direct_failed} failed)")
    else:
        print(f"DIRECT all {direct_failed} runs failed")

    out = RESULTS / "aux_ablation.json"
    out.write_text(json.dumps({
        "aux":    {"values": aux_vals,    "mean": float(av.mean()) if len(av) else None,
                    "std": float(av.std(ddof=1)) if len(av) > 1 else None, "n_seeds": len(av)},
        "direct": {"values": direct_vals, "mean": float(dv.mean()) if len(dv) else None,
                    "std": float(dv.std(ddof=1)) if len(dv) > 1 else None,
                    "n_seeds": len(dv), "n_failed": direct_failed},
        "epochs": EPOCHS,
    }, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
