"""
Phase 2 — Generalization probe.

Trains Q_PINN at α=0.1 (the in-distribution setting) and evaluates the SAME trained
model against multiple out-of-distribution truths:
  - α = 0.1   (baseline / in-distribution)
  - α = 0.5   (5× faster diffusion)
  - α = 0.01  (10× slower diffusion)
  - extended t domain [0, 1.5] at α=0.1
  - extended x domain [0, 1.5] at α=0.1
  - different IC: u(x,0) = sin(2πx)  →  truth = exp(-4·α·π²·t)·sin(2πx)

Tells us whether the trained Q_PINN learned the heat-equation physics generally,
or just memorized the specific (x, t) → u mapping for the training conditions.
"""
from __future__ import annotations
import json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import merlin as ML

torch.set_default_dtype(torch.float32)
ALPHA_TRAIN = 0.1
EPOCHS = 1500
N_SEEDS = 3
GRID_NX = GRID_NT = 60

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def exact_u(x, t, alpha=ALPHA_TRAIN, n_mode: int = 1):
    """Heat-equation truth for IC sin(n·π·x), thermal diffusivity α."""
    return torch.exp(-alpha * (n_mode * math.pi)**2 * t) * torch.sin(n_mode * math.pi * x)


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


class HeatPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_map = nn.Sequential(nn.Linear(2,16), nn.Tanh(), nn.Linear(16,4))
        self.middle = ML.QuantumLayer.simple(input_size=4, output_size=4)
        self.readout = nn.Sequential(nn.Linear(4,16), nn.Tanh(), nn.Linear(16,2))
    def forward(self, xt):
        x = xt[:, 0:1]
        z = self.feature_map(xt); q = self.middle(z); out = self.readout(q)
        return x * (1.0 - x) * out[:, 0:1], out[:, 1:2]


def train(model, epochs):
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    mse = nn.MSELoss()
    for _ in range(epochs):
        opt.zero_grad()
        xt_f = sample_interior(64); xt_i = sample_initial(64); xt_b = sample_boundary(64)
        u_f, ux_hat = model(xt_f)
        gu  = grads(u_f, xt_f); u_x = gu[:, 0:1]; u_t = gu[:, 1:2]
        gux = grads(ux_hat, xt_f); ux_hat_x = gux[:, 0:1]
        r_f, r_c = u_t - ALPHA_TRAIN*ux_hat_x, u_x - ux_hat
        u_i, _ = model(xt_i); xi, ti = xt_i[:, 0:1], xt_i[:, 1:2]
        u_b, _ = model(xt_b)
        loss = (mse(r_f, torch.zeros_like(r_f))
                + 0.1*mse(r_c, torch.zeros_like(r_c))
                + 10.0*mse(u_i, exact_u(xi, ti, alpha=ALPHA_TRAIN, n_mode=1))
                + 1.0 *mse(u_b, torch.zeros_like(u_b)))
        loss.backward(); opt.step()


@torch.no_grad()
def evaluate_against(model, *, alpha, n_mode, x_max, t_max):
    """Evaluate trained model on a grid spanning [0, x_max] × [0, t_max] and compute
    rel L² against the truth at (alpha, n_mode)."""
    x = torch.linspace(0, x_max, GRID_NX).reshape(-1, 1)
    t = torch.linspace(0, t_max, GRID_NT).reshape(-1, 1)
    X, T = torch.meshgrid(x.squeeze(), t.squeeze(), indexing='ij')
    xt = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)
    u_pred, _ = model(xt)
    u_pred = u_pred.reshape(GRID_NX, GRID_NT).numpy()
    u_true = exact_u(X, T, alpha=alpha, n_mode=n_mode).numpy()
    return float(np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true))


PROBES = [
    ("α=0.1 (in-distribution)",        dict(alpha=0.10, n_mode=1, x_max=1.0, t_max=1.0)),
    ("α=0.5 (5× faster diffusion)",    dict(alpha=0.50, n_mode=1, x_max=1.0, t_max=1.0)),
    ("α=0.01 (10× slower diffusion)",  dict(alpha=0.01, n_mode=1, x_max=1.0, t_max=1.0)),
    ("extended t domain [0,1.5]",      dict(alpha=0.10, n_mode=1, x_max=1.0, t_max=1.5)),
    ("extended x domain [0,1.5]",      dict(alpha=0.10, n_mode=1, x_max=1.5, t_max=1.0)),
    ("different IC sin(2πx)",          dict(alpha=0.10, n_mode=2, x_max=1.0, t_max=1.0)),
]


def main():
    print("Phase 2 — generalization probe")
    print(f"Train regime: α={ALPHA_TRAIN}, IC=sin(πx), domain [0,1]², {EPOCHS} epochs")

    by_probe = {name: [] for name, _ in PROBES}

    for seed in range(N_SEEDS):
        print(f"\n--- seed {seed} ---")
        torch.manual_seed(seed); np.random.seed(seed)
        model = HeatPINN()
        t0 = time.time()
        train(model, EPOCHS)
        print(f"  trained in {time.time()-t0:.1f}s")
        for name, kw in PROBES:
            r = evaluate_against(model, **kw)
            by_probe[name].append(r)
            print(f"    {name:<35s} rel L² = {r:.4e}")

    print("\n" + "=" * 60)
    print(f"Generalization summary (n={N_SEEDS} seeds, mean ± std)")
    print("=" * 60)
    out_data = {"epochs": EPOCHS, "alpha_train": ALPHA_TRAIN, "n_seeds": N_SEEDS, "probes": {}}
    for name, _ in PROBES:
        vals = np.array(by_probe[name])
        m, s = float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        print(f"  {name:<38s}  {m:.4e} ± {s:.4e}")
        out_data["probes"][name] = {"mean": m, "std": s, "values": by_probe[name]}

    out = RESULTS / "generalization.json"
    out.write_text(json.dumps(out_data, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
