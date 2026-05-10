"""
Phase 2 — Frozen-quantum control.

Trains Q_PINN twice per seed:
  TRAINABLE — current model (MerLin layer's parameters trained normally)
  FROZEN    — same architecture, MerLin layer parameters frozen at random init.
              Only the surrounding classical feature_map and readout are trained.

Tells us whether the trainable photonic parameters do useful work, or whether the
classical wrappers can compensate around any random photonic feature map.
"""
from __future__ import annotations
import json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import merlin as ML

torch.set_default_dtype(torch.float32)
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


def freeze_quantum(model):
    for p in model.middle.parameters():
        p.requires_grad = False


def train(model, epochs):
    # Optimize only parameters that still require grad
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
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


@torch.no_grad()
def rel_l2(model):
    x = torch.linspace(0, 1, GRID_NX).reshape(-1, 1)
    t = torch.linspace(0, 1, GRID_NT).reshape(-1, 1)
    X, T = torch.meshgrid(x.squeeze(), t.squeeze(), indexing='ij')
    xt = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)
    u_pred, _ = model(xt)
    u_pred = u_pred.reshape(GRID_NX, GRID_NT).numpy()
    u_true = exact_u(X, T).numpy()
    return float(np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true))


def n_train(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    print("Phase 2 — frozen-quantum control")
    train_vals, frozen_vals = [], []
    train_n, frozen_n = None, None

    for seed in range(N_SEEDS):
        print(f"\n--- seed {seed} ---")

        torch.manual_seed(seed); np.random.seed(seed)
        m = HeatPINN()
        if train_n is None: train_n = n_train(m)
        t0 = time.time()
        train(m, EPOCHS)
        r = rel_l2(m)
        train_vals.append(r)
        print(f"  TRAINABLE quantum: rel L² = {r:.4e}   trainable_params={n_train(m)}   ({time.time()-t0:.1f}s)")

        torch.manual_seed(seed); np.random.seed(seed)
        m = HeatPINN()
        freeze_quantum(m)
        if frozen_n is None: frozen_n = n_train(m)
        t0 = time.time()
        train(m, EPOCHS)
        r = rel_l2(m)
        frozen_vals.append(r)
        print(f"  FROZEN    quantum: rel L² = {r:.4e}   trainable_params={n_train(m)}   ({time.time()-t0:.1f}s)")

    tv, fv = np.array(train_vals), np.array(frozen_vals)
    print("\n" + "=" * 50)
    print(f"TRAINABLE quantum mean ± std = {tv.mean():.4e} ± {tv.std(ddof=1):.4e}   trainable_params={train_n}")
    print(f"FROZEN    quantum mean ± std = {fv.mean():.4e} ± {fv.std(ddof=1):.4e}   trainable_params={frozen_n}")
    delta = (fv.mean() / tv.mean()) if tv.mean() > 0 else float('inf')
    print(f"FROZEN/TRAINABLE ratio       = {delta:.2f}×    " +
          ("(frozen ≈ trainable → quantum knobs aren't doing useful work)" if abs(delta - 1) < 0.5
           else "(frozen worse → trainable quantum is doing something)" if delta > 1.5
           else "(frozen better → quantum optimization is hurting)"))

    out = RESULTS / "frozen_quantum.json"
    out.write_text(json.dumps({
        "trainable": {"values": train_vals, "mean": float(tv.mean()), "std": float(tv.std(ddof=1)),
                       "n_seeds": len(tv), "trainable_params": train_n},
        "frozen":    {"values": frozen_vals, "mean": float(fv.mean()), "std": float(fv.std(ddof=1)),
                       "n_seeds": len(fv), "trainable_params": frozen_n},
        "ratio_frozen_over_trainable": float(delta),
        "epochs": EPOCHS,
    }, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
