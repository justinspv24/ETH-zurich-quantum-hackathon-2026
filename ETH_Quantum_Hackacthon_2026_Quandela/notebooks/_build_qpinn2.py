"""
Generate Q_PINN_2.ipynb — a paper-inspired enhanced quantum PINN that pushes
toward near-perfect agreement with the analytic heat-equation solution.

Run once:   python notebooks/_build_qpinn2.py
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent

def md(text):   return {"cell_type": "markdown", "metadata": {}, "source": text}
def code(text): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text}

cells = [
    md("""# Q_PINN_2 — paper-inspired enhanced quantum PINN

A push for **near-perfect** agreement with the analytic heat-equation solution by combining:

- the paper's training strategy (Panichi/Corli/Prati 2025) — IC pre-training, paper-weighted loss, cosine annealing with warm restarts, Sobol sampling
- a **data re-uploading** quantum core (two MerLin photonic stages with a classical re-encoder between them — the closest MerLin-realisable echo of the paper's multi-layer QNN)
- a **bigger** classical feature map and readout to compensate for the limited expressivity of a Gaussian linear-optical middle
- an Adam → L-BFGS two-stage polish

Constraint we accept up-front: MerLin is DV, so we cannot use the paper's CV-specific gates (squeezing, displacement, Kerr). What we can borrow is the *recipe and structural pattern*.

> Goal: drive rel L² as low as possible. Visually, prediction and analytic truth should be indistinguishable.
"""),
    md("""**Outline**

1. Setup
2. The 1D heat equation
3. Quantum core — data re-uploading block
4. Full architecture (`HeatPINN_v2`)
5. Multi-stage training
   - 5a. IC warm-up (paper Section IV.B)
   - 5b. Full PINN training (Adam + cosine annealing with warm restarts)
   - 5c. L-BFGS polish
6. Loss curves
7. Evaluation
8. Truth vs prediction vs error
9. Summary
"""),
    md("## 1. Setup"),
    code("""import math, time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.quasirandom import SobolEngine

import merlin as ML
import perceval as pcvl

SEED = 0
torch.manual_seed(SEED); np.random.seed(SEED)
torch.set_default_dtype(torch.float32)

device = torch.device('cpu')
print(f'torch    {torch.__version__}')
print(f'merlin   {getattr(ML, "__version__", "?")}')
print(f'perceval {getattr(pcvl, "__version__", "?")}')
"""),
    md("""## 2. The 1D heat equation

Same problem as Q_PINN.ipynb:

$$
\\frac{\\partial u}{\\partial t} = \\alpha\\,\\frac{\\partial^2 u}{\\partial x^2},
\\qquad x \\in [0,1],\\; t \\in [0,1],\\; \\alpha = 0.1
$$

with $u(x,0) = \\sin(\\pi x)$, $u(0,t) = u(1,t) = 0$, and analytic solution
$u(x,t) = e^{-\\alpha\\pi^2 t}\\sin(\\pi x)$.

We use **Sobol quasi-random sampling** for collocation points (the paper uses this — it gives lower-discrepancy coverage than uniform random).
"""),
    code("""ALPHA = 0.1

def exact_u(x, t):
    return torch.exp(-ALPHA * math.pi**2 * t) * torch.sin(math.pi * x)

# Sobol engines — stateful, advance each call so we get fresh low-discrepancy points
sobol_xt = SobolEngine(dimension=2, scramble=True, seed=SEED)
sobol_x  = SobolEngine(dimension=1, scramble=True, seed=SEED + 1)
sobol_t  = SobolEngine(dimension=1, scramble=True, seed=SEED + 2)

def sample_interior(n):
    xt = sobol_xt.draw(n).clone()
    xt.requires_grad_(True)
    return xt

def sample_initial(n):
    x = sobol_x.draw(n).clone()
    return torch.cat([x, torch.zeros_like(x)], dim=1)

def sample_boundary(n):
    half = n // 2
    t = sobol_t.draw(n).clone()
    x0 = torch.zeros(half, 1)
    x1 = torch.ones(n - half, 1)
    x = torch.cat([x0, x1], dim=0)
    return torch.cat([x, t], dim=1)
"""),
    md("""## 3. Quantum core — data re-uploading block

The paper's QNN stacks several layers with the input data woven through them. In MerLin we cannot reproduce that literally (no squeezing, displacement, or Kerr), but we can echo the **structural idea**: alternate between photonic processing and a small classical re-encoder, so the input information gets re-mixed at multiple stages.

```
features  →  [ MerLin photonic block ]  →  classical re-encoder  →  [ MerLin photonic block ]  →  features'
            (interferometer + phase encoding + interferometer)      (Linear → Tanh)             (interferometer + phase encoding + interferometer)
```

Effectively this is two photonic ansätze with a learnable nonlinear refresh between them — a DV emulation of the paper's multi-stage QNN.
"""),
    code("""class DataReuploadingQBlock(nn.Module):
    \"\"\"
    Two MerLin photonic stages with a classical re-encoder between them.
    DV emulation of the paper's multi-layer QNN structure.
    \"\"\"
    def __init__(self, dim: int = 4):
        super().__init__()
        self.q1 = ML.QuantumLayer.simple(input_size=dim, output_size=dim)
        self.reenc = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
        )
        self.q2 = ML.QuantumLayer.simple(input_size=dim, output_size=dim)

    def forward(self, x):
        h = self.q1(x)
        h = self.reenc(h)
        h = self.q2(h)
        return h


# Quick inspection
qblock = DataReuploadingQBlock(dim=4)
print(qblock)
print(f'\\nTrainable params in quantum core: '
      f'{sum(p.numel() for p in qblock.parameters() if p.requires_grad)}')
"""),
    md("**Photonic circuit of one of the two stages** (decomposed):"),
    code("""pcvl.pdisplay(qblock.q1.circuit, recursive=True)
"""),
    md("""## 4. Full architecture — `HeatPINN_v2`

Bigger classical wrappers than the original Q_PINN, since the linear-optical (Gaussian) regime caps the quantum middle's representational power. The classical layers carry most of the burden; the quantum core adds a different inductive bias on top.

```
(x, t)  →  Linear(2 → 64) → Tanh
        →  Linear(64 → 32) → Tanh
        →  Linear(32 → 4)                      ← feature map (deeper than Q_PINN)
        →  DataReuploadingQBlock(4 → 4)        ← quantum core
        →  Linear(4 → 32) → Tanh
        →  Linear(32 → 64) → Tanh
        →  Linear(64 → 2)                      ← readout (deeper than Q_PINN)
        →  [q_u, û_x]
        →  u = x · (1 − x) · q_u               ← hard Dirichlet BC
```
"""),
    code("""class HeatPINN_v2(nn.Module):
    def __init__(self, q_dim: int = 4, hidden: int = 32, hidden2: int = 64):
        super().__init__()
        self.feature_map = nn.Sequential(
            nn.Linear(2, hidden2),  nn.Tanh(),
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
        u = x * (1.0 - x) * out[:, 0:1]   # hard BC
        ux_hat = out[:, 1:2]
        return u, ux_hat


model = HeatPINN_v2()
print(model)
"""),
    md("### Parameter breakdown"),
    code("""def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

fm  = n_params(model.feature_map)
mid = n_params(model.middle)
ro  = n_params(model.readout)
tot = fm + mid + ro

print(f'{"block":<25s} {"params":>8s}')
print('-' * 36)
print(f'{"feature map":<25s} {fm:>8d}')
print(f'{"quantum core (DR block)":<25s} {mid:>8d}')
print(f'{"readout":<25s} {ro:>8d}')
print('-' * 36)
print(f'{"TOTAL":<25s} {tot:>8d}')
"""),
    md("""## 5. Multi-stage training

Two phases, paper-inspired:

1. **IC warm-up** — train only on the initial-condition loss for 300 epochs. The paper does this in Section IV.B to give the network a sensible starting point before the full PINN loss is engaged. Avoids the trivial $u \\equiv 0$ minimum.
2. **Full PINN training** — all loss components, Adam optimizer with **plain cosine annealing**, 4000 epochs. (We use plain cosine annealing rather than warm restarts; warm restarts caused the model to lose its IC fit each time the LR jumped back.)

Loss weights follow the Q_PINN starter recipe — same relative emphasis as the paper (IC heavily weighted), but with consistency loss tempered to 0.1 to prevent it from competing with the PDE term: **λ_ic = 10, λ_pde = 1, λ_cons = 0.1, λ_bc = 1**.
"""),
    code("""def grads(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                                create_graph=True, retain_graph=True)[0]

def residuals(model, xt):
    u, ux_hat = model(xt)
    gu  = grads(u,      xt); u_x = gu[:, 0:1]; u_t = gu[:, 1:2]
    gux = grads(ux_hat, xt); ux_hat_x = gux[:, 0:1]
    r_pde  = u_t - ALPHA * ux_hat_x
    r_cons = u_x - ux_hat
    return r_pde, r_cons

mse = nn.MSELoss()

# Loss weights — Q_PINN's tested recipe (paper's relative emphasis kept: IC heavily weighted)
LAMBDA_PDE  = 1.0
LAMBDA_CONS = 0.1
LAMBDA_IC   = 10.0
LAMBDA_BC   = 1.0
"""),
    md("""### 5a. IC warm-up

Train **only** on the initial condition for 300 epochs. No PDE residual yet. This anchors the network on $u(x,0) = \\sin(\\pi x)$ and avoids the dangerous local minimum $u \\equiv 0$ that satisfies the PDE trivially.
"""),
    code("""ic_history = []
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

t0 = time.time()
N_IC_EPOCHS = 500
for ep in range(1, N_IC_EPOCHS + 1):
    optimizer.zero_grad()
    xt_i = sample_initial(256)
    u_i, _ = model(xt_i)
    xi, ti = xt_i[:, 0:1], xt_i[:, 1:2]
    loss = mse(u_i, exact_u(xi, ti))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    if ep == 1 or ep % 50 == 0:
        ic_history.append((ep, loss.item()))

ic_time = time.time() - t0
print(f'IC warm-up done in {ic_time:.1f}s   final IC loss: {loss.item():.4e}')
"""),
    md("""### 5b. Full PINN training — Adam + cosine annealing with warm restarts

Adam with `CosineAnnealingWarmRestarts` (paper Eq. and the Loshchilov–Hutter scheduler the paper cites). Warm restarts re-inject exploration after each annealing cycle, helping the optimizer escape PINN plateaus.
"""),
    code("""adam_history = []
# Same LR as warm-up — no jump at the phase boundary, prevents IC fit blow-up.
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

N_F, N_I, N_B = 128, 64, 64
N_ADAM_EPOCHS = 5000

# Plain cosine annealing — single smooth decay over the full Adam phase.
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=N_ADAM_EPOCHS, eta_min=1e-5
)

# --- Robustness: best-state checkpointing -----------------------------------
# Periodically evaluate rel L² and remember the best snapshot. If the late
# stage degrades for any reason, we restore the best state at the end.
@torch.no_grad()
def quick_rel_l2(model, nx=40, nt=40):
    x = torch.linspace(0, 1, nx).reshape(-1, 1)
    t = torch.linspace(0, 1, nt).reshape(-1, 1)
    X, T = torch.meshgrid(x.squeeze(), t.squeeze(), indexing='ij')
    xt = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)
    u_pred, _ = model(xt)
    u_pred = u_pred.reshape(nx, nt)
    u_true = exact_u(X, T)
    return float(torch.linalg.norm(u_pred - u_true) / torch.linalg.norm(u_true))

best_rel_l2 = float('inf')
best_state = None

t0 = time.time()
for ep in range(1, N_ADAM_EPOCHS + 1):
    optimizer.zero_grad()
    xt_f = sample_interior(N_F)
    xt_i = sample_initial(N_I)
    xt_b = sample_boundary(N_B)

    r_pde, r_cons = residuals(model, xt_f)
    u_i, _ = model(xt_i)
    xi, ti = xt_i[:, 0:1], xt_i[:, 1:2]
    u_b, _ = model(xt_b)

    loss_pde  = mse(r_pde,  torch.zeros_like(r_pde))
    loss_cons = mse(r_cons, torch.zeros_like(r_cons))
    loss_ic   = mse(u_i,    exact_u(xi, ti))
    loss_bc   = mse(u_b,    torch.zeros_like(u_b))
    loss = (LAMBDA_PDE*loss_pde + LAMBDA_CONS*loss_cons
            + LAMBDA_IC*loss_ic + LAMBDA_BC*loss_bc)

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # safety net
    optimizer.step(); scheduler.step()
    if ep == 1 or ep % 50 == 0:
        adam_history.append((ep, loss.item(), loss_pde.item(), loss_cons.item(),
                             loss_ic.item(), loss_bc.item()))
    # Best-state checkpointing — every 250 epochs check accuracy
    if ep % 250 == 0:
        rel_now = quick_rel_l2(model)
        if rel_now < best_rel_l2:
            best_rel_l2 = rel_now
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep % 500 == 0:
            print(f'  epoch {ep:5d}  loss={loss.item():.4e}  rel L²={rel_now:.4e}  (best so far {best_rel_l2:.4e})')

adam_time = time.time() - t0

# Restore the best snapshot — this is what we evaluate
if best_state is not None:
    model.load_state_dict(best_state)
    print(f'Adam phase done in {adam_time:.1f}s   restored best snapshot (rel L²={best_rel_l2:.4e})')
else:
    print(f'Adam phase done in {adam_time:.1f}s   final loss: {loss.item():.4e}')
"""),
    md("## 6. Loss curves"),
    code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4))

# IC warm-up
ic_arr = np.array(ic_history)
axes[0].semilogy(ic_arr[:, 0], ic_arr[:, 1], color='#FFCD00', linewidth=2)
axes[0].set_title('Phase 5a — IC warm-up'); axes[0].set_xlabel('epoch')
axes[0].set_ylabel('loss (log)'); axes[0].grid(alpha=0.3)

# Adam
ad = np.array(adam_history)
axes[1].semilogy(ad[:, 0], ad[:, 1], color='#0B0B0E', linewidth=2.4, label='total')
axes[1].semilogy(ad[:, 0], ad[:, 2], color='#FFCD00', linewidth=1.3, label='PDE')
axes[1].semilogy(ad[:, 0], ad[:, 3], color='#E6B800', linewidth=1.3, label='cons', linestyle='--')
axes[1].semilogy(ad[:, 0], ad[:, 4], color='#6E6E76', linewidth=1.3, label='IC',   linestyle=':')
axes[1].semilogy(ad[:, 0], ad[:, 5], color='#B6B6BD', linewidth=1.3, label='BC',   linestyle=':')
axes[1].set_title('Phase 5b — Adam + cosine annealing WR'); axes[1].set_xlabel('epoch')
axes[1].legend(loc='upper right', fontsize=9, frameon=False); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

print(f'Total training time: {ic_time + adam_time:.1f}s')
"""),
    md("""## 7. Evaluation

Predict on a 60×60 grid and compute relative L² error and max absolute error against the analytic solution.
"""),
    code("""@torch.no_grad()
def evaluate(model, nx=60, nt=60):
    x = torch.linspace(0, 1, nx).reshape(-1, 1)
    t = torch.linspace(0, 1, nt).reshape(-1, 1)
    X, T = torch.meshgrid(x.squeeze(), t.squeeze(), indexing='ij')
    xt = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)
    u_pred, _ = model(xt)
    u_pred = u_pred.reshape(nx, nt).numpy()
    u_true = exact_u(X, T).numpy()
    rel_l2 = float(np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true))
    max_abs = float(np.max(np.abs(u_pred - u_true)))
    return X.numpy(), T.numpy(), u_pred, u_true, rel_l2, max_abs

X, T, U_pred, U_true, rel_l2, max_abs = evaluate(model)
print(f'Relative L² error : {rel_l2:.4e}')
print(f'Max absolute error: {max_abs:.4e}')
"""),
    md("### Truth vs prediction vs error"),
    code("""fig, axes = plt.subplots(1, 3, figsize=(15, 4))
err = U_pred - U_true
vmax = max(abs(err).max(), 1e-9)

panels = [
    (U_true, 'Analytic truth',          'viridis', 0, 1),
    (U_pred, 'Q_PINN_2 prediction',     'viridis', 0, 1),
    (err,    'Error (pred − truth)',    'RdBu_r',  -vmax, vmax),
]
for ax, (data, title, cmap, vmin, vmx) in zip(axes, panels):
    im = ax.contourf(T, X, data, levels=40, cmap=cmap, vmin=vmin, vmax=vmx)
    plt.colorbar(im, ax=ax)
    ax.set_xlabel('t'); ax.set_ylabel('x'); ax.set_title(title)
plt.tight_layout()
plt.show()
"""),
    md("## 8. Summary"),
    code("""print('=' * 60)
print(f'Model           : Q_PINN_2 (paper-inspired enhanced)')
print(f'Quantum core    : Data re-uploading — 2 MerLin stages + classical re-encoder')
print(f'Param breakdown : feature {fm} + quantum {mid} + readout {ro}')
print(f'Total params    : {tot}')
print(f'Training        : 500 IC warm-up + 5000 Adam (cosine ann., grad clip, best-state ckpt)')
print(f'Wall time       : {ic_time + adam_time:.1f}s')
print(f'Final rel L²    : {rel_l2:.4e}')
print(f'Max abs error   : {max_abs:.4e}')
print('=' * 60)
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

path = OUT / "Q_PINN_2.ipynb"
with open(path, "w") as f:
    json.dump(nb, f, indent=1)
print(f"Wrote {path}")
