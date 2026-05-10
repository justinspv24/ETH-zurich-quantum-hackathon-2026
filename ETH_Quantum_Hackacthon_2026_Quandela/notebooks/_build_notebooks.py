"""
Generate the three explanatory notebooks (C_PINN, Q_PINN, Matched_MLP) from
a single source of truth. Each notebook is self-contained — no imports from
experiments/.

Run once:   python notebooks/_build_notebooks.py
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent

def md(text):       return {"cell_type": "markdown", "metadata": {}, "source": text}
def code(text):     return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text}

def make_nb(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

def save(nb, name):
    path = OUT / name
    with open(path, "w") as f:
        json.dump(nb, f, indent=1)
    print(f"Wrote {path}")

# -----------------------------------------------------------------------------
# Shared cell snippets
# -----------------------------------------------------------------------------

INTRO_CONTEXT = """
> **Photo Fridge — ETH Quantum Hackathon 2026 / Quandela PINN Challenge.**
> This is a single-seed pedagogical walkthrough. The 10-seed multi-seed benchmark
> lives in `experiments/run_ablation.py`.
"""

PROBLEM_MD = """## 2. The problem — 1D heat equation

We solve the heat equation on the unit square in space-time:

$$
\\frac{\\partial u}{\\partial t} = \\alpha \\frac{\\partial^2 u}{\\partial x^2}, \\qquad x \\in [0,1], \\; t \\in [0,1], \\; \\alpha = 0.1
$$

with initial condition $u(x,0) = \\sin(\\pi x)$ and boundary conditions $u(0,t) = u(1,t) = 0$.

The analytic solution is

$$
u(x,t) = e^{-\\alpha \\pi^{2} t}\\sin(\\pi x)
$$

— used **only for evaluation and the IC**, never injected into the PDE residual. PINNs are physics-driven, not data-driven.
"""

PROBLEM_CODE = """ALPHA = 0.1

def exact_u(x, t):
    return torch.exp(-ALPHA * math.pi**2 * t) * torch.sin(math.pi * x)

def sample_interior(n):
    x = torch.rand(n, 1)
    t = torch.rand(n, 1)
    xt = torch.cat([x, t], dim=1)
    xt.requires_grad_(True)
    return xt

def sample_initial(n):
    x = torch.rand(n, 1)
    return torch.cat([x, torch.zeros_like(x)], dim=1)

def sample_boundary(n):
    half = n // 2
    t = torch.rand(n, 1)
    x0 = torch.zeros(half, 1)
    x1 = torch.ones(n - half, 1)
    x = torch.cat([x0, x1], dim=0)
    return torch.cat([x, t], dim=1)

print("Problem: 1D heat equation, alpha =", ALPHA)
"""

GRADS_FN = """def grads(y, x):
    return torch.autograd.grad(
        y, x,
        grad_outputs=torch.ones_like(y),
        create_graph=True, retain_graph=True,
    )[0]
"""

# =============================================================================
# C_PINN.ipynb
# =============================================================================
c_pinn = make_nb([
    md("""# C_PINN — Classical Physics-Informed Neural Network

The **strong absolute baseline** in our investigation. A standard, flat PINN that maps `(x, t) → u` directly through a single MLP. No quantum components anywhere.

This is the model from `mlp_pinn_heat_equation_ETH_hackathon.ipynb`, distilled into a self-contained walkthrough.
""" + INTRO_CONTEXT),
    md("""**What this notebook covers**

1. Setup
2. The 1D heat equation problem
3. The flat MLP architecture (with parameter breakdown)
4. PDE residual via direct second-order autograd
5. Training (300 Adam epochs)
6. Training curve
7. Evaluation on a grid
8. Visualizations: truth, prediction, error
9. Summary
"""),
    md("## 1. Setup\n\nImports and reproducibility seeds."),
    code("""import math, time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_default_dtype(torch.float32)

print(f"torch  {torch.__version__}")
print(f"numpy  {np.__version__}")
"""),
    md(PROBLEM_MD),
    code(PROBLEM_CODE),
    md("""## 3. The model — flat MLP

A standard PINN regressor: depth-4 MLP, hidden width 32, Tanh activations, single scalar output `u`.

```
input  (x, t)  ──>  Linear(2 → 32) → Tanh
                ──>  Linear(32 → 32) → Tanh    ┐
                ──>  Linear(32 → 32) → Tanh    │ four hidden layers
                ──>  Linear(32 → 32) → Tanh    ┘
                ──>  Linear(32 → 1)
output:    u
```

No sandwich, no quantum, no auxiliary derivative — the simplest thing that works.
"""),
    code("""class FlatMLPPINN(nn.Module):
    def __init__(self, hidden=32, depth=4):
        super().__init__()
        layers = [nn.Linear(2, hidden), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, xt):
        return self.net(xt)

model = FlatMLPPINN()
print(model)
"""),
    md("### Parameter breakdown\n\nLayer-by-layer count and the total."),
    code("""print(f"{'layer':<25s} {'shape':<22s} {'params':>8s}")
print("-" * 58)
total = 0
for name, p in model.named_parameters():
    if not p.requires_grad: continue
    total += p.numel()
    print(f"{name:<25s} {str(tuple(p.shape)):<22s} {p.numel():>8d}")
print("-" * 58)
print(f"{'TOTAL':<25s} {'':22s} {total:>8d}")
"""),
    md("""## 4. PDE residual — direct second-order autograd

For C_PINN we differentiate the network output `u` twice with respect to `(x, t)` to compute

$$
r(x, t) = \\frac{\\partial u}{\\partial t} - \\alpha \\frac{\\partial^2 u}{\\partial x^2}
$$

using two backward passes. This works fine for a flat MLP. (For Q_PINN we'll switch to an auxiliary-derivative trick because second-order autograd through the quantum layer is expensive.)
"""),
    code(GRADS_FN + """

def pde_residual(model, xt):
    u = model(xt)
    g = grads(u, xt)
    u_x = g[:, 0:1]
    u_t = g[:, 1:2]
    g2 = grads(u_x, xt)
    u_xx = g2[:, 0:1]
    return u_t - ALPHA * u_xx
"""),
    md("""## 5. Training

Hyperparameters (matching the classical-PINN starter notebook):

| Setting              | Value |
|----------------------|-------|
| Epochs               | 300   |
| Optimizer / lr       | Adam, 1e-3 |
| Collocation points   | 256   |
| Initial-cond. points | 128   |
| Boundary points      | 128   |
| λ\\_pde / λ\\_ic / λ\\_bc | 1 / 10 / 10 |
"""),
    code("""mse = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

n_f, n_i, n_b = 256, 128, 128
LAMBDA_PDE, LAMBDA_IC, LAMBDA_BC = 1.0, 10.0, 10.0

history = []
t0 = time.time()
for ep in range(1, 301):
    optimizer.zero_grad()
    xt_f = sample_interior(n_f)
    xt_i = sample_initial(n_i)
    xt_b = sample_boundary(n_b)

    r = pde_residual(model, xt_f)
    u_i = model(xt_i)
    xi, ti = xt_i[:, 0:1], xt_i[:, 1:2]
    u_b = model(xt_b)

    loss_pde = mse(r,    torch.zeros_like(r))
    loss_ic  = mse(u_i,  exact_u(xi, ti))
    loss_bc  = mse(u_b,  torch.zeros_like(u_b))
    loss = LAMBDA_PDE*loss_pde + LAMBDA_IC*loss_ic + LAMBDA_BC*loss_bc

    loss.backward()
    optimizer.step()
    if ep == 1 or ep % 25 == 0:
        history.append((ep, float(loss.item()), float(loss_pde), float(loss_ic), float(loss_bc)))

train_time = time.time() - t0
print(f"Training finished in {train_time:.2f}s ({300/train_time:.0f} epochs/s)")
"""),
    md("## 6. Training curves\n\nTotal loss and its components, semilog."),
    code("""hist = np.array(history)
ep, total, pde_l, ic_l, bc_l = hist[:, 0], hist[:, 1], hist[:, 2], hist[:, 3], hist[:, 4]

plt.figure(figsize=(8.5, 4))
plt.semilogy(ep, total,  color='#0B0B0E', linewidth=2.5, label='total')
plt.semilogy(ep, pde_l,  color='#6E6E76', linewidth=1.5, label='PDE',     linestyle='--')
plt.semilogy(ep, ic_l,   color='#FFCD00', linewidth=1.5, label='IC')
plt.semilogy(ep, bc_l,   color='#B6B6BD', linewidth=1.5, label='BC',      linestyle=':')
plt.xlabel('Epoch')
plt.ylabel('Loss (log)')
plt.title('C_PINN training — total and component losses')
plt.legend(loc='upper right', frameon=False)
plt.grid(alpha=0.25)
plt.tight_layout()
plt.show()
"""),
    md("""## 7. Evaluation

Evaluate on a 60×60 grid in `(x, t)` and compute:
- relative L² error  $= \\| u_\\theta - u_{\\text{true}}\\|_2 / \\|u_{\\text{true}}\\|_2$
- max absolute error
"""),
    code("""@torch.no_grad()
def evaluate(model, nx=60, nt=60):
    x = torch.linspace(0, 1, nx).reshape(-1, 1)
    t = torch.linspace(0, 1, nt).reshape(-1, 1)
    X, T = torch.meshgrid(x.squeeze(), t.squeeze(), indexing='ij')
    xt = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)
    u_pred = model(xt).reshape(nx, nt).numpy()
    u_true = exact_u(X, T).numpy()
    rel_l2 = float(np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true))
    max_abs = float(np.max(np.abs(u_pred - u_true)))
    return X.numpy(), T.numpy(), u_pred, u_true, rel_l2, max_abs

X, T, U_pred, U_true, rel_l2, max_abs = evaluate(model)
print(f"Relative L² error : {rel_l2:.4e}")
print(f"Max absolute error: {max_abs:.4e}")
"""),
    md("### Truth vs prediction vs error map"),
    code("""fig, axes = plt.subplots(1, 3, figsize=(15, 4))
err = U_pred - U_true
vmax = max(abs(err).max(), 1e-9)

panels = [
    (U_true, 'Analytic truth',       'viridis', 0, 1),
    (U_pred, 'C_PINN prediction',    'viridis', 0, 1),
    (err,    'Error (pred − truth)', 'RdBu_r',  -vmax, vmax),
]
for ax, (data, title, cmap, vmin, vmx) in zip(axes, panels):
    im = ax.contourf(T, X, data, levels=30, cmap=cmap, vmin=vmin, vmax=vmx)
    plt.colorbar(im, ax=ax)
    ax.set_xlabel('t'); ax.set_ylabel('x'); ax.set_title(title)
plt.tight_layout()
plt.show()
"""),
    md("## 8. Summary"),
    code("""total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("=" * 50)
print(f"Model           : C_PINN (flat MLP)")
print(f"Architecture    : 2 → 32 → 32 → 32 → 32 → 1, Tanh")
print(f"Hidden layers   : 4")
print(f"Total params    : {total_params:,}")
print(f"Training epochs : 300 (Adam, lr=1e-3)")
print(f"Training time   : {train_time:.2f}s")
print(f"Rel L² error    : {rel_l2:.4e}")
print(f"Max abs error   : {max_abs:.4e}")
print("=" * 50)
print("Compare with Q_PINN.ipynb and Matched_MLP.ipynb.")
"""),
])
save(c_pinn, "C_PINN.ipynb")


# =============================================================================
# Q_PINN.ipynb
# =============================================================================
q_pinn = make_nb([
    md("""# Q_PINN — Quantum-enhanced PINN with MerLin

The **candidate** model. A "sandwich" architecture:

```
(x, t)  ──>  classical feature map  ──>  MerLin photonic quantum layer  ──>  classical readout  ──>  [u, û_x]
                  (2 → 16 → 4)              (4 → 4, photonic)                (4 → 16 → 2)
```

with a **hard boundary condition** built in (`u = x(1−x)·q_u`) and an **auxiliary-derivative trick** that avoids second-order autograd through the quantum layer.
""" + INTRO_CONTEXT),
    md("""**What this notebook covers**

1. Setup (incl. MerLin / Perceval imports)
2. The 1D heat equation
3. The sandwich architecture, component by component:
   - Feature map (classical)
   - **MerLin quantum layer — with the photonic circuit diagram printed inline**
   - Readout (classical)
   - Putting them together (`HeatPINN`)
4. PDE residual with the auxiliary-derivative trick
5. Training (300 Adam epochs)
6. Training curve
7. Evaluation
8. Visualizations
9. Summary
"""),
    md("## 1. Setup"),
    code("""import math, time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

import merlin as ML
import perceval as pcvl

SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_default_dtype(torch.float32)

print(f"torch    {torch.__version__}")
print(f"merlin   {getattr(ML, '__version__', '?')}")
print(f"perceval {getattr(pcvl, '__version__', '?')}")
"""),
    md(PROBLEM_MD),
    code(PROBLEM_CODE),
    md("""## 3. The sandwich architecture

```
                 ┌──────────────────┐    ┌──────────────────────┐    ┌──────────────────┐
   (x, t)  ──>   │  feature map     │ ──>│  MerLin quantum      │ ──>│  readout         │ ──>  [q_u, û_x]
                 │  classical MLP   │    │  photonic 4 → 4      │    │  classical MLP   │
                 │  2 → 16 → 4      │    │  trainable phases    │    │  4 → 16 → 2      │
                 └──────────────────┘    └──────────────────────┘    └──────────────────┘

                          u = x · (1 − x) · q_u           ← hard Dirichlet BC built in
                          û_x ≈ ∂u/∂x                     ← auxiliary derivative output
```

We'll build each block separately so you can inspect them, then assemble the full `HeatPINN` model.
"""),
    md("### 3a. Feature map — classical\n\nA tiny MLP that lifts the 2-D input `(x, t)` into a 4-D feature vector that the photonic layer can ingest."),
    code("""feature_map = nn.Sequential(
    nn.Linear(2, 16), nn.Tanh(),
    nn.Linear(16, 4),
)
print(feature_map)
print(f"\\nfeature map params: {sum(p.numel() for p in feature_map.parameters()):,}")
print(f"hidden layers      : 1 (16 units, Tanh)")
"""),
    md("""### 3b. MerLin quantum layer — the candidate

`ML.QuantumLayer.simple(input_size=4, output_size=4)` builds a parameterized photonic circuit. Inputs are encoded as phase-shifter angles; outputs are derived from photon-detection probabilities at the end of the circuit.

We call `ML.QuantumLayer.simple(...)` and then **print the underlying photonic circuit diagram** with `pcvl.pdisplay`.
"""),
    code("""quantum = ML.QuantumLayer.simple(input_size=4, output_size=4)
print(quantum)
"""),
    md("**Photonic circuit diagram** (rendered by Perceval) — high-level view, with the two trainable interferometers shown as `CPLX` blocks:"),
    code("""# Inline SVG of the optical circuit MerLin synthesised
pcvl.pdisplay(quantum.circuit)
"""),
    md("""**Decomposed view** — same circuit with `recursive=True`, so the `CPLX` blocks are unrolled into their underlying mesh of beam splitters (`BS`) and phase shifters (`PS`).

Each `BS` is a tunable beam splitter that interferes two adjacent modes; each `PS` is a tunable phase shifter on a single mode. Counting them inside this view gives the actual photonic-circuit depth and the exact number of trainable optical knobs.
"""),
    code("""# Decomposed circuit — every internal beam-splitter and phase-shifter exposed
pcvl.pdisplay(quantum.circuit, recursive=True)
"""),
    md("**Circuit anatomy** — modes, parameters, structure:"),
    code("""circ = quantum.circuit
print(f"Number of optical modes     : {circ.m}")
print(f"Trainable photonic params   : {sum(p.numel() for p in quantum.parameters() if p.requires_grad)}")
print(f"Total circuit depth (gates) : {len(circ._components) if hasattr(circ, '_components') else 'n/a'}")
print(f"Component types in circuit  :")
seen = set()
try:
    for _, comp in circ:
        seen.add(type(comp).__name__)
except Exception:
    pass
for c in seen:
    print(f"  - {c}")
"""),
    md("### 3c. Readout — classical\n\nMaps the 4-D photonic output to two scalars: a raw `q_u` (which becomes `u` after the hard-BC multiplier) and an auxiliary derivative estimate `û_x`."),
    code("""readout = nn.Sequential(
    nn.Linear(4, 16), nn.Tanh(),
    nn.Linear(16, 2),
)
print(readout)
print(f"\\nreadout params: {sum(p.numel() for p in readout.parameters()):,}")
print(f"hidden layers : 1 (16 units, Tanh)")
"""),
    md("""### 3d. Putting it all together — `HeatPINN`

The wrapper holds the three blocks plus the hard-BC trick.
"""),
    code("""class HeatPINN(nn.Module):
    def __init__(self, middle_block, feature_size=4, hidden=16):
        super().__init__()
        self.feature_map = nn.Sequential(
            nn.Linear(2, hidden), nn.Tanh(),
            nn.Linear(hidden, feature_size),
        )
        self.middle = middle_block          # ← the swap point
        self.readout = nn.Sequential(
            nn.Linear(feature_size, hidden), nn.Tanh(),
            nn.Linear(hidden, 2),
        )

    def forward(self, xt):
        x = xt[:, 0:1]
        z = self.feature_map(xt)
        q = self.middle(z)
        out = self.readout(q)
        u = x * (1.0 - x) * out[:, 0:1]      # hard Dirichlet BC
        ux_hat = out[:, 1:2]                 # auxiliary derivative
        return u, ux_hat

model = HeatPINN(ML.QuantumLayer.simple(input_size=4, output_size=4))
print(model)
"""),
    md("### Parameter breakdown — block by block"),
    code("""def count(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

fm  = count(model.feature_map)
mid = count(model.middle)
ro  = count(model.readout)
total = fm + mid + ro

print(f"{'block':<20s} {'params':>8s}")
print("-" * 32)
print(f"{'feature map (cls)':<20s} {fm:>8d}")
print(f"{'middle (quantum)':<20s} {mid:>8d}    ← MerLin photonic layer")
print(f"{'readout (cls)':<20s} {ro:>8d}")
print("-" * 32)
print(f"{'TOTAL':<20s} {total:>8d}")
"""),
    md("""## 4. PDE residual — auxiliary-derivative trick

A direct PINN would need `∂²u/∂x²`, which means **two** backward passes through the quantum layer. The MerLin layer is differentiable but each backward pass is expensive, so we sidestep this:

The model already outputs an auxiliary derivative `û_x`. We use it as a stand-in for `∂u/∂x` and only differentiate it **once** to estimate `∂²u/∂x²`.

PDE residual:
$$
r_{\\text{pde}} = \\frac{\\partial u}{\\partial t} - \\alpha \\frac{\\partial \\hat u_x}{\\partial x}
$$

Consistency residual (keeps `û_x` honest):
$$
r_{\\text{cons}} = \\frac{\\partial u}{\\partial x} - \\hat u_x
$$
"""),
    code(GRADS_FN + """

def residuals(model, xt):
    u, ux_hat = model(xt)
    gu  = grads(u,      xt); u_x      = gu[:, 0:1]; u_t = gu[:, 1:2]
    gux = grads(ux_hat, xt); ux_hat_x = gux[:, 0:1]
    r_pde  = u_t - ALPHA * ux_hat_x
    r_cons = u_x - ux_hat
    return r_pde, r_cons
"""),
    md("""## 5. Training

Hyperparameters (matching the MerLin starter notebook):

| Setting                  | Value |
|--------------------------|-------|
| Epochs                   | 300   |
| Optimizer / lr           | Adam, **1e-2** (10× higher than C_PINN) |
| Collocation points       | 64    |
| IC / BC points           | 64 / 64 |
| λ\\_pde / λ\\_cons / λ\\_ic / λ\\_bc | 1 / 0.1 / 10 / 1 |

Smaller batches because each forward pass through the photonic layer is the slow step.
"""),
    code("""mse = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

n_f, n_i, n_b = 64, 64, 64
LAMBDA_F, LAMBDA_C, LAMBDA_I, LAMBDA_B = 1.0, 0.1, 10.0, 1.0

history = []
t0 = time.time()
for ep in range(1, 301):
    optimizer.zero_grad()
    xt_f = sample_interior(n_f)
    xt_i = sample_initial(n_i)
    xt_b = sample_boundary(n_b)

    r_pde, r_cons = residuals(model, xt_f)
    u_i, _ = model(xt_i)
    xi, ti = xt_i[:, 0:1], xt_i[:, 1:2]
    u_b, _ = model(xt_b)

    loss_pde  = mse(r_pde,  torch.zeros_like(r_pde))
    loss_cons = mse(r_cons, torch.zeros_like(r_cons))
    loss_ic   = mse(u_i,    exact_u(xi, ti))
    loss_bc   = mse(u_b,    torch.zeros_like(u_b))
    loss = LAMBDA_F*loss_pde + LAMBDA_C*loss_cons + LAMBDA_I*loss_ic + LAMBDA_B*loss_bc

    loss.backward()
    optimizer.step()
    if ep == 1 or ep % 25 == 0:
        history.append((ep, float(loss), float(loss_pde), float(loss_cons), float(loss_ic), float(loss_bc)))

train_time = time.time() - t0
print(f"Training finished in {train_time:.2f}s  ({300/train_time:.1f} epochs/s)")
"""),
    md("## 6. Training curves"),
    code("""hist = np.array(history)
ep, total, pde_l, cons_l, ic_l, bc_l = hist[:, 0], hist[:, 1], hist[:, 2], hist[:, 3], hist[:, 4], hist[:, 5]

plt.figure(figsize=(8.5, 4))
plt.semilogy(ep, total,  color='#0B0B0E', linewidth=2.5, label='total')
plt.semilogy(ep, pde_l,  color='#FFCD00', linewidth=1.5, label='PDE')
plt.semilogy(ep, cons_l, color='#E6B800', linewidth=1.5, label='consistency', linestyle='--')
plt.semilogy(ep, ic_l,   color='#6E6E76', linewidth=1.5, label='IC',          linestyle=':')
plt.semilogy(ep, bc_l,   color='#B6B6BD', linewidth=1.5, label='BC',          linestyle=':')
plt.xlabel('Epoch'); plt.ylabel('Loss (log)')
plt.title('Q_PINN training — total and component losses')
plt.legend(loc='upper right', frameon=False)
plt.grid(alpha=0.25)
plt.tight_layout()
plt.show()
"""),
    md("## 7. Evaluation\n\nThe model returns `(u, û_x)` — we keep only `u` for the L² error."),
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
print(f"Relative L² error : {rel_l2:.4e}")
print(f"Max absolute error: {max_abs:.4e}")
"""),
    md("### Truth vs prediction vs error map"),
    code("""fig, axes = plt.subplots(1, 3, figsize=(15, 4))
err = U_pred - U_true
vmax = max(abs(err).max(), 1e-9)

panels = [
    (U_true, 'Analytic truth',     'viridis', 0, 1),
    (U_pred, 'Q_PINN prediction',  'viridis', 0, 1),
    (err,    'Error (pred − truth)', 'RdBu_r', -vmax, vmax),
]
for ax, (data, title, cmap, vmin, vmx) in zip(axes, panels):
    im = ax.contourf(T, X, data, levels=30, cmap=cmap, vmin=vmin, vmax=vmx)
    plt.colorbar(im, ax=ax)
    ax.set_xlabel('t'); ax.set_ylabel('x'); ax.set_title(title)
plt.tight_layout()
plt.show()
"""),
    md("## 8. Summary"),
    code("""print("=" * 60)
print(f"Model           : Q_PINN (sandwich · MerLin photonic middle)")
print(f"Architecture    : 2 → 16 → 4 ─[photonic 4→4]─ 4 → 16 → 2")
print(f"Hidden layers   : 1 (feature map) + photonic + 1 (readout)")
print(f"Param breakdown : feature {fm}  + quantum {mid}  + readout {ro}")
print(f"Total params    : {total}")
print(f"Training epochs : 300 (Adam, lr=1e-2)")
print(f"Training time   : {train_time:.2f}s   ← much slower per epoch than C_PINN")
print(f"Rel L² error    : {rel_l2:.4e}")
print(f"Max abs error   : {max_abs:.4e}")
print("=" * 60)
print("Compare with C_PINN.ipynb (different architecture entirely)")
print("and  Matched_MLP.ipynb (same sandwich, classical middle).")
"""),
])
save(q_pinn, "Q_PINN.ipynb")


# =============================================================================
# Matched_MLP.ipynb
# =============================================================================
matched = make_nb([
    md("""# Matched MLP — the controlled ablation

The **control**. Identical to Q_PINN in every respect except the middle block, which is replaced with a tiny classical MLP that has the **same parameter count** as the MerLin layer (40 params).

This is the cleanest possible isolation of the quantum layer's contribution: same feature map, same readout, same hard BC, same auxiliary-derivative trick, same training pipeline. Only the middle differs.
""" + INTRO_CONTEXT),
    md("""**What this notebook covers**

1. Setup
2. The 1D heat equation
3. The sandwich architecture, component by component:
   - Feature map (classical, **identical to Q_PINN**)
   - **Tiny classical MLP middle** — the whole point of this notebook
   - Readout (classical, **identical to Q_PINN**)
   - Putting them together (`HeatPINN`)
4. PDE residual with the auxiliary-derivative trick (same as Q_PINN)
5. Training (same hyperparameters as Q_PINN)
6. Training curve
7. Evaluation
8. Visualizations
9. Summary
"""),
    md("## 1. Setup"),
    code("""import math, time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_default_dtype(torch.float32)

print(f"torch  {torch.__version__}")
"""),
    md(PROBLEM_MD),
    code(PROBLEM_CODE),
    md("""## 3. The sandwich architecture (with classical middle)

```
                 ┌──────────────────┐    ┌──────────────────────┐    ┌──────────────────┐
   (x, t)  ──>   │  feature map     │ ──>│  tiny classical MLP  │ ──>│  readout         │ ──>  [q_u, û_x]
                 │  2 → 16 → 4      │    │  4 → 4 → 4 (Tanh)    │    │  4 → 16 → 2      │
                 └──────────────────┘    └──────────────────────┘    └──────────────────┘
                                                  ↑
                                          ONLY this changes vs Q_PINN
```

Every block outside the middle is byte-for-byte identical to the Q_PINN notebook.
"""),
    md("### 3a. Feature map — identical to Q_PINN"),
    code("""feature_map = nn.Sequential(
    nn.Linear(2, 16), nn.Tanh(),
    nn.Linear(16, 4),
)
print(feature_map)
print(f"\\nfeature map params: {sum(p.numel() for p in feature_map.parameters()):,}")
print(f"hidden layers      : 1 (16 units, Tanh)")
"""),
    md("""### 3b. The tiny classical middle — `MatchedMLPBlock`

A `Linear(4 → 4) → Tanh → Linear(4 → 4)` block. Two linear layers, no expansion.

| Layer            | weights | bias | params |
|------------------|---------|------|--------|
| Linear(4 → 4)    | 4·4=16  | 4    | 20     |
| Tanh             | —       | —    |  0     |
| Linear(4 → 4)    | 4·4=16  | 4    | 20     |
| **TOTAL**        |         |      | **40** |

Exactly 40 trainable parameters — matching the MerLin photonic layer's count.
"""),
    code("""class MatchedMLPBlock(nn.Module):
    \"\"\"Classical 4 → 4 → 4 MLP, ~40 params, matches the MerLin layer.\"\"\"
    def __init__(self, dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, dim),
        )
    def forward(self, x):
        return self.net(x)

middle = MatchedMLPBlock()
print(middle)
print(f"\\nmiddle params: {sum(p.numel() for p in middle.parameters())}")
"""),
    md("### 3c. Readout — identical to Q_PINN"),
    code("""readout = nn.Sequential(
    nn.Linear(4, 16), nn.Tanh(),
    nn.Linear(16, 2),
)
print(readout)
print(f"\\nreadout params: {sum(p.numel() for p in readout.parameters()):,}")
print(f"hidden layers : 1 (16 units, Tanh)")
"""),
    md("""### 3d. Putting it all together

We reuse the **same `HeatPINN` wrapper** as Q_PINN — only the middle block is different.
"""),
    code("""class HeatPINN(nn.Module):
    def __init__(self, middle_block, feature_size=4, hidden=16):
        super().__init__()
        self.feature_map = nn.Sequential(
            nn.Linear(2, hidden), nn.Tanh(),
            nn.Linear(hidden, feature_size),
        )
        self.middle = middle_block          # ← ONLY THIS DIFFERS FROM Q_PINN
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

model = HeatPINN(MatchedMLPBlock())
print(model)
"""),
    md("### Parameter breakdown\n\nShould be identical to Q_PINN's 270 total — by construction."),
    code("""def count(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

fm  = count(model.feature_map)
mid = count(model.middle)
ro  = count(model.readout)
total = fm + mid + ro

print(f"{'block':<22s} {'params':>8s}")
print("-" * 34)
print(f"{'feature map (cls)':<22s} {fm:>8d}")
print(f"{'middle (cls MLP)':<22s} {mid:>8d}    ← classical, matches MerLin's 40")
print(f"{'readout (cls)':<22s} {ro:>8d}")
print("-" * 34)
print(f"{'TOTAL':<22s} {total:>8d}    (= Q_PINN total)")
"""),
    md("""## 4. PDE residual — same auxiliary-derivative trick

We use the same trick as Q_PINN even though we don't strictly need it (a tiny classical MLP would tolerate direct second-order autograd just fine). Keeping the trick identical means **the only variable between Q_PINN and Matched MLP is the middle block** — including the loss landscape.
"""),
    code(GRADS_FN + """

def residuals(model, xt):
    u, ux_hat = model(xt)
    gu  = grads(u,      xt); u_x      = gu[:, 0:1]; u_t = gu[:, 1:2]
    gux = grads(ux_hat, xt); ux_hat_x = gux[:, 0:1]
    r_pde  = u_t - ALPHA * ux_hat_x
    r_cons = u_x - ux_hat
    return r_pde, r_cons
"""),
    md("""## 5. Training

Same hyperparameters as Q_PINN — anything different here would invalidate the comparison.

| Setting                  | Value |
|--------------------------|-------|
| Epochs                   | 300   |
| Optimizer / lr           | Adam, 1e-2 |
| Collocation / IC / BC    | 64 / 64 / 64 |
| λ\\_pde / λ\\_cons / λ\\_ic / λ\\_bc | 1 / 0.1 / 10 / 1 |
"""),
    code("""mse = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

n_f, n_i, n_b = 64, 64, 64
LAMBDA_F, LAMBDA_C, LAMBDA_I, LAMBDA_B = 1.0, 0.1, 10.0, 1.0

history = []
t0 = time.time()
for ep in range(1, 301):
    optimizer.zero_grad()
    xt_f = sample_interior(n_f)
    xt_i = sample_initial(n_i)
    xt_b = sample_boundary(n_b)

    r_pde, r_cons = residuals(model, xt_f)
    u_i, _ = model(xt_i)
    xi, ti = xt_i[:, 0:1], xt_i[:, 1:2]
    u_b, _ = model(xt_b)

    loss_pde  = mse(r_pde,  torch.zeros_like(r_pde))
    loss_cons = mse(r_cons, torch.zeros_like(r_cons))
    loss_ic   = mse(u_i,    exact_u(xi, ti))
    loss_bc   = mse(u_b,    torch.zeros_like(u_b))
    loss = LAMBDA_F*loss_pde + LAMBDA_C*loss_cons + LAMBDA_I*loss_ic + LAMBDA_B*loss_bc

    loss.backward()
    optimizer.step()
    if ep == 1 or ep % 25 == 0:
        history.append((ep, float(loss), float(loss_pde), float(loss_cons), float(loss_ic), float(loss_bc)))

train_time = time.time() - t0
print(f"Training finished in {train_time:.2f}s  ({300/train_time:.0f} epochs/s)")
"""),
    md("## 6. Training curves"),
    code("""hist = np.array(history)
ep, total, pde_l, cons_l, ic_l, bc_l = hist[:, 0], hist[:, 1], hist[:, 2], hist[:, 3], hist[:, 4], hist[:, 5]

plt.figure(figsize=(8.5, 4))
plt.semilogy(ep, total,  color='#0B0B0E', linewidth=2.5, label='total')
plt.semilogy(ep, pde_l,  color='#6E6E76', linewidth=1.5, label='PDE')
plt.semilogy(ep, cons_l, color='#B6B6BD', linewidth=1.5, label='consistency', linestyle='--')
plt.semilogy(ep, ic_l,   color='#FFCD00', linewidth=1.5, label='IC')
plt.semilogy(ep, bc_l,   color='#E6B800', linewidth=1.5, label='BC',          linestyle=':')
plt.xlabel('Epoch'); plt.ylabel('Loss (log)')
plt.title('Matched MLP training — total and component losses')
plt.legend(loc='upper right', frameon=False)
plt.grid(alpha=0.25)
plt.tight_layout()
plt.show()
"""),
    md("## 7. Evaluation"),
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
print(f"Relative L² error : {rel_l2:.4e}")
print(f"Max absolute error: {max_abs:.4e}")
"""),
    md("### Truth vs prediction vs error map"),
    code("""fig, axes = plt.subplots(1, 3, figsize=(15, 4))
err = U_pred - U_true
vmax = max(abs(err).max(), 1e-9)

panels = [
    (U_true, 'Analytic truth',         'viridis', 0, 1),
    (U_pred, 'Matched MLP prediction', 'viridis', 0, 1),
    (err,    'Error (pred − truth)',   'RdBu_r',  -vmax, vmax),
]
for ax, (data, title, cmap, vmin, vmx) in zip(axes, panels):
    im = ax.contourf(T, X, data, levels=30, cmap=cmap, vmin=vmin, vmax=vmx)
    plt.colorbar(im, ax=ax)
    ax.set_xlabel('t'); ax.set_ylabel('x'); ax.set_title(title)
plt.tight_layout()
plt.show()
"""),
    md("## 8. Summary"),
    code("""print("=" * 60)
print(f"Model           : Matched MLP (sandwich · classical middle)")
print(f"Architecture    : 2 → 16 → 4 ─[Linear→Tanh→Linear, 4→4→4]─ 4 → 16 → 2")
print(f"Hidden layers   : 1 (feature map) + 1 (middle) + 1 (readout)")
print(f"Param breakdown : feature {fm}  + classical {mid}  + readout {ro}")
print(f"Total params    : {total}    (= Q_PINN total, by construction)")
print(f"Training epochs : 300 (Adam, lr=1e-2)")
print(f"Training time   : {train_time:.2f}s")
print(f"Rel L² error    : {rel_l2:.4e}")
print(f"Max abs error   : {max_abs:.4e}")
print("=" * 60)
print("Compare directly with Q_PINN.ipynb — same architecture, classical middle.")
"""),
])
save(matched, "Matched_MLP.ipynb")

print("\\nAll three notebooks generated.")
