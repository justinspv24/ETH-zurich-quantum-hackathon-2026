"""
Re-render dashboard artifacts at TWO checkpoints (500 and 5000 epochs) from the
per-seed prediction CSVs that run_all_six.py wrote to results/.

Adds these to artifacts/:
    <slug>_pred_e500.png   <slug>_err_e500.png
    <slug>_pred_e5000.png  <slug>_err_e5000.png

Adds these nested fields to each model in artifacts/results.json + results.js:
    m.e500  = {rel_l2, max_abs, artifacts: {pred, err}, epoch: 500}
    m.e5000 = {rel_l2, max_abs, artifacts: {pred, err}, epoch: 5000}

Top-level fields keep the e5000 numbers so the dashboard's existing renderers
default to the final-checkpoint view; the new toggle reads from m.e500 when
flipped to "500".
"""
from __future__ import annotations
import csv, json, math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

GRID_NX = GRID_NT = 60
ALPHA = 0.1
N_SEEDS = 3
PHASES = [500, 5000]

ROOT      = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
RESULTS   = ROOT / "results"

# Photo Fridge violet theme (matches run_all_six.py)
VIOLET, VIOLET_DEEP = "#5648ED", "#3A2DC7"
INK, GREY1, GREY3, WHITE = "#0B0B0E", "#6E6E76", "#ECECEE", "#FFFFFF"
pf_seq = LinearSegmentedColormap.from_list("pf_seq", [WHITE, "#E8E5FA", VIOLET, VIOLET_DEEP, "#211774", INK])
pf_div = LinearSegmentedColormap.from_list("pf_div", [INK, "#3A3A3F", "#9C9CA3", WHITE, VIOLET, VIOLET_DEEP])
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Inter", "DejaVu Sans"],
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlecolor": INK,
    "axes.labelsize": 10, "axes.labelcolor": GREY1,
    "axes.edgecolor": GREY3, "axes.linewidth": 0.8,
    "xtick.color": GREY1, "ytick.color": GREY1,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "savefig.facecolor": WHITE, "savefig.dpi": 130,
})


def exact_u_grid(nx=GRID_NX, nt=GRID_NT):
    x = np.linspace(0, 1, nx)
    t = np.linspace(0, 1, nt)
    X, T = np.meshgrid(x, t, indexing="ij")
    return X, T, np.exp(-ALPHA * math.pi**2 * T) * np.sin(math.pi * X)


def load_csv_pred(path):
    with open(path) as f:
        r = csv.reader(f)
        next(r)  # skip header
        return np.array([float(row[2]) for row in r]).reshape(GRID_NX, GRID_NT)


def _polish(ax):
    for sp in ax.spines.values(): sp.set_color(GREY3)
    ax.tick_params(colors=GREY1)


def save_pred_png(path, name, X, T, u_mean, epoch):
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    im = ax.contourf(T, X, u_mean, levels=30, cmap=pf_seq, vmin=0, vmax=1)
    ax.set_xlabel("t"); ax.set_ylabel("x")
    ax.set_title(f"{name} — mean prediction (n={N_SEEDS}, {epoch} epochs)", color=INK, pad=10)
    _polish(ax)
    cbar = plt.colorbar(im, ax=ax); cbar.outline.set_edgecolor(GREY3); cbar.ax.tick_params(colors=GREY1)
    plt.tight_layout()
    fig.savefig(path); plt.close(fig)


def save_err_png(path, name, X, T, u_mean, u_true, epoch):
    err = u_mean - u_true
    vmax = max(np.abs(err).max(), 1e-9)
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    im = ax.contourf(T, X, err, levels=30, cmap=pf_div, vmin=-vmax, vmax=vmax)
    ax.set_xlabel("t"); ax.set_ylabel("x")
    ax.set_title(f"{name} — error (mean − truth, {epoch} epochs)", color=INK, pad=10)
    _polish(ax)
    cbar = plt.colorbar(im, ax=ax); cbar.outline.set_edgecolor(GREY3); cbar.ax.tick_params(colors=GREY1)
    plt.tight_layout()
    fig.savefig(path); plt.close(fig)


def main():
    X, T, u_true = exact_u_grid()

    with open(ARTIFACTS / "results.json") as f:
        results = json.load(f)

    for slug, m in results.items():
        for epoch in PHASES:
            preds, rel_l2_seeds, max_abs_seeds = [], [], []
            for seed in range(N_SEEDS):
                csv_path = RESULTS / f"pred_{slug}_seed{seed:02d}_e{epoch:04d}_grid{GRID_NX}x{GRID_NT}.csv"
                if not csv_path.exists():
                    print(f"  missing {csv_path.name}, skipping")
                    continue
                u_pred = load_csv_pred(csv_path)
                preds.append(u_pred)
                rel_l2_seeds.append(float(np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true)))
                max_abs_seeds.append(float(np.abs(u_pred - u_true).max()))

            if not preds:
                continue

            u_mean = np.mean(preds, axis=0)

            pred_path = ARTIFACTS / f"{slug}_pred_e{epoch}.png"
            err_path  = ARTIFACTS / f"{slug}_err_e{epoch}.png"
            save_pred_png(pred_path, m["name"], X, T, u_mean, epoch)
            save_err_png (err_path,  m["name"], X, T, u_mean, u_true, epoch)

            rl2_arr = np.array(rel_l2_seeds)
            ma_arr  = np.array(max_abs_seeds)

            m[f"e{epoch}"] = {
                "epoch": epoch,
                "rel_l2":    {"mean": float(rl2_arr.mean()),
                                "std":  float(rl2_arr.std(ddof=1)) if len(rl2_arr) > 1 else 0.0,
                                "n_seeds": len(rl2_arr)},
                "max_abs":   {"mean": float(ma_arr.mean()),
                                "std":  float(ma_arr.std(ddof=1)) if len(ma_arr) > 1 else 0.0,
                                "n_seeds": len(ma_arr)},
                "artifacts": {"pred": f"artifacts/{slug}_pred_e{epoch}.png",
                                "err":  f"artifacts/{slug}_err_e{epoch}.png"},
            }

        # Top-level artifacts default to the e5000 view (so the existing dashboard
        # default reads the final-checkpoint snapshot).
        if "e5000" in m:
            m["artifacts"] = dict(m["e5000"]["artifacts"])

    with open(ARTIFACTS / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(ARTIFACTS / "results.js", "w") as f:
        f.write("// Auto-generated — run_all_six.py + rerender_phases.py\n")
        f.write(f"window.RESULTS = {json.dumps(list(results.values()), indent=2)};\n")

    print(f"\n{'slug':<18s} {'name':<14s} {'rel L² @500':>14s} {'rel L² @5000':>14s}")
    print("-" * 64)
    for slug, m in results.items():
        e500  = m.get("e500",  {}).get("rel_l2", {}).get("mean")
        e5000 = m.get("e5000", {}).get("rel_l2", {}).get("mean")
        e500_s  = f"{e500:>14.3e}"  if e500  is not None else f"{'—':>14s}"
        e5000_s = f"{e5000:>14.3e}" if e5000 is not None else f"{'—':>14s}"
        print(f"{slug:<18s} {m['name']:<14s} {e500_s} {e5000_s}")


if __name__ == "__main__":
    main()
