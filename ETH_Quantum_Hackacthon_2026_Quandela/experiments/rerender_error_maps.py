"""
Re-render the four model error-map PNGs with a SHARED symmetric vmax
across all models, so visual comparison matches the rel-L² ranking.

Reads existing per-seed prediction CSVs from ../results/, recomputes mean
predictions, and writes ../artifacts/<model>_err.png in place.

No training is performed — pure re-rendering.
"""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ARTIFACTS = ROOT / "artifacts"

# Photo Fridge palette + diverging colormap
YELLOW = "#FFCD00"; YELLOW_DEEP = "#E6B800"; INK = "#0B0B0E"
WHITE = "#FFFFFF"; GREY1 = "#6E6E76"; GREY3 = "#ECECEE"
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
    "xtick.color": GREY1, "ytick.color": GREY1,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.grid": False,
    "savefig.facecolor": WHITE, "savefig.dpi": 130,
})

ALPHA = 0.1
NX, NT = 60, 60


def analytic_grid():
    x = np.linspace(0.0, 1.0, NX).reshape(-1, 1)
    t = np.linspace(0.0, 1.0, NT).reshape(-1, 1)
    X, T = np.meshgrid(x.squeeze(), t.squeeze(), indexing="ij")
    u = np.exp(-ALPHA * math.pi**2 * T) * np.sin(math.pi * X)
    return X, T, u


def find_csvs(slug: str) -> list[Path]:
    """Pick the highest-epoch CSVs for this slug, all seeds."""
    candidates = sorted(RESULTS.glob(f"pred_{slug}_seed*_e*_grid{NX}x{NT}.csv"))
    if not candidates:
        return []
    # group by epoch and pick the highest
    by_epoch: dict[int, list[Path]] = {}
    for p in candidates:
        # filename: pred_<slug>_seed<NN>_e<E>_grid<NX>x<NT>.csv
        e_part = p.stem.split("_e")[1].split("_")[0]
        ep = int(e_part)
        by_epoch.setdefault(ep, []).append(p)
    best_epoch = max(by_epoch)
    return sorted(by_epoch[best_epoch])


def load_mean_pred(slug: str) -> np.ndarray | None:
    paths = find_csvs(slug)
    if not paths:
        return None
    grids = []
    for p in paths:
        u = np.genfromtxt(p, delimiter=",", skip_header=1, usecols=2)
        grids.append(u.reshape(NX, NT))
    return np.mean(np.stack(grids), axis=0)


def render(slug: str, name: str, X, T, err, vmax: float, out: Path):
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    im = ax.contourf(T, X, err, levels=30, cmap=pf_div, vmin=-vmax, vmax=vmax)
    ax.set_xlabel("t"); ax.set_ylabel("x")
    ax.set_title(f"{name} — error (mean − truth)", color=INK, pad=10)
    for sp in ax.spines.values():
        sp.set_color(GREY3)
    ax.tick_params(colors=GREY1)
    cbar = plt.colorbar(im, ax=ax)
    cbar.outline.set_edgecolor(GREY3)
    cbar.ax.tick_params(colors=GREY1)
    plt.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main():
    data = json.load(open(ARTIFACTS / "results.json"))
    items = list(data.values()) if isinstance(data, dict) else data

    X, T, u_true = analytic_grid()

    errs: dict[str, np.ndarray] = {}
    names: dict[str, str] = {}
    for m in items:
        slug = m["id"]
        names[slug] = m["name"]
        u_mean = load_mean_pred(slug)
        if u_mean is None:
            print(f"  {slug:14s} skipped — no CSVs found")
            continue
        errs[slug] = u_mean - u_true
        print(f"  {slug:14s} | seeds loaded: {len(find_csvs(slug)):>2} | "
              f"|err| max = {np.abs(errs[slug]).max():.4e}")

    if not errs:
        print("nothing to render")
        return

    global_vmax = max(np.abs(e).max() for e in errs.values())
    print(f"\nshared symmetric vmax = ±{global_vmax:.4e}\n")

    for slug, err in errs.items():
        out = ARTIFACTS / f"{slug}_err.png"
        render(slug, names[slug], X, T, err, global_vmax, out)
        print(f"  wrote {out.name}")


if __name__ == "__main__":
    main()
