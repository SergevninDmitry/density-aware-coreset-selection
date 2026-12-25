"""Method diagrams for the reports (no experiment data needed).

    python src/make_diagrams.py

fig1_pipeline.png   experiment pipeline and our selector (own drawing)
fig2_taxonomy.png   families of selection methods by label / training needs (own drawing)
fig3_d2.png         D² Pruning on a toy 2-D pool, computed with the paper's update rules
                    (redrawn after Maharana et al., ICLR 2024, Fig. 1)
fig4_elfs.png       ELFS pipeline and double-end pruning (redrawn after Zheng et al., ICLR 2025, Fig. 2)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

FIG_DIR = Path(__file__).resolve().parents[1] / "report" / "figures"
INK, INK2, LINE = "#191919", "#666666", "#9c9c9c"
BLUE, BLUE_BG = "#257de0", "#e3effc"
ORANGE, VIOLET = "#f47230", "#6a4ce2"
BOX_BG = "#f4f4f4"

plt.rcParams.update({"font.size": 8.5, "savefig.dpi": 200, "savefig.bbox": "tight"})


def box(ax, x, y, w, h, text, fc=BOX_BG, ec=LINE, color=INK, weight="normal", size=7.7):
    p = 0.01  # the padding is drawn outside the rectangle, so shrink it to keep the box w x h
    ax.add_patch(FancyBboxPatch((x - w / 2 + p, y - h / 2 + p), w - 2 * p, h - 2 * p,
                                boxstyle=f"round,pad={p},rounding_size=0.015",
                                fc=fc, ec=ec, lw=1))
    ax.text(x, y, text, ha="center", va="center", color=color, fontsize=size, weight=weight, linespacing=1.3)


def arrow(ax, x0, y0, x1, y1, color=INK2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=10, color=color,
                                 lw=1.1, ls=ls, shrinkA=0, shrinkB=0))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


# ---------------------------------------------------------------- Fig 1


def fig_pipeline():
    fig, ax = canvas(11.0, 4.4)
    # top row: experiment pipeline
    y, h = 0.80, 0.17
    steps = [
        (0.07, 0.12, "Unlabelled pool\nCIFAR-10 train\n50,000 images"),
        (0.215, 0.13, "Frozen encoder\nDINOv2 ViT-S/14\n(CLIP B/32: RQ3)"),
        (0.37, 0.13, "Features\nL2-norm → PCA-50\n(UMAP-10: RQ3)"),
        (0.535, 0.15, "Label-free selector\nkeeps 10 / 20 / 30%"),
        (0.70, 0.13, "Annotate subset\n(labels revealed\nonly here)"),
        (0.855, 0.14, "Train ResNet-18\nfrom scratch\n8,000 steps\n(long tail: 4,000)"),
    ]
    for i, (x, w, t) in enumerate(steps):
        sel = i == 3
        box(ax, x, y, w, h, t, fc=BLUE_BG if sel else BOX_BG, ec=BLUE if sel else LINE,
            weight="bold" if sel else "normal", size=7.4)
        if i:
            px, pw, _ = steps[i - 1]
            arrow(ax, px + pw / 2 + 0.004, y, x - w / 2 - 0.004, y)
    box(ax, 0.970, y, 0.05, 0.10, "test\nacc.", fc="white")
    arrow(ax, 0.855 + 0.07 + 0.002, y, 0.945 - 0.002, y)
    ax.text(0.535, y + h / 2 + 0.03, "Random · k-means · k-Center · D²-lite · HDBSCAN (ours)", ha="center",
            color=INK2, fontsize=7.5)
    ax.text(0.70, y - h / 2 - 0.035, "+ linear probe on frozen features (sanity check)", ha="center",
            color=INK2, fontsize=7)

    # bottom: our selector
    ax.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.52, boxstyle="round,pad=0.005,rounding_size=0.02",
                                fc="white", ec=BLUE, lw=1, ls="--"))
    arrow(ax, 0.535, y - h / 2 - 0.005, 0.535, 0.565, color=BLUE, ls="--")
    ax.text(0.04, 0.52, "Our selector: density-aware allocation with HDBSCAN", color=BLUE, weight="bold",
            fontsize=9, va="center")
    yb, hb = 0.27, 0.30
    sub = [
        (0.13, 0.17, "1  HDBSCAN on features\n\nclusters $C_1..C_m$ of\ndifferent density,\nnoise set $Z$,\n"
                     "GLOSH outlier score $o_i$"),
        (0.335, 0.17, "2  Noise share\n\n$n_Z$ = 0 (drop),\n$n \\cdot |Z|/N$ (pool share),\nor ρ·$n$ (fixed)"),
        (0.54, 0.17, "3  Allocation\n\nsplit $n - n_Z$ over clusters\n∝ $|C|$, ∝ $\\sqrt{|C|}$ (default)\n"
                     "or equal; capped by size"),
        (0.745, 0.17, "4  Inside each cluster\n\nsort by GLOSH, take a\nsystematic sample:\ncore → boundary points"),
        (0.92, 0.10, "subset\nindices\n(exactly $n$)"),
    ]
    for i, (x, w, t) in enumerate(sub):
        box(ax, x, yb, w, hb if i < 4 else 0.14, t, fc=BLUE_BG if i < 4 else "white",
            ec=BLUE if i < 4 else LINE, size=7.8)
        if i:
            px, pw, _ = sub[i - 1]
            arrow(ax, px + pw / 2 + 0.004, yb, x - w / 2 - 0.004, yb, color=BLUE)
    fig.savefig(FIG_DIR / "fig1_pipeline.png")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 2


def fig_taxonomy():
    """3 x 3 grid: training needed (columns) by labels needed (rows); position inside a cell has no meaning."""
    cols = ["no training", "scorer, warm-up or proxy model\n(no labels of the pool)", "model trained on the\nlabelled pool"]
    rows = ["no labels", "small labelled\ntarget set", "labels of the\nwhole pool"]
    heights = [2.9, 1.15, 2.05]
    cells = {  # (column, row): [(title, examples, ours)]
        (0, 0): [("Random", "uniform sampling", False),
                 ("Geometry / coverage", "k-Center, k-means, prototypicality,\nFreeSel, SemDeDup, ZCore", False),
                 ("Graph propagation", "D² Pruning, label-free form", False),
                 ("Density-aware (ours)", "HDBSCAN allocation", True)],
        (1, 0): [("Pseudo-label dynamics", "ELFS", False),
                 ("Learned quality scorers", "DEITA", False),
                 ("Cluster reweighting", "Diversify and Conquer", False)],
        (1, 1): [("Gradient / influence", "LESS", False)],
        (0, 2): [("Class-wise topology", "TopoPrune", False)],
        (2, 2): [("Difficulty scores", "Forgetting, EL2N, AUM", False),
                 ("Difficulty + coverage", "CCS, D² Pruning (supervised)", False),
                 ("Class-centre distance", "Moderate coreset", False)],
    }
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    total = sum(heights)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, total)
    y0 = 0.0
    centres = []
    for j, h in enumerate(heights):
        centres.append(y0 + h / 2)
        for i in range(3):
            ax.add_patch(plt.Rectangle((i, y0), 1, h, fc="white", ec="#dddddd", lw=0.8))
            items = cells.get((i, j), [])
            for k, (title, ex, ours) in enumerate(items):
                bh = 0.60
                gap = (h - bh * len(items)) / (len(items) + 1)
                yc = y0 + h - gap * (k + 1) - bh * (k + 0.5)
                ax.add_patch(FancyBboxPatch((i + 0.06, yc - bh / 2 + 0.02), 0.88, bh - 0.04,
                                            boxstyle="round,pad=0,rounding_size=0.04",
                                            fc=BLUE_BG if ours else BOX_BG, ec=BLUE if ours else LINE, lw=1))
                two = "\n" in ex
                ax.text(i + 0.5, yc + (0.17 if two else 0.12), title, ha="center", va="center", fontsize=8.2,
                        weight="bold", color=BLUE if ours else INK)
                ax.text(i + 0.5, yc - (0.09 if two else 0.12), ex, ha="center", va="center", fontsize=6.8, color=INK2,
                        linespacing=1.1)
        y0 += h
    ax.set_xticks([0.5, 1.5, 2.5], cols, color=INK2)
    ax.set_yticks(centres, rows, color=INK2)
    ax.set_xlabel("Training needed before selection  →  higher selection cost", color=INK)
    ax.set_ylabel("Labels needed for selection  →", color=INK)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_taxonomy.png")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 3


def fig_d2(k: int = 6, n_sel: int = 12, gamma_f: float = 1.0, gamma_r: float = 1.0, seed: int = 3):
    rng = np.random.default_rng(seed)
    pts = np.vstack([rng.normal([0, 0], 0.35, (70, 2)), rng.normal([2.2, 0.6], 0.6, (35, 2)),
                     rng.normal([1.0, 2.0], 0.2, (15, 2)), rng.uniform([-1, -1.2], [3.5, 3.0], (10, 2))])
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    np.fill_diagonal(d, np.inf)
    nbr = np.argsort(d, axis=1)[:, :k]
    dn = np.take_along_axis(d, nbr, 1) / np.median(np.take_along_axis(d, nbr, 1))

    x0 = np.ones(len(pts))  # label-free: uniform initial scores
    e_f = np.exp(-gamma_f * dn ** 2)
    x1 = x0 + (e_f * x0[nbr]).sum(1)  # forward message passing
    x = x1.copy()
    sel = []
    for _ in range(n_sel):  # selection with reverse message passing
        i = int(np.argmax(x))
        sel.append(i)
        x[i] = -np.inf
        x[nbr[i]] -= np.exp(-gamma_r * dn[i] ** 2) * x1[i]

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.1))
    titles = ["(a) kNN graph, uniform initial scores", "(b) after forward message passing",
              f"(c) greedy selection with reverse passing ({n_sel} picks)"]
    for ax, t in zip(axes, titles):
        for i in range(len(pts)):
            for j in nbr[i]:
                ax.plot(*pts[[i, j]].T, color="#dddddd", lw=0.5, zorder=1)
        ax.set_title(t, fontsize=8.5, loc="left", color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#dddddd")
    axes[0].scatter(*pts.T, s=18, c=BLUE, edgecolor="white", lw=0.5, zorder=2)
    sc = axes[1].scatter(*pts.T, s=18, c=x1, cmap="Blues", vmin=x1.min() - 1, edgecolor=INK2, lw=0.3, zorder=2)
    cb = fig.colorbar(sc, ax=axes[1], fraction=0.04, pad=0.02)
    cb.set_label("score = 1 + Σ kernel weights\n(a kernel density estimate)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    axes[2].scatter(*pts.T, s=12, c="#cccccc", zorder=2)
    axes[2].scatter(*pts[sel].T, s=46, c=ORANGE, edgecolor="white", lw=0.8, zorder=3)
    for r, i in enumerate(sel[:5]):
        axes[2].annotate(str(r + 1), pts[i], xytext=(4, 3), textcoords="offset points", fontsize=7, color=INK)
    n_sparse = int(sum(70 <= i < 105 for i in sel))  # points 70..104 form the wide, sparse cluster
    axes[2].text(0.02, 0.02, f"picks from the wide, sparse cluster (right): {n_sparse} of {n_sel}",
                 transform=axes[2].transAxes, fontsize=7, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_d2.png")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 4


def fig_elfs():
    fig = plt.figure(figsize=(9.2, 3.3))
    ax = fig.add_axes([0, 0, 0.68, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.02, 0.95, "① Label-free training-dynamics scores", color=INK, weight="bold", fontsize=9)
    ax.text(0.02, 0.40, "② Selection with inaccurate scores", color=INK, weight="bold", fontsize=9)
    row1 = [(0.10, "Unlabelled\npool"), (0.27, "Encoder\n(SwAV / DINO)\n+ 50-NN"),
            (0.46, "Deep clustering\nTEMI, 50 heads,\n200 epochs"), (0.66, "Pseudo-labels\n(C classes\nassumed known)"),
            (0.87, "Train proxy\nResNet on\npseudo-labels")]
    for i, (x, t) in enumerate(row1):
        box(ax, x, 0.72, 0.16, 0.26, t, fc=BOX_BG if i not in (2, 4) else "#fdeee6",
            ec=LINE if i not in (2, 4) else ORANGE)
        if i:
            arrow(ax, row1[i - 1][0] + 0.084, 0.72, x - 0.084, 0.72)
    row2 = [(0.87, "AUM per\nsample"), (0.66, "β search on a\n90/10 pseudo-\nlabel split"),
            (0.46, "Double-end\npruning"), (0.27, "Unlabelled\ncoreset"), (0.10, "Annotate,\ntrain final\nmodel")]
    for i, (x, t) in enumerate(row2):
        box(ax, x, 0.20, 0.16, 0.26, t, fc=BOX_BG if i != 1 else "#fdeee6", ec=LINE if i != 1 else ORANGE)
        if i:
            arrow(ax, row2[i - 1][0] - 0.084, 0.20, x + 0.084, 0.20)
    arrow(ax, 0.87, 0.585, 0.87, 0.335)
    ax.text(0.02, 0.01, "orange: steps that train a model (the main cost of ELFS)", color=INK2, fontsize=7)

    # schematic of double-end pruning
    hx = fig.add_axes([0.73, 0.2, 0.25, 0.62])
    s = np.linspace(0, 1, 200)
    dens = np.exp(-((s - 0.72) / 0.16) ** 2) + 0.35 * np.exp(-((s - 0.25) / 0.12) ** 2)
    lo, hi = 0.18, 0.62  # schematic cut points
    hx.fill_between(s, dens, color="#dddddd", lw=0)
    keep = (s >= lo) & (s <= hi)
    hx.fill_between(s[keep], dens[keep], color=BLUE, alpha=0.8, lw=0)
    hx.axvline(lo, color=INK2, lw=0.8, ls="--")
    hx.axvline(hi, color=INK2, lw=0.8, ls="--")
    hx.text(lo / 2 - 0.03, 1.06, "β hardest\npruned", ha="center", fontsize=6.8, color=INK2)
    hx.text((hi + 1) / 2, 1.06, "easiest pruned\nuntil budget met", ha="center", fontsize=6.8, color=INK2)
    hx.text(lo + 0.08, 0.10, "kept", ha="center", color="white", fontsize=7.5, weight="bold")
    hx.set_xlim(0, 1)
    hx.set_ylim(0, 1.3)
    hx.set_yticks([])
    hx.set_xticks([0, 1], ["hard\n(low AUM)", "easy\n(high AUM)"], fontsize=7)
    hx.set_title("Double-end pruning (schematic)", fontsize=8.5, color=INK, loc="left")
    for sp in ("top", "right", "left"):
        hx.spines[sp].set_visible(False)
    fig.savefig(FIG_DIR / "fig4_elfs.png")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_pipeline()
    fig_taxonomy()
    fig_d2()
    fig_elfs()
    print(sorted(p.name for p in FIG_DIR.glob("fig[1-4]_*.png")))


if __name__ == "__main__":
    main()
