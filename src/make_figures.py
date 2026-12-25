"""Figures and tables for the reports, from the run logs in results/.

    python src/make_figures.py            # everything that has data
    python src/make_figures.py --main main --ablation ablation

Writes PNG figures to report/figures/ and Markdown tables to results/tables/.
Works on partial grids: methods / budgets without runs are skipped, and the
number of seeds behind every mean is printed in the tables.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import RESULTS_DIR, ROOT, read_jsonl  # noqa: E402

FIG_DIR = ROOT / "report" / "figures"
TAB_DIR = RESULTS_DIR / "tables"

# Categorical slots (validated reference palette, light mode), fixed per method.
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
METHODS = {  # name in configs -> (label, colour, marker)
    "random": ("Random", "#666666", "o"),
    "kmeans100": ("k-means (k=100)", "#f47230", "s"),
    "kcenter": ("k-Center greedy", "#00b894", "^"),
    "d2lite": ("D²-lite", "#6a4ce2", "D"),
    "hdbscan_sqrt_strat": ("HDBSCAN (ours)", "#257de0", "o"),
}
ABLATION_GROUPS = [  # (factor, [(method name, label)])
    ("Allocation across clusters", [("hdb_prop", "proportional"), ("hdb_sqrt", "√size (default)"),
                                    ("hdb_equal", "equal")]),
    ("Sampling inside a cluster", [("hdb_sqrt_random", "random"), ("hdb_sqrt", "stratified by GLOSH (default)"),
                                   ("hdb_sqrt_core", "core only (lowest GLOSH)")]),
    ("Share of noise points", [("hdb_noise_drop", "0 (drop noise)"), ("hdb_noise_05", "5%"),
                               ("hdb_noise_20", "20%"), ("hdb_sqrt", "pool share (default)")]),
    ("min_cluster_size", [("hdb_mcs25", "25"), ("hdb_sqrt", "50 (default)"), ("hdb_mcs100", "100"),
                          ("hdb_mcs200", "200")]),
    ("Cluster selection", [("hdb_sqrt", "eom (default)"), ("hdb_leaf", "leaf")]),
]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})


def load_runs(name: str) -> pd.DataFrame:
    rows = []
    for f in sorted((RESULTS_DIR / name).glob("runs_shard*.jsonl")):
        rows += read_jsonl(f)
    return pd.DataFrame(rows)


def pm(mean, std, n) -> str:
    if n <= 1 or pd.isna(std):
        return f"{mean:.2f}"
    return f"{mean:.2f} ± {std:.2f}"


def agg(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return (df.groupby(keys).agg(acc=("test_acc", "mean"), std=("test_acc", "std"), n=("seed", "nunique"),
                                 worst=("worst_class_acc", "mean"), entropy=("class_entropy", "mean"),
                                 min_cls=("min_class_count", "mean"), coverage=("coverage_mean", "mean"))
            .reset_index())


def paired_gap(df: pd.DataFrame, ref: str = "random") -> pd.DataFrame:
    """Accuracy minus the reference method at the same budget and seed (paired), mean ± std."""
    base = df[df.method == ref].set_index(["budget", "seed"])["test_acc"]
    out = df[df.method != ref].copy()
    out["gap"] = out.apply(lambda r: r.test_acc - base.get((r.budget, r.seed), np.nan), axis=1)
    out = out.dropna(subset=["gap"])
    return out.groupby(["method", "budget"]).agg(gap=("gap", "mean"), gap_std=("gap", "std"),
                                                 n=("seed", "nunique")).reset_index()


# ---------------------------------------------------------------- main grid


def main_tables(df: pd.DataFrame) -> None:
    lines = []
    for trainer, title in [("resnet", "ResNet-18 from scratch"), ("linear_probe", "Linear probe on DINOv2 features")]:
        a = agg(df[df.trainer == trainer], ["method", "budget"])
        if a.empty:
            continue
        full = a[a.method == "full"]
        budgets = sorted(b for b in a.budget.unique() if b < 1)
        lines += [f"### Test accuracy (%), {title}", ""]
        if not full.empty:
            r = full.iloc[0]
            lines += [f"Full data (100%): {pm(r.acc, r['std'], r.n)} (n = {r.n} seeds)", ""]
        lines += ["| Method | " + " | ".join(f"{b:.0%}" for b in budgets) + " |",
                  "|---|" + "---|" * len(budgets)]
        for m in METHODS:
            cells = []
            for b in budgets:
                r = a[(a.method == m) & (a.budget == b)]
                cells.append("–" if r.empty else f"{pm(r.acc.iloc[0], r['std'].iloc[0], r.n.iloc[0])} (n={r.n.iloc[0]})")
            if any(c != "–" for c in cells):
                lines.append(f"| {METHODS[m][0]} | " + " | ".join(cells) + " |")
        lines.append("")

    a = agg(df[df.trainer == "resnet"], ["method", "budget"])
    lines += ["### Subset diagnostics (ResNet runs; labels used for analysis only)", "",
              "| Method | Budget | Worst-class acc. | Class entropy | Smallest class | Coverage (mean NN dist.) |",
              "|---|---|---|---|---|---|"]
    for m in METHODS:
        for _, r in a[a.method == m].sort_values("budget").iterrows():
            lines.append(f"| {METHODS[m][0]} | {r.budget:.0%} | {r.worst:.1f} | {r.entropy:.3f} | "
                         f"{r.min_cls:.0f} | {r.coverage:.3f} |")
    (TAB_DIR / "main.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cost_table(df: pd.DataFrame) -> pd.DataFrame:
    """Selection cost per method and budget.

    `select_seconds` of the first call includes fitting (k-means / HDBSCAN / kNN graph),
    later calls reuse the cached fit; so cold = fit time + fastest (warm) sampling time.
    """
    d = df[(df.trainer == "resnet") & (df.method.isin(METHODS))].copy()
    for c in ("cluster_seconds", "knn_seconds"):
        if c not in d:
            d[c] = np.nan
    g = d.groupby(["method", "budget"]).agg(
        warm=("select_seconds", "min"), fit_cluster=("cluster_seconds", "max"), fit_knn=("knn_seconds", "max"),
        train=("train_seconds", "mean"), acc=("test_acc", "mean"), n=("seed", "nunique")).reset_index()
    g["cold"] = g.warm + g.fit_cluster.fillna(0) + g.fit_knn.fillna(0)
    lines = ["### Selection cost (seconds, NVIDIA L4 + 8 vCPU; CIFAR-10, 50,000 points, PCA-50)", "",
             "| Method | Budget | Fit (clustering / kNN) | Sampling | Total selection | ResNet training | Acc. |",
             "|---|---|---|---|---|---|---|"]
    for m in METHODS:
        for _, r in g[g.method == m].sort_values("budget").iterrows():
            fit = r.fit_cluster if not pd.isna(r.fit_cluster) else 0
            fit += r.fit_knn if not pd.isna(r.fit_knn) else 0
            lines.append(f"| {METHODS[m][0]} | {r.budget:.0%} | {fit:.1f} | {r.warm:.2f} | {r.cold:.1f} | "
                         f"{r.train:.0f} | {r.acc:.2f} |")
    (TAB_DIR / "cost.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return g


def fig_acc_vs_budget(df: pd.DataFrame) -> None:
    d = df[df.trainer == "resnet"]
    a = agg(d, ["method", "budget"])
    gaps = paired_gap(d[d.method != "full"])
    if a[a.method != "full"].empty:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.4))
    full = a[a.method == "full"]
    if not full.empty:
        ax1.axhline(full.acc.iloc[0], color=INK2, lw=1, ls="--")
        ax1.text(0.305, full.acc.iloc[0] - 0.35, f"full data {full.acc.iloc[0]:.1f}%", color=INK2,
                 ha="right", va="top", fontsize=8)
    ax2.axhline(0, color=INK2, lw=1)
    for m, (label, color, marker) in METHODS.items():
        r = a[a.method == m].sort_values("budget")
        if r.empty:
            continue
        lw = 2.4 if m.startswith("hdbscan") else 1.6
        ax1.errorbar(r.budget, r.acc, yerr=r["std"].fillna(0), color=color, marker=marker, ms=6, lw=lw,
                     capsize=2, label=label, mec="white", mew=0.8)
        g = gaps[gaps.method == m].sort_values("budget")
        if not g.empty:
            ax2.errorbar(g.budget, g.gap, yerr=g.gap_std.fillna(0), color=color, marker=marker, ms=6, lw=lw,
                         capsize=2, mec="white", mew=0.8)
    for ax in (ax1, ax2):
        ax.set_xticks([0.1, 0.2, 0.3], ["10%", "20%", "30%"])
        ax.set_xlim(0.08, 0.32)
        ax.set_xlabel("Budget (fraction of CIFAR-10 kept)")
    ax1.set_ylabel("Test accuracy (%)")
    ax1.set_title("(a) ResNet-18 trained on the subset", loc="left", fontsize=9, color=INK)
    ax2.set_ylabel("Accuracy − random, same seed (points)")
    ax2.set_title("(b) Difference from random selection", loc="left", fontsize=9, color=INK)
    ax1.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_acc_vs_budget.png")
    plt.close(fig)


def fig_cost(g: pd.DataFrame, budget: float = 0.2) -> None:
    r = g[g.budget == budget]
    if r.empty:
        return
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for _, row in r.iterrows():
        label, color, marker = METHODS[row.method]
        x = max(row.cold, 0.01)
        ax.scatter(x, row.acc, s=60, color=color, marker=marker, edgecolor="white", linewidth=0.8, zorder=3)
        ax.annotate(label, (x, row.acc), xytext=(6, 3), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("Selection time, s (log scale; fit + sampling)")
    ax.set_ylabel("ResNet-18 test accuracy (%)")
    ax.set_title(f"Accuracy vs. selection cost at {budget:.0%} budget", loc="left", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_cost.png")
    plt.close(fig)


# ---------------------------------------------------------------- ablation


def ablation(df_abl: pd.DataFrame, df_main: pd.DataFrame, budget: float = 0.2) -> None:
    d = df_abl[df_abl.trainer == "resnet"]
    a = agg(d, ["method"]).set_index("method")
    if a.empty:
        return
    lines = [f"### Ablation of the HDBSCAN method, ResNet-18 test accuracy (%) at {budget:.0%} budget", "",
             "| Factor | Variant | Accuracy | Worst class | n_clusters | Noise fraction |", "|---|---|---|---|---|---|"]
    info = d.groupby("method").agg(nc=("n_clusters", "first"), nf=("noise_frac", "first"))
    rows = []  # (y label, factor, mean, std)
    for factor, variants in ABLATION_GROUPS:
        for m, label in variants:
            if m not in a.index:
                continue
            r = a.loc[m]
            lines.append(f"| {factor} | {label} | {pm(r.acc, r['std'], r.n)} (n={int(r.n)}) | {r.worst:.1f} | "
                         f"{info.loc[m, 'nc']} | {info.loc[m, 'nf']:.3f} |")
            rows.append((label, factor, r.acc, 0 if pd.isna(r["std"]) else r["std"]))
    (TAB_DIR / "ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    refs = agg(df_main[(df_main.trainer == "resnet") & (df_main.budget == budget)], ["method"]).set_index("method")
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(rows) + 1.6))
    y, yticks, ylabels, prev = 0, [], [], None
    for label, factor, mean, std in rows:
        if factor != prev:
            y += 0.6 if prev is not None else 0
            ax.text(-0.01, y, factor, transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=8, fontweight="bold", color=INK)
            y += 1
            prev = factor
        ax.errorbar(mean, y, xerr=std, fmt="o", color="#257de0", ms=6, capsize=2, mec="white", mew=0.8)
        yticks.append(y)
        ylabels.append(label)
        y += 1
    for m, ls in [("random", ":"), ("kmeans100", "--")]:
        if m in refs.index:
            ax.axvline(refs.loc[m, "acc"], color=METHODS[m][1], ls=ls, lw=1.2,
                       label=f"{METHODS[m][0]}: {refs.loc[m, 'acc']:.2f}")
    ax.legend(loc="lower left", fontsize=7, title="main grid, same budget", title_fontsize=7)
    ax.set_yticks(yticks, ylabels)
    ax.set_ylim(y, -1.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"ResNet-18 test accuracy (%) at {budget:.0%} budget, mean ± std over seeds")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ablation.png")
    plt.close(fig)


# ---------------------------------------------------------------- improve, long tail, representation

EXTRA = {  # methods of the improve / lt grids -> (label, colour, marker)
    "kmeans100_sqrt": ("k-means, √-allocation", "#b8860b", "s"),
    "hdb_trim": ("HDBSCAN v2 (assign + trim)", "#0a4a9e", "o"),
    "km_glosh": ("k-means + GLOSH trim", "#c0392b", "s"),
}
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def style(m: str):
    return METHODS.get(m) or EXTRA[m]


def gap_table(df: pd.DataFrame, methods: list[str], title: str, note: str = "",
              trainer: str = "resnet") -> list[str]:
    """Accuracy, paired difference from random (per-seed values) and worst-class accuracy for one trainer."""
    d = df[df.trainer == trainer]
    a = agg(d, ["method", "budget"])
    budgets = sorted(b for b in a.budget.unique() if b < 1)
    base = d[d.method == "random"].set_index(["budget", "seed"])["test_acc"]
    lines = [f"### {title}", ""]
    full = a[a.method == "full"]
    if not full.empty:
        r = full.iloc[0]
        lines += [f"Full pool (100%): {pm(r.acc, r['std'], r.n)}, worst class {r.worst:.1f} (n = {int(r.n)} seeds)", ""]
    if note:
        lines += [note, ""]
    lines += ["| Method | Budget | Accuracy | − random, per seed | mean | Worst class |", "|---|---|---|---|---|---|"]
    for m in methods:
        for b in budgets:
            r = a[(a.method == m) & (a.budget == b)]
            if r.empty:
                continue
            r = r.iloc[0]
            runs = d[(d.method == m) & (d.budget == b)].sort_values("seed")
            gaps = [t - base.get((b, s), np.nan) for t, s in zip(runs.test_acc, runs.seed)]
            gtxt = "–" if m == "random" else " / ".join(f"{g:+.2f}" for g in gaps)
            gm = "–" if m == "random" else f"{np.nanmean(gaps):+.2f}"
            lines.append(f"| {style(m)[0]} | {b:.0%} | {pm(r.acc, r['std'], r.n)} | {gtxt} | {gm} | {r.worst:.1f} |")
    return lines + [""]


def improve_table(df_imp: pd.DataFrame, df_main: pd.DataFrame) -> None:
    d = pd.concat([df_main[df_main.method.isin(["random", "kmeans100", "hdbscan_sqrt_strat"])], df_imp])
    lines = gap_table(d, ["random", "kmeans100", "hdbscan_sqrt_strat", "hdb_trim", "km_glosh"],
                      "Method v2 and the k-means/GLOSH hybrid on CIFAR-10, ResNet-18 test accuracy (%)",
                      "Random, k-means and HDBSCAN v1 rows are from the main grid (same seeds, same training).")
    (TAB_DIR / "improve.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def lt_class_counts(df_lt: pd.DataFrame, name: str) -> pd.DataFrame | None:
    """Mean number of selected images per class (needs CIFAR-10 labels in data/; skipped otherwise)."""
    from common import DATA_DIR
    if not (DATA_DIR / "cifar-10-batches-py").exists() or not (RESULTS_DIR / name / "pool_indices.npy").exists():
        return None
    from data import load_arrays
    (_, y), _, _ = load_arrays("cifar10")
    yp = y[np.load(RESULTS_DIR / name / "pool_indices.npy")]
    rows = []
    for (m, b), g in df_lt[df_lt.trainer == "resnet"].groupby(["method", "budget"]):
        cs = [np.bincount(yp[np.load(RESULTS_DIR / g["name"].iloc[0] / "selections" / f"{m}_b{b}_s{s}.npy")], minlength=10)
              for s in g.seed.unique()]
        rows.append({"method": m, "budget": b, **{c: v for c, v in zip(CLASSES, np.mean(cs, 0))}})
    rows.append({"method": "pool", "budget": 1.0, **dict(zip(CLASSES, np.bincount(yp, minlength=10)))})
    return pd.DataFrame(rows)


LT_METHODS = ["random", "kmeans100", "kmeans100_sqrt", "km_glosh", "kcenter", "d2lite", "hdbscan_sqrt_strat", "hdb_trim"]
LT_FIG = ["kmeans100", "kmeans100_sqrt", "kcenter", "d2lite", "hdbscan_sqrt_strat", "hdb_trim"]


def lt_tables_and_figure(df_lt: pd.DataFrame, name: str = "lt", budget: float = 0.3) -> None:
    lines = gap_table(df_lt, LT_METHODS, "CIFAR-10-LT (imbalance 100, 12,406 images), ResNet-18 test accuracy (%) "
                      "on the balanced test set")
    lines += gap_table(df_lt, LT_METHODS, "CIFAR-10-LT, linear probe on frozen DINOv2 features, test accuracy (%)",
                       trainer="linear_probe")
    d = df_lt[df_lt.trainer == "resnet"]
    pc = (d.groupby(["method", "budget"]).per_class_acc.apply(lambda s: np.mean(np.stack(s.values), 0))
          .reset_index())
    counts = lt_class_counts(df_lt, name)
    lines += [f"### CIFAR-10-LT at {budget:.0%}: per-class test accuracy (%), mean over seeds", "",
              "| Method | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * 10]
    full = pc[pc.method == "full"]
    for m in ["full"] + LT_METHODS:
        r = pc[(pc.method == m) & (pc.budget == (1.0 if m == "full" else budget))]
        if not r.empty:
            lab = "Full pool" if m == "full" else style(m)[0]
            lines.append(f"| {lab} | " + " | ".join(f"{v:.1f}" for v in r.per_class_acc.iloc[0]) + " |")
    if counts is not None:
        lines += ["", f"### CIFAR-10-LT at {budget:.0%}: selected images per class, mean over seeds "
                  "(labels used for analysis only)", "", "| Method | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * 10]
        for m in ["pool"] + LT_METHODS:
            r = counts[(counts.method == m) & (counts.budget == (1.0 if m == "pool" else budget))]
            if not r.empty:
                lab = "Pool (all)" if m == "pool" else style(m)[0]
                lines.append(f"| {lab} | " + " | ".join(f"{r[c].iloc[0]:.0f}" for c in CLASSES) + " |")
    (TAB_DIR / "lt.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    a = agg(d, ["method", "budget"])
    gaps = paired_gap(d[d.method != "full"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.4), gridspec_kw={"width_ratios": [1, 1.25]})
    ax1.axhline(0, color=INK2, lw=1)
    for m in LT_FIG:
        label, color, marker = style(m)
        g = gaps[gaps.method == m].sort_values("budget")
        lw = 2.4 if m.startswith("hdb") else 1.6
        ax1.errorbar(g.budget, g.gap, yerr=g.gap_std.fillna(0), color=color, marker=marker, ms=6, lw=lw,
                     capsize=2, label=label, mec="white", mew=0.8)
    ax1.set_xticks([0.1, 0.2, 0.3], ["10%", "20%", "30%"])
    ax1.set_xlim(0.08, 0.32)
    ax1.set_xlabel("Budget (fraction of the long-tailed pool kept)")
    ax1.set_ylabel("Accuracy − random, same seed (points)")
    ax1.set_title("(a) Difference from random selection", loc="left", fontsize=9, color=INK)
    lo, hi = ax1.get_ylim()
    ax1.set_ylim(lo, hi + 0.32 * (hi - lo))  # room for the legend
    ax1.legend(loc="upper center", fontsize=6.3, ncol=2, columnspacing=0.9, handletextpad=0.4)

    x = np.arange(10)
    show = ["random", "hdbscan_sqrt_strat", "hdb_trim"]
    w = 0.27
    for i, m in enumerate(show):
        r = pc[(pc.method == m) & (pc.budget == budget)]
        label, color, _ = style(m)
        ax2.bar(x + (i - 1) * w, r.per_class_acc.iloc[0], width=w, color=color, label=label)
    if not full.empty:
        ax2.scatter(x, full.per_class_acc.iloc[0], marker="_", s=120, color=INK, label="full pool", zorder=3)
    pool = counts[counts.method == "pool"].iloc[0] if counts is not None else None
    short = [{"airplane": "plane", "automobile": "car"}.get(c, c) for c in CLASSES]
    ticks = [f"{s}\n{int(pool[c])}" if pool is not None else s for c, s in zip(CLASSES, short)]
    ax2.set_xticks(x, ticks, fontsize=7)
    ax2.set_ylabel("Test accuracy (%)")
    ax2.set_title(f"(b) Per-class accuracy at {budget:.0%} (class, images in pool)", loc="left", fontsize=9,
                  color=INK)
    ax2.set_ylim(0, 122)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.legend(loc="upper center", fontsize=7, ncol=4, handletextpad=0.4, columnspacing=1.0)
    ax2.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_lt.png")
    plt.close(fig)


def repr_table(df_main: pd.DataFrame, others: dict[str, str], budget: float = 0.2) -> None:
    """k-means vs HDBSCAN at one budget, for each representation (embedding + reduction)."""
    lines = [f"### Representation (RQ3): ResNet-18 test accuracy (%) at {budget:.0%} budget", "",
             "| Representation | k-means (k=100) | HDBSCAN | HDBSCAN − k-means | HDBSCAN worst class | Clusters | Noise | "
             "HDBSCAN fit (s) |", "|---|---|---|---|---|---|---|---|"]
    sets = [("DINOv2 + PCA-50 (main)", df_main, "hdbscan_sqrt_strat")]
    sets += [(label, load_runs(n), "hdb_sqrt") for n, label in others.items()]
    for label, df, hm in sets:
        d = df[(df.trainer == "resnet") & (df.budget == budget)] if not df.empty else df
        if d.empty:
            continue
        a = agg(d, ["method"]).set_index("method")
        if "kmeans100" not in a.index or hm not in a.index:
            continue
        k, h = a.loc["kmeans100"], a.loc[hm]
        hd = d[d.method == hm]
        nc = hd.n_clusters.iloc[0] if "n_clusters" in hd else np.nan
        nf = hd.noise_frac.iloc[0] if "noise_frac" in hd else np.nan
        fit = hd.cluster_seconds.max() if "cluster_seconds" in hd else np.nan
        lines.append(f"| {label} | {pm(k.acc, k['std'], k.n)} | {pm(h.acc, h['std'], h.n)} | {h.acc - k.acc:+.2f} | "
                     f"{h.worst:.1f} | {nc:.0f} | {nf:.1%} | {fit:.0f} |")
    (TAB_DIR / "repr.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cluster_table() -> None:
    f = RESULTS_DIR / "cluster_diagnostics.csv"
    if not f.exists():
        return
    d = pd.read_csv(f).drop_duplicates(subset=["embedding", "reduction", "clustering"], keep="last")
    lines = ["### Clusterings of the CIFAR-10 training pool (ARI/NMI/purity on clustered points; analysis only)", "",
             "| Embedding | Reduction | Clustering | Clusters | Noise | Size min / median / max | ARI | NMI | Purity | Time (s) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in d.iterrows():
        lines.append(f"| {r.embedding} | {r.reduction} | {r.clustering} | {r.n_clusters} | {r.noise_frac:.1%} | "
                     f"{r.size_min} / {r.size_median} / {r.size_max} | {r.ari_clustered:.3f} | "
                     f"{r.nmi_clustered:.3f} | {r.purity:.3f} | {r.seconds:.1f} |")
    (TAB_DIR / "clusters.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="main")
    ap.add_argument("--ablation", default="ablation")
    ap.add_argument("--improve", default="improve")
    ap.add_argument("--lt", default="lt")
    args = ap.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    df_main = load_runs(args.main)
    if not df_main.empty:
        main_tables(df_main)
        fig_acc_vs_budget(df_main)
        fig_cost(cost_table(df_main))
    df_abl = load_runs(args.ablation)
    if not df_abl.empty:
        ablation(df_abl, df_main)
    df_imp = load_runs(args.improve)
    if not df_imp.empty and not df_main.empty:
        improve_table(df_imp, df_main)
    df_lt = pd.concat([load_runs(args.lt), load_runs(f"{args.lt}_extra")], ignore_index=True)  # same pool and seeds
    if not df_lt.empty:
        lt_tables_and_figure(df_lt, args.lt)
    if not df_main.empty:
        repr_table(df_main, {"repr_clip": "CLIP + PCA-50", "repr_umap": "DINOv2 + UMAP-10"})
    cluster_table()
    print("figures:", sorted(p.name for p in FIG_DIR.glob("*.png")))
    print("tables: ", sorted(p.name for p in TAB_DIR.glob("*.md")))


if __name__ == "__main__":
    main()
