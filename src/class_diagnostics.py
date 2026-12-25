"""Where do the classes end up in the HDBSCAN clusterings? (CPU, no training)

Tests two explanations given in the experiment report (labels used for analysis only):
  * CIFAR-10-LT: rare classes that get no cluster of their own are lost (Section 6.4);
  * CIFAR-10: the classes that receive extra budget are those with more noise points (Section 6.1).

    python src/class_diagnostics.py --pool full     # about a minute (HDBSCAN on 50,000 points)
    python src/class_diagnostics.py --pool lt       # a few seconds; independent, can run in parallel

Writes results/tables/classes_<pool>.md.
"""
from __future__ import annotations

import argparse

import numpy as np

from common import RESULTS_DIR
from data import long_tail_indices
from features import l2_normalize, load_embeddings, load_labels, reduce, reduce_subset
from selection import nearest_labelled, run_hdbscan, trim_outliers

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def analyse(title: str, X: np.ndarray, y: np.ndarray, emb: np.ndarray, min_cluster_size: int) -> list[str]:
    labels, outlier, _, _ = run_hdbscan(X, {}, min_cluster_size, None, "eom")
    joined = nearest_labelled(X, labels)
    kept = trim_outliers(outlier, 0.1)
    ids = np.unique(labels[labels >= 0])
    counts = {c: np.bincount(y[labels == c], minlength=10) for c in ids}
    majority = {c: int(v.argmax()) for c, v in counts.items()}
    centroids = l2_normalize(np.stack([emb[y == c].mean(0) for c in range(10)]))
    sim = centroids @ centroids.T
    np.fill_diagonal(sim, -1)

    lines = [f"### {title} (min_cluster_size = {min_cluster_size})", "",
             f"{len(ids)} clusters, {(labels < 0).mean():.1%} noise", "",
             "| Cluster | Size | Majority class | Purity | Composition (classes with at least 3%) |", "|---|---|---|---|---|"]
    for c in ids:
        v = counts[c]
        comp = ", ".join(f"{CLASSES[k]} {v[k]}" for k in np.argsort(-v) if v[k] >= 0.03 * v.sum())
        lines.append(f"| {c} | {v.sum()} | {CLASSES[majority[c]]} | {v.max() / v.sum():.3f} | {comp} |")
    lines += ["", "| Class | Images | Noise | In a cluster where it is the majority | After v2 joining: same | "
              "Most common cluster after joining (majority class) | Removed by the 10% trim | Nearest class centroid (cosine) |",
              "|---|---|---|---|---|---|---|---|"]
    for k in range(10):
        m = y == k
        own = [c for c in ids if majority[c] == k]
        vals, n = np.unique(joined[m], return_counts=True)
        top = vals[n.argmax()]
        lines.append(f"| {CLASSES[k]} | {m.sum()} | {(labels[m] < 0).mean():.1%} | {np.isin(labels[m], own).mean():.1%} | "
                     f"{np.isin(joined[m], own).mean():.1%} | {top} ({CLASSES[majority[top]]}), {n.max() / m.sum():.1%} | "
                     f"{(~kept[m]).mean():.1%} | {CLASSES[int(sim[k].argmax())]} ({sim[k].max():.2f}) |")
    return lines + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=["full", "lt"], required=True)
    pool_name = ap.parse_args().pool
    y, emb = load_labels("cifar10", "train"), load_embeddings("cifar10", "dinov2_s", "train")
    if pool_name == "full":
        X, _ = reduce("cifar10", "dinov2_s", "pca", 50)
        out = analyse("CIFAR-10", X, y, emb, 50)
    else:
        pool = long_tail_indices(y, 10, 100.0, 0)
        X, _ = reduce_subset("cifar10", "dinov2_s", pool, "pca", 50)
        out = analyse("CIFAR-10-LT", X, y[pool], emb[pool], 15)
    (RESULTS_DIR / "tables" / f"classes_{pool_name}.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
