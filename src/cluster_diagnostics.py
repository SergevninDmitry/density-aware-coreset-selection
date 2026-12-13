"""Diagnostics of the clusterings used for selection (CPU only, no training).

For each (embedding, reduction, clustering) setting: number of clusters, noise
fraction, cluster-size spread, agreement with the true classes (ARI / NMI on
the clustered points; analysis only, selection never sees labels) and time.

    python src/cluster_diagnostics.py                       # default grid
    python src/cluster_diagnostics.py --embeddings dinov2_s clip_b32 --reductions pca50 umap10

Writes results/cluster_diagnostics.csv (one row per setting, appended).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from common import RESULTS_DIR, Timer
from features import load_labels, reduce
from selection import _kmeans, run_hdbscan

HDBSCAN_GRID = [  # (min_cluster_size, cluster_selection_method)
    (25, "eom"), (50, "eom"), (100, "eom"), (200, "eom"),
    (50, "leaf"), (100, "leaf"),
]


def describe(labels: np.ndarray, y: np.ndarray) -> dict:
    clustered = labels >= 0
    sizes = np.bincount(labels[clustered]) if clustered.any() else np.array([0])
    sizes = sizes[sizes > 0]
    return {
        "n_clusters": int(len(sizes)),
        "noise_frac": round(float(1 - clustered.mean()), 4),
        "size_min": int(sizes.min()),
        "size_median": int(np.median(sizes)),
        "size_max": int(sizes.max()),
        "ari_clustered": round(adjusted_rand_score(y[clustered], labels[clustered]), 4),
        "nmi_clustered": round(normalized_mutual_info_score(y[clustered], labels[clustered]), 4),
        # purity of each cluster w.r.t. true classes, weighted by size
        "purity": round(float(sum(np.bincount(y[labels == c]).max() for c in np.unique(labels[clustered]))
                              / max(clustered.sum(), 1)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--embeddings", nargs="+", default=["dinov2_s"])
    ap.add_argument("--reductions", nargs="+", default=["pca50", "umap10"])
    ap.add_argument("--kmeans", nargs="+", type=int, default=[10, 100])
    args = ap.parse_args()

    y = load_labels(args.dataset, "train")
    out = RESULTS_DIR / "cluster_diagnostics.csv"
    for emb in args.embeddings:
        for red in args.reductions:
            method, dim = red.rstrip("0123456789"), int(red[len(red.rstrip("0123456789")):])
            X, reduce_s = reduce(args.dataset, emb, method, dim)
            cache: dict = {}
            rows = []
            for k in args.kmeans:
                labels, _, sec = _kmeans(X, k, 0, cache)
                rows.append({"clustering": f"kmeans k={k}", "seconds": round(sec, 2), **describe(labels, y)})
            for mcs, csm in HDBSCAN_GRID:
                with Timer() as t:
                    labels, outlier, _, backend = run_hdbscan(X, cache, mcs, None, csm)
                rows.append({"clustering": f"hdbscan mcs={mcs} {csm}", "seconds": round(t.seconds, 2),
                             "backend": backend, **describe(labels, y)})
            df = pd.DataFrame(rows)
            df.insert(0, "reduction", red)
            df.insert(0, "embedding", emb)
            df.insert(2, "reduce_seconds", round(reduce_s, 2))
            df.to_csv(out, mode="a", header=not out.exists(), index=False)
            with pd.option_context("display.width", 200):
                print(df.to_string(index=False), flush=True)
    print(json.dumps({"written": str(out)}))


if __name__ == "__main__":
    main()
