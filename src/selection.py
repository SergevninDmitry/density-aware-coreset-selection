"""Label-free coreset selection methods.

Every selector has the signature
    fn(X, n, rng, cache, **params) -> (indices: np.ndarray[int64], info: dict)
where X is the (reduced) feature matrix of the unlabeled pool, n the number of
samples to select, rng a numpy Generator, and cache a dict owned by the caller
for reusing deterministic, expensive steps (clustering, kNN graphs) across
seeds and budgets. No selector ever sees labels.
"""
from __future__ import annotations

import time

import numpy as np
import torch

# ---------------------------------------------------------------- helpers


def allocate(sizes, weights, budget: int) -> np.ndarray:
    """Split `budget` across groups proportionally to `weights`, capped by `sizes`.

    Water-filling: leftover from capped groups is redistributed to the others.
    Groups with weight 0 get nothing.
    """
    sizes = np.asarray(sizes, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    budget = int(min(budget, sizes[w > 0].sum()))
    alloc = np.zeros_like(sizes)
    while True:
        remaining = budget - int(alloc.sum())
        open_ = (alloc < sizes) & (w > 0)
        if remaining <= 0 or not open_.any():
            return alloc
        quota = np.where(open_, w, 0.0)
        quota = quota / quota.sum() * remaining
        add = np.minimum(np.floor(quota).astype(np.int64), sizes - alloc)
        if add.sum() == 0:  # all quotas < 1: hand out single samples by largest quota
            for i in np.argsort(-quota):
                if remaining == 0:
                    break
                if open_[i]:
                    alloc[i] += 1
                    remaining -= 1
            continue
        alloc += add


def sample_within(members: np.ndarray, k: int, rng, mode: str, scores: np.ndarray | None):
    """Pick k of `members`.

    random      uniform
    stratified  systematic sampling along the members sorted by `scores`
                (covers prototypical -> boundary points evenly)
    core        the k members with the lowest scores (most prototypical)
    """
    if k <= 0:
        return members[:0]
    if k >= len(members):
        return members
    if mode == "random" or scores is None:
        return rng.choice(members, size=k, replace=False)
    order = members[np.argsort(scores[members], kind="stable")]
    if mode == "core":
        return order[:k]
    if mode == "stratified":
        step = len(order) / k
        pos = np.floor((np.arange(k) + rng.random()) * step).astype(np.int64)
        return order[np.minimum(pos, len(order) - 1)]
    raise ValueError(f"unknown within-cluster mode {mode!r}")


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def knn_graph(X: np.ndarray, k: int, chunk: int = 2048):
    """Exact kNN (Euclidean) on GPU in chunks. Returns (idx (N,k), dist (N,k))."""
    dev = _device()
    xt = torch.from_numpy(X).to(dev)
    sq = (xt * xt).sum(1)
    all_idx, all_d = [], []
    for i in range(0, len(xt), chunk):
        q = xt[i : i + chunk]
        d2 = sq[i : i + chunk, None] + sq[None, :] - 2.0 * q @ xt.T
        d2[torch.arange(len(q)), torch.arange(i, i + len(q))] = float("inf")  # drop self
        d, j = torch.topk(d2, k, dim=1, largest=False)
        all_idx.append(j.cpu())
        all_d.append(d.clamp_min(0).sqrt().cpu())
    return torch.cat(all_idx).numpy(), torch.cat(all_d).numpy()


def _kmeans(X, k, seed, cache):
    key = ("kmeans", k, seed)
    if key not in cache:
        from sklearn.cluster import KMeans

        t0 = time.perf_counter()
        km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(X)
        cache[key] = (km.labels_, km.cluster_centers_, time.perf_counter() - t0)
    return cache[key]


# ---------------------------------------------------------------- selectors


def select_full(X, n, rng, cache):
    return np.arange(len(X)), {}


def select_random(X, n, rng, cache):
    return np.sort(rng.choice(len(X), size=n, replace=False)), {}


def select_kmeans(
    X, n, rng, cache, k: int = 100, within: str = "random", kmeans_seed: int = 0, allocation: str = "prop"
):
    """Cluster-then-sample (the simple variant of Diversify & Conquer, ICML 2025).

    Budget split proportionally to cluster size by default; allocation="sqrt" uses the
    rule of our HDBSCAN method, which separates the effect of the rule from the partition.
    k-means is fitted once (fixed seed) so that seeds only change the sampling.
    """
    labels, centers, fit_s = _kmeans(X, k, kmeans_seed, cache)
    dist = np.linalg.norm(X - centers[labels], axis=1)
    groups = [np.flatnonzero(labels == c) for c in range(k)]
    sizes = np.array([len(g) for g in groups])
    alloc = allocate(sizes, {"prop": sizes, "sqrt": np.sqrt(sizes)}[allocation], n)
    idx = np.concatenate([sample_within(g, a, rng, within, dist) for g, a in zip(groups, alloc)])
    return np.sort(idx), {"n_clusters": k, "cluster_seconds": round(fit_s, 2)}


def select_kcenter(X, n, rng, cache):
    """Greedy k-Center coreset (Sener & Savarese, ICLR 2018), GPU implementation."""
    dev = _device()
    xt = torch.from_numpy(X).to(dev)
    first = int(rng.integers(len(X)))
    sel = [first]
    mind = ((xt - xt[first]) ** 2).sum(1)
    for _ in range(n - 1):
        i = int(torch.argmax(mind))
        sel.append(i)
        mind = torch.minimum(mind, ((xt - xt[i]) ** 2).sum(1))
    return np.sort(np.array(sel, dtype=np.int64)), {}


def select_d2_lite(
    X, n, rng, cache, k_nn: int = 10, gamma: float = 1.0, n_protos: int = 100, kmeans_seed: int = 0
):
    """Simplified, label-free D² Pruning (Maharana et al., ICLR 2024).

    * difficulty = distance to the nearest k-means prototype (self-supervised
      prototype metric), normalised to [0, 1];
    * forward message passing over a kNN graph:  s'_i = s_i + sum_j exp(-gamma d_ij) s_j;
    * greedy selection with reverse message passing: after picking i, every
      neighbour j of i is down-weighted by  s'_i * exp(-gamma d_ij).
    Distances are divided by their median so gamma is scale-free.
    """
    labels, centers, km_s = _kmeans(X, n_protos, kmeans_seed, cache)
    key = ("knn", k_nn)
    if key not in cache:
        t0 = time.perf_counter()
        cache[key] = (*knn_graph(X, k_nn), time.perf_counter() - t0)
    nbr, d, knn_s = cache[key]

    s = np.linalg.norm(X - centers[labels], axis=1)
    s = (s - s.min()) / (s.max() - s.min() + 1e-12)
    w = np.exp(-gamma * d / (np.median(d) + 1e-12))
    s_fwd = s + (w * s[nbr]).sum(1)

    scores = s_fwd.copy()
    sel = np.empty(n, dtype=np.int64)
    for t in range(n):
        i = int(np.argmax(scores))
        sel[t] = i
        scores[i] = -np.inf
        scores[nbr[i]] -= s_fwd[i] * w[i]
    return np.sort(sel), {"knn_seconds": round(knn_s, 2), "cluster_seconds": round(km_s, 2)}


def run_hdbscan(X, cache, min_cluster_size: int, min_samples: int | None, method: str):
    """HDBSCAN labels + GLOSH outlier scores (cached; HDBSCAN is deterministic)."""
    key = ("hdbscan", min_cluster_size, min_samples, method)
    if key in cache:
        return cache[key]
    t0 = time.perf_counter()
    try:
        import hdbscan

        cl = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            cluster_selection_method=method,
            core_dist_n_jobs=-1,
        ).fit(X)
        labels, outlier, backend = cl.labels_, np.nan_to_num(cl.outlier_scores_, nan=1.0), "hdbscan"
    except ImportError:  # sklearn has no GLOSH: use 1 - membership probability instead
        from sklearn.cluster import HDBSCAN

        cl = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            cluster_selection_method=method,
            n_jobs=-1,
        ).fit(X)
        labels, outlier, backend = cl.labels_, 1.0 - cl.probabilities_, "sklearn"
    cache[key] = (labels, outlier, time.perf_counter() - t0, backend)
    return cache[key]


def nearest_labelled(X: np.ndarray, labels: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Give every noise point (label < 0) the label of its nearest clustered point (GPU)."""
    out = labels.copy()
    noise, ref = np.flatnonzero(labels < 0), np.flatnonzero(labels >= 0)
    if len(noise) == 0 or len(ref) == 0:
        return out
    dev = _device()
    xr = torch.from_numpy(X[ref]).to(dev)
    for i in range(0, len(noise), chunk):
        q = torch.from_numpy(X[noise[i : i + chunk]]).to(dev)
        out[noise[i : i + chunk]] = labels[ref[torch.cdist(q, xr).argmin(1).cpu().numpy()]]
    return out


def trim_outliers(outlier: np.ndarray, trim: float) -> np.ndarray:
    """Boolean mask of points kept after removing the `trim` fraction with the highest outlier score."""
    keep = np.ones(len(outlier), dtype=bool)
    n_cut = int(round(trim * len(outlier)))
    if n_cut > 0:
        keep[np.argsort(-outlier, kind="stable")[:n_cut]] = False
    return keep


def select_hdbscan(
    X,
    n,
    rng,
    cache,
    min_cluster_size: int = 50,
    min_samples: int | None = None,
    cluster_selection_method: str = "eom",
    allocation: str = "sqrt",
    within: str = "stratified",
    noise: str | float = "prop",
    trim: float = 0.0,
):
    """Density-aware selection with HDBSCAN (our method).

    allocation  how the cluster budget is split across clusters:
                "prop" (size), "sqrt" (sqrt(size): favours small modes), "equal"
    within      sampling inside a cluster: "random", "stratified" (along GLOSH score), "core"
    noise       budget share for HDBSCAN noise points: "drop" (0), "prop"
                (their share of the pool), a float fraction of the budget, or
                "assign": every noise point joins the cluster of its nearest clustered point
    trim        fraction of the pool with the highest GLOSH score removed before
                selection (density analogue of hard-example pruning; v2 of the method)
    If the clustered points cannot absorb the budget, the remainder is filled
    from the unselected points in order of increasing outlier score.
    """
    labels, outlier, fit_s, backend = run_hdbscan(
        X, cache, min_cluster_size, min_samples, cluster_selection_method
    )
    noise_frac_raw = float((labels < 0).mean())
    if noise == "assign":
        key = ("assign", min_cluster_size, min_samples, cluster_selection_method)
        if key not in cache:
            cache[key] = nearest_labelled(X, labels)
        labels = cache[key]
        noise = "drop"  # nothing is left in the noise set
    if trim > 0:
        labels = np.where(trim_outliers(outlier, trim), labels, -2)  # -2: trimmed, never selected
    noise_idx = np.flatnonzero(labels == -1)
    cluster_ids = np.unique(labels[labels >= 0])
    groups = [np.flatnonzero(labels == c) for c in cluster_ids]
    sizes = np.array([len(g) for g in groups])
    noise_frac = len(noise_idx) / len(X)

    if noise == "drop":
        n_noise = 0
    elif noise == "prop":
        n_noise = round(n * noise_frac)
    else:
        n_noise = round(n * float(noise))
    n_noise = min(n_noise, len(noise_idx))

    weights = {"prop": sizes, "sqrt": np.sqrt(sizes), "equal": np.ones_like(sizes)}[allocation]
    alloc = allocate(sizes, weights, n - n_noise)
    parts = [sample_within(g, a, rng, within, outlier) for g, a in zip(groups, alloc)]
    parts.append(sample_within(noise_idx, n_noise, rng, within, outlier))
    idx = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)

    n_filled = n - len(idx)
    if n_filled > 0:
        rest = np.setdiff1d(np.arange(len(X)), idx)
        idx = np.concatenate([idx, rest[np.argsort(outlier[rest], kind="stable")[:n_filled]]])
    return np.sort(idx.astype(np.int64)), {
        "n_clusters": int(len(cluster_ids)),
        "noise_frac": round(noise_frac_raw, 4),
        "n_noise_selected": int(n_noise),
        "n_filled": int(max(n_filled, 0)),
        "cluster_seconds": round(fit_s, 2),
        "backend": backend,
    }


def select_kmeans_glosh(
    X,
    n,
    rng,
    cache,
    k: int = 100,
    trim: float = 0.1,
    allocation: str = "prop",
    within: str = "stratified",
    min_cluster_size: int = 50,
    kmeans_seed: int = 0,
):
    """Hybrid: k-means partition and allocation, HDBSCAN/GLOSH outlier scores inside.

    Isolates what density adds beyond the partition: the k-means baseline's clusters
    and proportional allocation are kept; the `trim` fraction of the pool with the
    highest GLOSH score is removed, and each cluster is sampled stratified by GLOSH.
    """
    km_labels, _, km_s = _kmeans(X, k, kmeans_seed, cache)
    _, outlier, hdb_s, backend = run_hdbscan(X, cache, min_cluster_size, None, "eom")
    keep = trim_outliers(outlier, trim)
    groups = [np.flatnonzero((km_labels == c) & keep) for c in range(k)]
    sizes = np.array([len(g) for g in groups])
    weights = {"prop": sizes, "sqrt": np.sqrt(sizes), "equal": (sizes > 0).astype(float)}[allocation]
    alloc = allocate(sizes, weights, n)
    idx = np.concatenate([sample_within(g, a, rng, within, outlier) for g, a in zip(groups, alloc)])
    return np.sort(idx.astype(np.int64)), {
        "n_clusters": k,
        "cluster_seconds": round(km_s + hdb_s, 2),
        "backend": backend,
    }


SELECTORS = {
    "full": select_full,
    "random": select_random,
    "kmeans": select_kmeans,
    "kcenter": select_kcenter,
    "d2_lite": select_d2_lite,
    "hdbscan": select_hdbscan,
    "kmeans_glosh": select_kmeans_glosh,
}
