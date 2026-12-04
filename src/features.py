"""Load cached embeddings and reduce their dimensionality (cached on disk)."""
from __future__ import annotations

import json

import numpy as np

from common import EMB_DIR, Timer


def load_embeddings(dataset: str, model: str, split: str = "train") -> np.ndarray:
    path = EMB_DIR / f"{dataset}_{model}_{split}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run src/extract_embeddings.py first")
    return np.load(path)


def load_labels(dataset: str, split: str = "train") -> np.ndarray:
    return np.load(EMB_DIR / f"{dataset}_{split}_labels.npy")


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def reduce(dataset: str, model: str, method: str = "pca", dim: int = 50, seed: int = 0):
    """L2-normalise, then reduce with PCA or UMAP (UMAP runs on a PCA-50 projection).

    Returns (features float32 (N, dim), seconds). Results are cached in data/embeddings/.
    """
    cache = EMB_DIR / f"{dataset}_{model}_train_{method}{dim}.npy"
    meta_path = cache.with_suffix(".json")
    if cache.exists() and meta_path.exists():
        return np.load(cache), json.loads(meta_path.read_text())["seconds"]

    x = l2_normalize(load_embeddings(dataset, model, "train"))
    with Timer() as t:
        if method == "none":
            z = x
        elif method in ("pca", "umap"):
            from sklearn.decomposition import PCA

            pca_dim = dim if method == "pca" else max(dim, 50)
            z = PCA(n_components=pca_dim, random_state=seed).fit_transform(x)
            if method == "umap":
                import umap

                z = umap.UMAP(
                    n_components=dim, n_neighbors=30, min_dist=0.0, random_state=seed
                ).fit_transform(z)
        else:
            raise ValueError(f"unknown reduction {method!r}")
    z = np.ascontiguousarray(z, dtype=np.float32)
    np.save(cache, z)
    meta_path.write_text(json.dumps({"seconds": round(t.seconds, 2), "shape": list(z.shape)}))
    return z, t.seconds
