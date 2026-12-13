"""Dataset loading as raw uint8 arrays (N, 32, 32, 3) + int labels."""
from __future__ import annotations

import numpy as np
from torchvision.datasets import CIFAR10, CIFAR100

from common import DATA_DIR

DATASETS = {
    "cifar10": (CIFAR10, 10),
    "cifar100": (CIFAR100, 100),
}


def load_arrays(name: str):
    """Return (x_train, y_train), (x_test, y_test), n_classes."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; options: {list(DATASETS)}")
    cls, n_classes = DATASETS[name]
    tr = cls(root=str(DATA_DIR), train=True, download=True)
    te = cls(root=str(DATA_DIR), train=False, download=True)
    return (
        (np.asarray(tr.data), np.asarray(tr.targets, dtype=np.int64)),
        (np.asarray(te.data), np.asarray(te.targets, dtype=np.int64)),
        n_classes,
    )


def long_tail_indices(y: np.ndarray, n_classes: int, imbalance: float, seed: int = 0) -> np.ndarray:
    """Indices of a long-tailed sub-pool (as in CIFAR-10-LT, Cao et al. 2019).

    Class c keeps n_max * imbalance^(-c / (C - 1)) samples, so class 0 keeps all of
    its samples and the last class keeps n_max / imbalance. The test set stays balanced.
    """
    rng = np.random.default_rng(seed)
    n_max = int(np.bincount(y, minlength=n_classes).max())
    idx = []
    for c in range(n_classes):
        n_c = int(n_max * imbalance ** (-c / (n_classes - 1)))
        idx.append(rng.choice(np.flatnonzero(y == c), size=n_c, replace=False))
    return np.sort(np.concatenate(idx))
