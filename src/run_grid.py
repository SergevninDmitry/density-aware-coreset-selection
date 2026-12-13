"""Run a (method x budget x seed x trainer) grid described by a YAML config.

Usage:
    python src/run_grid.py --config configs/smoke.yaml
    # parallel on one GPU: start several shards
    python src/run_grid.py --config configs/main.yaml --shard 0/3 &
    python src/run_grid.py --config configs/main.yaml --shard 1/3 &
    python src/run_grid.py --config configs/main.yaml --shard 2/3 &

Results: results/<name>/runs_shard<i>.jsonl (one JSON line per run; finished
runs are skipped on restart) and results/<name>/selections/*.npy (indices).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from common import RESULTS_DIR, get_device, read_jsonl
from data import load_arrays, long_tail_indices
from features import load_embeddings, reduce, reduce_subset
from selection import SELECTORS
from train import train_linear_probe, train_resnet


def diagnostics(X: np.ndarray, idx: np.ndarray, y: np.ndarray, n_classes: int) -> dict:
    """Label-based diagnostics (analysis only; selection never sees labels)."""
    counts = np.bincount(y[idx], minlength=n_classes)
    p = counts[counts > 0] / counts.sum()
    entropy = float(-(p * np.log(p)).sum() / np.log(n_classes))
    # coverage: mean distance from every pool point to its nearest selected point
    dev = get_device()
    xt, s = torch.from_numpy(X).to(dev), torch.from_numpy(X[idx]).to(dev)
    mins = []
    for i in range(0, len(xt), 4096):
        mins.append(torch.cdist(xt[i : i + 4096], s).min(1).values)
    cov = torch.cat(mins)
    return {
        "class_entropy": round(entropy, 4),
        "min_class_count": int(counts.min()),
        "max_class_count": int(counts.max()),
        "coverage_mean": round(cov.mean().item(), 5),
        "coverage_p95": round(cov.quantile(0.95).item(), 5),
    }


def build_jobs(cfg: dict):
    jobs = []
    for m in cfg["methods"]:
        budgets = [1.0] if m["fn"] == "full" else cfg["budgets"]
        for b in budgets:
            for s in cfg["seeds"]:
                jobs.append((m, float(b), int(s)))
    return jobs


def load_done(out_dir: Path) -> set:
    done = set()
    for f in out_dir.glob("runs_shard*.jsonl"):
        for r in read_jsonl(f):
            done.add((r["method"], r["budget"], r["seed"], r["trainer"]))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i")
    args = ap.parse_args()
    shard_i, shard_n = map(int, args.shard.split("/"))

    cfg = yaml.safe_load(Path(args.config).read_text())
    out_dir = RESULTS_DIR / cfg["name"]
    (out_dir / "selections").mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(Path(args.config).read_text())
    out_file = out_dir / f"runs_shard{shard_i}.jsonl"
    if out_file.exists() and out_file.stat().st_size and not out_file.read_bytes().endswith(b"\n"):
        with open(out_file, "a") as f:  # a stop mid-write left a truncated line: start a fresh one
            f.write("\n")

    ds, emb_model = cfg["dataset"], cfg["embedding"]
    red = cfg.get("reduction", {"method": "pca", "dim": 50})
    (x_tr, y_tr), (x_te, y_te), n_classes = load_arrays(ds)
    trainers = cfg["trainers"]
    if "linear_probe" in trainers:
        emb_tr, emb_te = load_embeddings(ds, emb_model, "train"), load_embeddings(ds, emb_model, "test")
    pool_cfg = cfg.get("pool")  # optional sub-pool, e.g. {imbalance: 100, seed: 0} for CIFAR-10-LT
    if pool_cfg:
        pool = long_tail_indices(y_tr, n_classes, float(pool_cfg["imbalance"]), int(pool_cfg.get("seed", 0)))
        np.save(out_dir / "pool_indices.npy", pool)  # selections below index into this pool
        x_tr, y_tr = x_tr[pool], y_tr[pool]
        if "linear_probe" in trainers:
            emb_tr = emb_tr[pool]
        X, reduce_s = reduce_subset(ds, emb_model, pool, red["method"], red["dim"])
        print(f"pool: {len(pool)} samples, class counts {np.bincount(y_tr, minlength=n_classes).tolist()}")
    else:
        X, reduce_s = reduce(ds, emb_model, red["method"], red["dim"])

    jobs = [j for k, j in enumerate(build_jobs(cfg)) if k % shard_n == shard_i]
    done = load_done(out_dir)
    cache: dict = {}
    print(f"[shard {shard_i}/{shard_n}] {len(jobs)} jobs, features {X.shape} (reduce {reduce_s:.1f}s)")

    for m, budget, seed in jobs:
        todo = [t for t in trainers if (m["name"], budget, seed, t) not in done]
        if not todo:
            continue
        n_sel = len(X) if m["fn"] == "full" else int(round(budget * len(X)))
        rng = np.random.default_rng([seed, int(budget * 1000)])
        t0 = time.perf_counter()
        idx, info = SELECTORS[m["fn"]](X, n_sel, rng, cache, **m.get("params", {}))
        select_s = time.perf_counter() - t0
        assert len(idx) == n_sel and len(np.unique(idx)) == n_sel, (m["name"], len(idx), n_sel)
        np.save(out_dir / "selections" / f"{m['name']}_b{budget}_s{seed}.npy", idx)
        diag = diagnostics(X, idx, y_tr, n_classes)

        for trainer in todo:
            tcfg = cfg.get(trainer, {})
            if trainer == "resnet":
                res = train_resnet(x_tr, y_tr, idx, x_te, y_te, n_classes, tcfg, seed)
            elif trainer == "linear_probe":
                res = train_linear_probe(emb_tr, y_tr, idx, emb_te, y_te, n_classes, tcfg, seed)
            else:
                raise ValueError(f"unknown trainer {trainer!r}")
            row = {
                "name": cfg["name"], "dataset": ds, "embedding": emb_model,
                "reduction": f"{red['method']}{red['dim']}", "method": m["name"], "fn": m["fn"],
                "params": m.get("params", {}), "budget": budget, "n_selected": n_sel, "seed": seed,
                "pool_size": len(X),
                "trainer": trainer, "select_seconds": round(select_s, 2), **info, **diag, **res,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            }
            with open(out_file, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{m['name']:>24} b={budget:<4} s={seed} {trainer:>12}: "
                  f"acc={res['test_acc']:.2f} (select {select_s:.1f}s, train {res['train_seconds']:.1f}s)")


if __name__ == "__main__":
    main()
