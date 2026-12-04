"""Aggregate run logs into a mean ± std table.

Usage:
    python src/summarize.py --name smoke
Writes results/<name>/runs.csv (all runs) and results/<name>/summary.csv.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from common import RESULTS_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    out_dir = RESULTS_DIR / args.name

    rows = []
    for f in sorted(out_dir.glob("runs_shard*.jsonl")):
        rows += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"no runs in {out_dir}")
    df = pd.DataFrame(rows)
    df["params"] = df["params"].map(json.dumps)
    df.drop(columns=["per_class_acc"]).to_csv(out_dir / "runs.csv", index=False)

    agg = (
        df.groupby(["trainer", "method", "budget"])
        .agg(
            acc_mean=("test_acc", "mean"), acc_std=("test_acc", "std"),
            worst_class=("worst_class_acc", "mean"), entropy=("class_entropy", "mean"),
            coverage=("coverage_mean", "mean"), select_s=("select_seconds", "mean"),
            train_s=("train_seconds", "mean"), n_seeds=("seed", "nunique"),
        )
        .round(3)
        .reset_index()
        .sort_values(["trainer", "budget", "acc_mean"], ascending=[True, True, False])
    )
    agg.to_csv(out_dir / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
