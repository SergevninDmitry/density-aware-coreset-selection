# Density-Aware Label-Free Coreset Selection

**Selecting small, representative training subsets with foundation-model embeddings and HDBSCAN**

Course project for *Frontiers in Big Data Computing* (大数据计算技术前沿), Harbin Institute of Technology, Autumn 2026.

## Motivation

Labelling and training on full datasets is expensive, especially in domains such as healthcare and industrial inspection, where every label costs expert time. *Label-free coreset selection* asks:

> Given an unlabeled pool and an annotation/training budget of k% of the data, which samples should we choose so that a model trained on them performs as close as possible to one trained on the full dataset?

Recent work (ELFS, ICLR 2025; D² Pruning, ICLR 2024) shows that embedding geometry from pretrained models plus clustering is a strong signal for this. Most methods rely on **k-means**, which assumes roughly spherical clusters of similar size and requires choosing *k*. This project tests whether a **density-based** alternative (HDBSCAN) works better. HDBSCAN finds clusters of varying density, does not need *k*, and gives an outlier score for each point (GLOSH).

## Research questions

- **RQ1.** Does HDBSCAN-based budget allocation beat random and k-means-based selection at aggressive pruning rates (keeping 10–30% of the data)?
- **RQ2.** How should density outliers (HDBSCAN noise / high GLOSH score) be treated: dropped, kept, or sampled at a fixed rate?
- **RQ3.** How sensitive are the results to the embedding model (DINOv2 vs CLIP), the dimensionality reduction, and `min_cluster_size`? How much compute does each selection method cost?

## Repository layout

```
docs/                 English design docs (feed directly into the report)
  experiment_design.md  data, methods, baselines, metrics, parameter grid
  literature.md         paper notes with verified venues and links
  report_outline.md     chapter structure with word budget (≥ 5,000 words)
  llm_usage.md          LLM usage disclosure log (required by the course)
src/                  code (embeddings, selection methods, training, evaluation)
results/              raw results (JSONL/CSV), selected subset indices, tables
report/               report sources; report/figures/ for plots and diagrams
data/                 datasets and cached embeddings (git-ignored)
```

## Status

Complete: all experiment grids have finished. The research report is `report/research_report.md`, the experiment report is `report/experiment_report.md`, and the result tables are in `results/tables/`.

## How to run

Tested with Python 3.14, PyTorch 2.14 (CUDA 13.0) on an NVIDIA L4 (all grids, about 12 hours of training) and a T4 (smoke run). Package versions are pinned in `requirements.txt`.

```bash
# 0. install (install PyTorch with CUDA first)
pip install -r requirements.txt

# 1. frozen foundation-model embeddings (downloads CIFAR-10 and the model; cached in data/embeddings/)
python src/extract_embeddings.py --dataset cifar10 --model dinov2_s
python src/extract_embeddings.py --dataset cifar10 --model clip_b32   # optional, for the ablation

# 2. quick end-to-end check (all methods, 10% budget, tiny training)
python src/run_grid.py --config configs/smoke.yaml
python src/summarize.py --name smoke

# 3. main comparison and ablations (several shards can share one GPU)
python src/run_grid.py --config configs/main.yaml --shard 0/2 &
python src/run_grid.py --config configs/main.yaml --shard 1/2 &
wait
python src/summarize.py --name main
python src/run_grid.py --config configs/ablation.yaml
python src/summarize.py --name ablation

# 4. method v2, long-tailed pool (with its control runs), representations
for g in improve lt lt_extra repr_clip repr_umap; do
    python src/run_grid.py --config configs/$g.yaml && python src/summarize.py --name $g
done

# 5. diagnostics, tables and figures (the last two need no GPU)
python src/cluster_diagnostics.py
python src/class_diagnostics.py --pool full && python src/class_diagnostics.py --pool lt
python src/make_figures.py
python src/make_diagrams.py
```

Runs that already finished are skipped on restart, so an interrupted grid can be resumed with the same command.

### Code map

| File | What it does |
|---|---|
| `src/extract_embeddings.py` | DINOv2-S / CLIP ViT-B/32 embeddings; images resized on the GPU |
| `src/features.py` | L2 normalisation, PCA / UMAP reduction (cached) |
| `src/selection.py` | selectors: `random`, `kmeans` (cluster-then-sample), `kcenter` (greedy k-Center), `d2_lite` (simplified label-free D² Pruning), **`hdbscan` (ours)**, `kmeans_glosh` (hybrid) |
| `src/train.py` | ResNet-18 from scratch with GPU-resident data and GPU augmentation; linear probe on frozen embeddings |
| `src/run_grid.py` | method × budget × seed × trainer grid from a YAML config; JSONL logs, saved subset indices |
| `src/summarize.py` | mean ± std summary tables |
| `configs/*.yaml` | `smoke` (pipeline check), `main` (comparison), `ablation` (our method's design choices), `improve` (method v2), `lt` and `lt_extra` (long-tailed pool), `repr_*` (CLIP, UMAP) |
| `src/cluster_diagnostics.py`, `src/class_diagnostics.py` | cluster statistics; where each class ends up in the clusterings |
| `src/make_figures.py`, `src/make_diagrams.py` | all tables and figures of the reports |

## LLM usage

An LLM assistant was used in this project. All usage is logged in [`docs/llm_usage.md`](docs/llm_usage.md), as the course requires.
