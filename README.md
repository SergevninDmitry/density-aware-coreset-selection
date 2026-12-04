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
results/              raw results (CSV/JSON), logs
report/               report sources; report/figures/ for plots and diagrams
data/                 datasets and cached embeddings (git-ignored)
```

## Status

Planning stage: topic, literature and experiment design done; implementation in progress.

## How to run

*To be written after the code is implemented (required deliverable: run instructions).*

```bash
pip install -r requirements.txt
# python src/extract_embeddings.py ...
# python src/select.py ...
# python src/train.py ...
```

## LLM usage

An LLM assistant was used in this project. All usage is logged in [`docs/llm_usage.md`](docs/llm_usage.md), as the course requires.
