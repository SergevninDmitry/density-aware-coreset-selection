# Experiment Design

## Goal

Compare label-free coreset selection strategies at aggressive pruning rates. Test whether **density-aware selection with HDBSCAN** (our modification) improves over random, k-means-based and graph-based (D²-style) selection. Measure the accuracy/compute trade-off.

Setting: the selection step sees **no labels**. Labels are used only (a) to train the final model on the selected subset, which simulates "select, then annotate", and (b) for evaluation and analysis.

## Data

| Dataset | Role | Notes |
|---|---|---|
| CIFAR-10 (50k train / 10k test) | main | standard in ELFS and D², so results are comparable |
| CIFAR-100 | optional | harder, more classes, so clustering matters more |
| MedMNIST (e.g. PathMNIST / DermaMNIST) | optional, application angle | shows the healthcare use case where labels are expensive |

## Pipeline

```
images ──► frozen foundation model ──► embeddings (cache to data/*.npy)
                                          │
                          L2-normalise ──► PCA (50d) [/ UMAP]
                                          │
                      selection method (budget k%) ──► indices.json
                                          │
             train ResNet-18 from scratch on the subset ──► test accuracy
```

### Embeddings
- **DINOv2 ViT-S/14** (`facebook/dinov2-small`): main.
- **CLIP ViT-B/32**: ablation (RQ3).
- Images resized to 224. Run on GPU once and cache the results.

### Dimensionality reduction
- PCA to 50 dimensions (main). UMAP to 10–20 dimensions as an ablation (HDBSCAN usually works better after UMAP).

## Methods

| ID | Method | Description |
|---|---|---|
| B0 | Random | uniform random subset |
| B1 | k-means stratified | k-means (k ∈ {10, 50, 100}), budget split across clusters in proportion to cluster size, random within each cluster ("cluster-then-random", as in Diversify & Conquer) |
| B2 | k-Center greedy | classic geometric coverage coreset (optional, if time allows) |
| B3 | D²-lite | exact kNN graph (GPU, PyTorch); label-free difficulty = local density or distance to cluster centre; forward + reverse message passing (simplified from D² Pruning) |
| B4 | ELFS-lite | k-means pseudo-labels → short proxy training → AUM/forgetting scores → double-end pruning (optional; most expensive) |
| **Ours** | **HDBSCAN density-aware** | see below |

### Our method (the "own modification")
1. Run HDBSCAN on the reduced embeddings → clusters of different density, a noise set, and GLOSH outlier scores.
2. **Budget allocation across clusters:**
   - (a) proportional to size;
   - (b) ∝ √size, which favours small clusters / rare modes;
   - (c) equal per cluster.
3. **Within-cluster sampling:** stratify by membership probability / GLOSH score, so a cluster contributes both prototypical and boundary samples instead of only "easy" central ones.
4. **Noise handling (RQ2):**
   - (i) drop all noise;
   - (ii) treat the noise as one extra pool and give it its proportional share;
   - (iii) keep a fixed fraction ρ ∈ {0, 5, 10, 20}%.

Hypothesis: (b) + stratified sampling + a small noise share beats k-means at 10–20% budgets. Reason: k-means splits dense regions too finely and gives too little weight to small, distinct modes.

## Training protocol (identical for all methods)
- ResNet-18 (CIFAR variant), SGD + momentum, OneCycle LR, mixed precision, standard augmentation (random crop + flip).
- **Fixed number of optimisation steps** across budgets, roughly equivalent to the compute of 40–60 full-data epochs. Decide this and justify it in the report: equal steps vs equal epochs is a known design choice in the coreset literature.
- 3 seeds per configuration. Report mean ± std.
- Cheap sanity check: linear probe on frozen embeddings, trained on the subset (seconds per run).

## Parameter grid

| Factor | Values |
|---|---|
| Budget kept | 10%, 20%, 30% (+ 50% if time allows) |
| HDBSCAN `min_cluster_size` | e.g. 25, 50, 100, 200 |
| Allocation | proportional / √ / equal |
| Noise share ρ | 0, 5, 10, 20% |
| Embedding model | DINOv2 vs CLIP |
| Reduction | PCA-50 vs UMAP |

Prioritise: first the main comparison (all methods × 3 budgets × 3 seeds), then the ablations, each on a single budget (20%).

## Metrics
- **Quality:** test accuracy (mean ± std); per-class accuracy and the worst class.
- **Cost:** wall-clock time and peak memory for embedding, reduction, clustering and selection; training time.
- **Diagnostics:** number of clusters, noise fraction; ARI/NMI between clusters and true labels (analysis only); class distribution of the subset (balance/entropy); coverage = mean distance from each full-pool point to its nearest selected point.

## Planned figures and tables
1. Pipeline diagram (own drawing).
2. Accuracy vs budget, one line per method.
3. 2-D UMAP plot of selected points: random vs k-means vs ours.
4. Ablation bar charts: allocation, noise share, `min_cluster_size`.
5. Cost table: selection time and accuracy for each method.
6. Class distribution of the selected subsets.

## Fairness and reproducibility checklist
- [ ] Same embeddings, test set, training script and steps for all methods
- [ ] Seeds fixed and logged
- [ ] Hardware, library versions and runtime configuration recorded
- [ ] Selected indices saved to `results/` so every subset can be re-trained
- [ ] Separate what is reused (open-source code) from what is my own work
- [ ] Report negative results honestly
