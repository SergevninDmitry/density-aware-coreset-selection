# Experiment Report: Density-Aware Label-Free Coreset Selection with HDBSCAN

*Practical experiment, Frontiers in Big Data Computing, Harbin Institute of Technology, Autumn 2026*

Code: <https://github.com/SergevninDmitry/density-aware-coreset-selection> (`src/`, `configs/`). Raw results: `results/<grid>/runs_shard*.jsonl`; tables: `results/tables/`; figures: `report/figures/`.

## 1. Objective

When labels are expensive, the useful question is not "how do we train on all the data?" but "which small part of the data should we label?". This experiment studies **label-free coreset selection**. The selection step sees only the images. It chooses a subset of 10–30% of the pool. Only that subset is then labelled and used to train a model.

All the label-free methods we compare work in the embedding space of a frozen foundation model. Most of them, and both papers analysed in the research report (D² Pruning, ELFS), read that space through **k-means** clusters or a **fixed-radius neighbourhood**. Both assume that the important structure has one scale: clusters of similar size and density. Real data rarely looks like that. It has large dense modes, small rare modes, and scattered outliers.

The objective is to test whether a **density-based** reading of the embedding space, with HDBSCAN, gives better coresets than random, k-means-based, k-Center and graph-based (D²-style) selection, and at what cost. The research questions are:

- **RQ1.** Does HDBSCAN-based budget allocation beat random and k-means-based selection at aggressive budgets (keeping 10%, 20%, 30% of CIFAR-10)?
- **RQ2.** How should density outliers (HDBSCAN noise, high GLOSH score) be treated: dropped, kept in proportion, or given a fixed share?
- **RQ3.** How sensitive is the method to its own parameters (budget allocation rule, within-cluster sampling, `min_cluster_size`, cluster selection method) and to the representation (DINOv2 vs CLIP embeddings, PCA vs UMAP)? How much does each selection method cost?

## 2. Data and environment

**Data.** CIFAR-10: 50,000 training and 10,000 test images, 32×32, 10 balanced classes. CIFAR-10 is the standard benchmark in the coreset literature (CCS, D² Pruning and ELFS all report on it), so our numbers can be placed next to published ones. The training set is the unlabelled pool. Labels of the pool are used only (a) to train the final model on the selected subset, which simulates annotation of that subset, and (b) for analysis after selection (class balance, cluster purity).

**Embeddings.** DINOv2 ViT-S/14 (`facebook/dinov2-small`, 384-d, the layer-normalised CLS token). Images are resized from 32 to 224 pixels (bicubic, on the GPU) and normalised with ImageNet statistics. The embeddings are computed once and cached. For RQ3, CLIP ViT-B/32 (OpenAI weights through `open_clip`, 512-d) is used as an alternative encoder.

**Feature preparation.** Embeddings are L2-normalised and reduced with PCA to 50 dimensions (1.5 s). For RQ3, UMAP to 10 dimensions (on top of PCA-50) is also tested. Every selection method receives the same feature matrix.

**Hardware and software.** Lightning AI studio with one NVIDIA L4 GPU (24 GB) and 8 vCPUs (Intel Xeon, 2.2 GHz), 31 GB RAM. Python 3.14.7, PyTorch 2.14.0 (CUDA 13.0), torchvision 0.29.0, transformers 5.26.0, open_clip_torch 4.2.2, NumPy 2.5.3, scikit-learn 1.9.1, hdbscan 0.8.44, umap-learn 0.6.0, pandas 3.0.6. (Embeddings for DINOv2 were extracted earlier on a T4: 66 s for the training set, 14 s for the test set.)

## 3. Methods and baselines

All selectors share one interface, `fn(X, n, rng, cache, **params) -> indices` (`src/selection.py`). They never receive labels. Expensive deterministic steps (k-means, HDBSCAN, the kNN graph) are fitted once per grid and cached, so the random seed changes only the sampling and the training, not the clustering.

| Method | What it does | Origin |
|---|---|---|
| **Full** | all 50,000 images; upper reference | – |
| **Random** | uniform sample without replacement | standard baseline |
| **k-means (k=100)** | k-means on the features (fixed seed); budget split across the 100 clusters in proportion to cluster size; uniform sampling inside each cluster | "cluster, then sample" variant of Diversify and Conquer (Yu et al., ICML 2025) |
| **k-Center greedy** | repeatedly adds the pool point farthest from the current selection (exact, on GPU) | Sener & Savarese (ICLR 2018) |
| **D²-lite** | simplified label-free D² Pruning; see below | after Maharana et al. (ICLR 2024) |
| **HDBSCAN (ours)** | density-aware allocation; Section 4 | own modification |

**D²-lite.** The original D² Pruning initialises the graph with training-dynamics difficulty scores and tunes $(k, \gamma_r)$ by training many models. Without labels, we use a geometric difficulty instead: the distance of each point to its nearest of 100 k-means prototypes (the prototypicality score of Sorscher et al., 2022), normalised to [0, 1]. We build an exact 10-NN graph on the GPU, apply one forward message-passing step $s'_i = s_i + \sum_{j} e^{-\gamma d_{ij}/\tilde d}\, s_j$ (with $\tilde d$ the median neighbour distance, so $\gamma$ is scale-free, and $\gamma = 1$), and then select greedily with reverse message passing: after node $i$ is picked, each neighbour $j$ loses $s'_i\, e^{-\gamma d_{ij}/\tilde d}$. Differences from the paper: label-free scores, distance rather than squared distance in the kernel, one $\gamma$ for both passes, and no hyperparameter sweep. These choices keep the baseline label-free and cheap, as ours is. They also mean that D²-lite is a lower bound on what a tuned D² could reach.

**What is reused and what is our own.** Reused: the DINOv2 and CLIP checkpoints, scikit-learn (PCA, k-means), the `hdbscan` library (clustering and GLOSH scores), `umap-learn`, and the standard ResNet-18 architecture. Written for this project: the whole pipeline in `src/` (embedding extraction with GPU resizing, GPU-resident training with GPU augmentation, the grid runner with resumable logs), the implementations of k-Center, D²-lite and the cluster-then-sample baseline, and the HDBSCAN-based selection method with its allocation, sampling and noise rules.

## 4. Our modification: density-aware selection with HDBSCAN

**Motivation.** The research report (Chapter 3) points to two weaknesses of existing label-free methods. (1) Cluster-based methods inherit the k-means assumption of compact clusters of similar size. When a dense, easy region is split into many k-means clusters, it receives a large share of the budget, while a small, distinct mode may be merged into a neighbour and almost disappear. (2) Label-free D² ranks points by a fixed-bandwidth density estimate and cannot tell dense cores from sparse fringes at different scales. ELFS gets much of its gain from deciding which hard (often atypical or noisy) samples to leave out, but it needs proxy training for that decision.

HDBSCAN (Campello et al., 2013; McInnes et al., 2017) addresses both. It builds a hierarchy of density-based clusters, keeps the most stable ones, finds clusters of *different* densities, does not need the number of clusters, and gives every point a GLOSH outlier score (0 = deep inside a cluster, 1 = outlier). Points that belong to no stable cluster are labelled *noise*.

**Algorithm** (`select_hdbscan` in `src/selection.py`). Given features $X$ and budget $n$:

1. Run HDBSCAN on $X$ (default `min_cluster_size` = 50, `cluster_selection_method` = `eom`). Result: clusters $C_1, \dots, C_m$, a noise set $Z$, and GLOSH scores $o_i$.
2. **Noise share.** Reserve $n_Z$ samples for the noise set: $n_Z = 0$ (`drop`), $n_Z = n \cdot |Z|/N$ (`prop`, the noise set gets its share of the pool), or a fixed fraction ρ of $n$.
3. **Allocation across clusters.** Split the remaining $n - n_Z$ samples across clusters with weights $w_c = |C_c|$ (`prop`), $w_c = \sqrt{|C_c|}$ (`sqrt`, default) or $w_c = 1$ (`equal`). A water-filling routine caps each cluster at its size and passes the excess to the others, so the budget is always met exactly. The square root sits between the two extremes: large clusters still get more samples, but small modes get more than their proportional share.
4. **Sampling inside each cluster** (and inside the noise set): sort the members by GLOSH score and take a systematic sample with a random offset (`stratified`, default). This gives each cluster both prototypical and boundary points in their natural proportion, instead of only central points or only edge points. Alternatives: `random` (uniform) and `core` (lowest GLOSH scores only).
5. If the clusters cannot absorb the budget, fill the remainder with the remaining points of lowest outlier score.

**Hypothesis.** √-allocation plus GLOSH-stratified sampling plus a moderate noise share should beat k-means at the 10–20% budgets, because it does not over-sample dense regions and does not drop rare modes. Whether noise should be kept is open (RQ2): noise points may be informative hard examples or useless outliers.

**A first observation from the smoke run.** On DINOv2 PCA-50 features with `min_cluster_size` = 50, HDBSCAN finds only **10 clusters and labels 54% of the pool as noise** (fit time 55 s on 8 CPU cores). High noise fractions are typical for HDBSCAN in 50 dimensions, where densities are hard to separate. This matters for interpreting the method. With `noise = prop`, about half of the budget goes to the noise set, sampled along its GLOSH scores. The √-allocation acts on only 10 large clusters, where it behaves much like proportional allocation. The ablation therefore also varies the cluster selection method (`leaf`, which returns many smaller clusters) and the reduction (UMAP), which change this structure. Cluster statistics for all settings are given in Table E4 (`results/tables/clusters.md`, produced by `src/cluster_diagnostics.py`).

The diagnostics show two clearly different regimes:

- **PCA-50: pure cores plus a large noise set.** For `min_cluster_size` between 25 and 100, HDBSCAN keeps 10–19 clusters that are almost pure (purity 0.83–0.999 against the true classes) and labels 54–78% of the pool as noise. It finds the dense cores of the classes and gives up on everything between them. The match with the classes is not one to one: at the default setting, cars and trucks share one cluster (7,532 images, purity 0.51) and birds form two (`results/tables/classes_full.md`). At `min_cluster_size` = 200 the hierarchy collapses: 4 clusters, one of them holding 21,582 points from several classes (purity 0.31). Each fit takes about 57 s on 8 CPU cores.
- **UMAP-10: almost no noise, but merged classes.** On UMAP features the noise share drops to 0.5–2.8% and a fit takes about 2 s (plus 152 s for UMAP itself). However, one cluster of 15,571 points (about three classes) survives at every `min_cluster_size`, so purity falls to about 0.77. Under √-allocation such a merged cluster receives *less* than its proportional share, so the classes inside it would be under-represented in the coreset.

For comparison, plain k-means with k = 10 matches the classes well on both representations (ARI 0.83 on PCA-50, 0.91 on UMAP-10). In other words, on CIFAR-10 with DINOv2 features the classes form compact, similar-sized groups, which is exactly what k-means assumes. This is the setting where a density-based method has the *least* structural advantage. We expect the comparison to favour HDBSCAN more on data with real long-tail structure (Chapter 5 of the research report discusses this).

### 4.1 Method v2 and a long-tailed pool (designed before the main results were known)

The diagnostics above were available before any HDBSCAN run of the main grid had finished. They point to two specific weaknesses of the first version, and to one mismatch between the hypothesis and the benchmark. We therefore fixed three additional experiments in advance (commit history of `configs/improve.yaml` and `configs/lt.yaml`). Their settings were not tuned on the test set.

1. **`hdb_trim` (method v2): fix the noise rule.** With 54% of the pool labelled as noise, the all-or-nothing noise rule decides most of the budget. In v2, every noise point joins the cluster of its nearest clustered point, so allocation covers the whole pool. Then the 10% of the pool with the highest GLOSH scores is removed before sampling. This is the density analogue of the hard-example pruning that drives ELFS, but it needs no proxy training. β = 0.1 is the value ELFS reports for CIFAR-10 with DINO features at high pruning rates; it was not searched. The rest is unchanged (√-allocation, GLOSH-stratified sampling).
2. **`km_glosh` (hybrid): separate the partition from the scores.** The k-means partition matches the CIFAR-10 classes better than HDBSCAN's (ARI 0.83 vs 0.78), but only HDBSCAN provides outlier scores. The hybrid keeps the k-means baseline's partition and proportional allocation exactly, and adds only the 10% GLOSH trim and GLOSH-stratified sampling inside each cluster. If it beats the k-means baseline, the value of density lies in the *scores*, not in the *partition*.
3. **CIFAR-10-LT: test the hypothesis where it applies.** The hypothesis is that density-aware allocation protects rare modes. Balanced CIFAR-10 has no rare modes. Following the standard CIFAR-10-LT construction (Cao et al., 2019), the pool keeps $5000 \cdot 100^{-c/9}$ images of class $c$: 12,406 images, from 5,000 airplanes down to 50 trucks. The test set stays balanced, so rare classes count as much as frequent ones, and worst-class accuracy becomes a key metric. Settings fixed in advance: `min_cluster_size` scaled with the pool size (50 × 12.4k / 50k ≈ 12, rounded to 15); 4,000 training steps for every run (about 80 epochs of the full pool; half the cost of the main grid); PCA fitted on the pool only. Methods: full pool, random, k-means, HDBSCAN v1, HDBSCAN v2 and the hybrid, at 10/20/30% of the pool, 3 seeds.

A selection-only check on the LT pool (labels used only to count) already shows the expected mechanism. At a 10% budget, random selection keeps 2 of the 50 truck images and 5 of the 83 ship images. k-means keeps 5 and 11, HDBSCAN v1 keeps 5 and 16. Whether this translates into accuracy is what the training runs measure.

**Code check.** The extended selector reproduces the original one exactly on every ablation setting (same indices and metadata for 10 settings × 3 budgets), and two HDBSCAN fits on the same features give identical labels and GLOSH scores.

## 5. Experimental design

**Training protocol (identical for all methods).** ResNet-18, CIFAR variant (3×3 stem, no max-pooling), trained from scratch on the selected subset. SGD with Nesterov momentum 0.9, weight decay 5·10⁻⁴, batch size 256, one-cycle learning-rate schedule (peak 0.1, 15% warm-up, linear decay), mixed precision. Augmentation: random 32×32 crop from a 4-pixel reflect-padded image and horizontal flip. The whole subset and the augmentation live on the GPU, so data loading is not a bottleneck. Evaluation on the full CIFAR-10 test set.

**Equal steps, not equal epochs.** Every run uses **8,000 optimisation steps**, whatever the budget. This equals about 41 epochs of the full dataset, 136 epochs of a 30% subset and 400 epochs of a 10% subset. We chose this because the coreset literature (CCS, D² Pruning, ELFS) compares methods at a fixed number of iterations: the practical promise of a coreset is the same model quality with less labelling, not less training per sample. Equal epochs would give small subsets very little training and confound subset quality with under-training. The value 8,000 comes from a timing run (34 ms per step on the L4, 280 s per run) and is a compromise between the 40–60 full-data epochs planned in the design and the GPU budget of the course. It is shorter than the 40,000 iterations of ELFS, so our absolute accuracies are lower than published ones (full data: 94.0% here vs 95.5% in ELFS), but all methods are trained identically.

**Linear probe.** As a cheap second view, a logistic-regression classifier is trained on the frozen DINOv2 embeddings of the subset (Adam, learning rate 0.01, 500 full-batch steps, weight decay 10⁻⁴). It takes about a second per run.

**Grid.**
- *Main grid* (`configs/main.yaml`): 5 methods × 3 budgets (10, 20, 30%) × 3 seeds, plus full data × 3 seeds; both trainers. 48 ResNet runs.
- *Ablation grid* (`configs/ablation.yaml`): 12 variants of our method at the 20% budget, 3 seeds each. One factor changes at a time from the default (√-allocation, GLOSH-stratified, noise in proportion, `min_cluster_size` 50, `eom`). 36 ResNet runs.
- *Improvement grid* (`configs/improve.yaml`): method v2 and the k-means/GLOSH hybrid (Section 4.1) at 10/20/30% × 3 seeds. 18 ResNet runs.
- *Long-tail grid* (`configs/lt.yaml`): CIFAR-10-LT pool; full pool, random, k-means, HDBSCAN v1, v2 and the hybrid at 10/20/30% × 3 seeds, 4,000 steps per run. 48 ResNet runs.
- *Long-tail control grid* (`configs/lt_extra.yaml`): k-means with √-allocation, k-Center and D²-lite on the same pool, budgets, seeds and training as the long-tail grid. 27 ResNet runs. These runs were added on 2026-12-25, after the long-tail results were known, to close two gaps: the first grid gave √-allocation only to HDBSCAN, so partition and allocation rule were confounded, and it lacked two baselines of the main grid.
- *Representation grids* (`configs/repr_clip.yaml`, `configs/repr_umap.yaml`; RQ3): k-means and HDBSCAN at 20% with CLIP instead of DINOv2, and with UMAP-10 instead of PCA-50. 12 ResNet runs.

**Seeds.** Seed $s$ fixes the sampling generator (seeded with $[s, 1000 \cdot \text{budget}]$) and the training (initialisation, batch order, augmentation). Clusterings are fitted once with a fixed seed, so seed-to-seed variation reflects sampling and training noise, not different clusterings.

**Metrics.**
- *Quality:* test accuracy (mean ± standard deviation over 3 seeds); worst-class accuracy; difference from random at the same budget and seed (paired).
- *Cost:* wall-clock time of fitting (clustering, kNN graph) and of sampling; training time.
- *Diagnostics (labels used only for analysis):* class balance of the subset (normalised class entropy, size of the smallest class); coverage (mean distance from each pool point to its nearest selected point in feature space); for clusterings, the number of clusters, the noise fraction, and ARI / NMI / purity against the true classes.

**Fairness checklist.** Same embeddings, features, test set, training script and step budget for every method; seeds fixed and logged; every selected subset saved in the repository (`results/<grid>/selections/*.npy`) so any run can be retrained; hardware and library versions recorded above; negative results reported as they are.

## 6. Results and analysis

All seven grids finished: 189 ResNet-18 runs and 189 linear-probe runs, about 12 hours of training on the L4. Every number below is a mean over 3 seeds. "Paired difference" means the accuracy of a method minus the accuracy of random selection *with the same seed and budget*; the same seed fixes the network initialisation and batch order, so this difference removes much of the training noise. All tables are produced by `src/make_figures.py` and are also stored in `results/tables/`.

**Summary of findings.**

1. On balanced CIFAR-10, no label-free method is clearly better than random at 20–30%. At 10%, HDBSCAN is the best method and beats random in all three paired seeds (+0.57 points), while k-Center and D²-lite fall 2–3 points *below* random.
2. On the long-tailed pool CIFAR-10-LT, both HDBSCAN variants beat random in all 18 paired comparisons, by 3.4–5.4 points on average, while k-means gains at most 3.5 points (with either allocation rule) and at most 1 point at 30%, and k-Center and D²-lite fall below random. This holds for a ResNet trained from scratch. A linear probe on frozen features gives a different ranking, in which HDBSCAN has no consistent advantage and v2 is below random (Section 6.4).
3. The strongest single effect in the whole study is the treatment of HDBSCAN noise. Dropping the noise points or sampling only cluster cores costs 5–7 points.
4. The method is insensitive to its own parameters (`min_cluster_size`, allocation rule, `eom`/`leaf`), but sensitive to the representation. With CLIP features or UMAP reduction it loses about 1 point to k-means.
5. HDBSCAN is the slowest selector here (54 s on PCA-50), but this is still only a fifth of one training run.

### 6.1 RQ1: main comparison on CIFAR-10

**Table E1. CIFAR-10, ResNet-18 test accuracy (%), mean ± std over 3 seeds.** Full data: 93.98 ± 0.12.

| Method | 10% | 20% | 30% |
|---|---|---|---|
| Random | 82.77 ± 0.23 | 86.86 ± 0.27 | 90.12 ± 0.10 |
| k-means (k=100) | 82.88 ± 0.78 | 86.77 ± 0.21 | 89.90 ± 0.05 |
| k-Center greedy | 79.83 ± 0.68 | 87.03 ± 0.22 | 90.31 ± 0.34 |
| D²-lite | 80.82 ± 0.31 | **87.27 ± 0.18** | **90.53 ± 0.42** |
| HDBSCAN (ours) | **83.34 ± 0.12** | 87.13 ± 0.23 | 90.06 ± 0.37 |

![Figure E1](figures/fig_acc_vs_budget.png)

*Figure E1. (a) ResNet-18 accuracy against the budget. (b) Paired difference from random selection (mean ± std over seeds).*

**The differences are small, except at 10%.** At 20% and 30%, all five methods are within 0.7 points of each other, and the paired differences from random are at most +0.41 (D²-lite). These differences are of the same size as the seed-to-seed spread (0.1–0.8 points). With three seeds, we cannot claim that any method is better than random at these budgets. At 10% the picture is different. HDBSCAN beats random in every seed (+0.44, +0.54, +0.72), and k-means is at random level (+0.11 on average, with one seed below random). The two coverage-oriented methods are clearly worse: k-Center loses 2.9 points and D²-lite loses 1.9 points. This agrees with what CCS and ELFS report at high pruning rates: methods that spread the selection over the whole space pick many isolated, atypical images, and with a small budget there are not enough typical images left to learn each class. At 20–30% the same two methods recover and are slightly ahead, because the budget is large enough to cover both the dense regions and the edges.

**Why there is so little to gain on CIFAR-10.** The clustering diagnostics in Section 4 already suggested this. With DINOv2 features, the ten classes form compact, similar-sized groups (k-means with k = 10 reaches ARI 0.83 against the classes). A random sample of 5,000 images then already contains about 500 images of every class and covers every group evenly. A selector can only change *which* images of each group are taken, and at this budget that matters little. HDBSCAN's selections are actually *less* class-balanced than random ones: at 10% they contain between 341 (truck) and 632 (bird) images per class, against 482–522 for random. The extra images go mostly to bird, cat, deer and dog, which are the four classes with the lowest accuracy under random selection (70.6–80.1% at 10%). A likely reason is that these classes are less compact in the embedding space, so more of their images are HDBSCAN noise, and the noise set receives about half of the budget (see 6.2). The cluster membership confirms the first part (`src/class_diagnostics.py`): 74–84% of the images of these four classes are noise, against 23–68% for the other six. Cars and trucks are the opposite case. Only 23–26% of their images are noise and they share one cluster, whose budget √-allocation cuts, so they are selected least. That this shift causes the small gain at 10% is plausible, but we have not tested it.

**Linear probe.** On frozen DINOv2 features, a logistic-regression classifier reaches 96.3–96.5% with 10% of the data and 96.9–97.1% with 30%, against 97.6% with all of it. At every budget, all five methods are within 0.2 points of each other. The probe is saturated: a linear classifier on these features needs very few examples per class, so it does not separate subsets. We therefore use the ResNet trained from scratch as the main metric, as planned.

**Subset diagnostics.** The worst-class accuracy follows the mean accuracy. At 10%, HDBSCAN has the best worst class (70.8% vs 69.8% for random), and k-Center and D²-lite the worst (66.7%). Coverage (the mean distance from a pool point to its nearest selected point) is almost identical for random, k-means and HDBSCAN (0.380–0.381 at 10%) and *higher*, i.e. worse, for k-Center (0.411) and D²-lite (0.400). This surprised us. k-Center minimises the *maximum* distance, not the mean, and does so by spending the budget on outliers, which leaves the dense regions less well covered on average.

### 6.2 RQ2 and RQ3 (method parameters): ablation

**Table E2. Ablation of the HDBSCAN method at 20% budget, ResNet-18 test accuracy (%).** One factor is changed at a time from the default (bold). For reference: random 86.86, k-means 86.77.

| Factor | Variant | Accuracy | Worst class | Clusters | Noise fraction of pool |
|---|---|---|---|---|---|
| Allocation across clusters | proportional | 86.41 ± 0.11 | 74.8 | 10 | 54.5% |
| | **√size** | **87.13 ± 0.23** | 75.5 | 10 | 54.5% |
| | equal | 86.56 ± 0.29 | 73.8 | 10 | 54.5% |
| Sampling inside a cluster | random | 87.13 ± 0.38 | 76.3 | 10 | 54.5% |
| | **stratified by GLOSH** | **87.13 ± 0.23** | 75.5 | 10 | 54.5% |
| | core only (lowest GLOSH) | 80.39 ± 0.35 | 54.6 | 10 | 54.5% |
| Share of budget for noise | 0 (drop noise) | 81.87 ± 0.17 | 55.8 | 10 | 54.5% |
| | 5% | 83.49 ± 0.42 | 60.7 | 10 | 54.5% |
| | 20% | 85.39 ± 0.39 | 67.2 | 10 | 54.5% |
| | **pool share (≈ 54%)** | **87.13 ± 0.23** | 75.5 | 10 | 54.5% |
| `min_cluster_size` | 25 | 86.87 ± 0.38 | 76.3 | 16 | 61.9% |
| | **50** | **87.13 ± 0.23** | 75.5 | 10 | 54.5% |
| | 100 | 86.93 ± 0.68 | 76.5 | 10 | 61.7% |
| | 200 | 86.77 ± 0.43 | 74.7 | 4 | 48.5% |
| Cluster selection | **eom** | **87.13 ± 0.23** | 75.5 | 10 | 54.5% |
| | leaf | 87.07 ± 0.12 | 74.9 | 19 | 77.5% |

![Figure E3](figures/fig_ablation.png)

*Figure E3. Ablation at 20% budget (mean ± std over seeds). Vertical lines: random and k-means from the main grid.*

**RQ2: noise points must be kept.** This is the clearest result of the experiment. The accuracy grows steadily with the share of the budget given to HDBSCAN noise: 81.9% with no noise points, 83.5% with 5%, 85.4% with 20% and 87.1% when the noise set gets its share of the pool (about 54% of the budget). Dropping the noise costs 5.3 points, and the worst class falls from 75.5% to 55.8%. Sampling only the cluster cores (the points with the lowest GLOSH scores) is even worse: 80.4%. The two failures have the same cause. In PCA-50, HDBSCAN finds the dense *cores* of the classes and labels everything between the cores as noise. The cores are the most typical, easiest images. A training set made only of them teaches the network the prototype of each class but nothing about the boundaries between classes. The "noise" in this setting is not noise in the sense of corrupted or mislabelled data. It is the part of the data that carries the information about difficult cases. Our initial assumption that noise points "may be useless outliers" (Section 4) is therefore wrong for this data. Our hypothesis that they are informative hard examples is supported.

**The rest of the method barely matters.** All other variants are within 0.7 points of the default, and most are within the seed spread:

- *Allocation.* √-allocation is the best rule, but only by 0.6–0.7 points over proportional and equal allocation. With only 10 clusters (about one per class), the three rules distribute the budget similarly.
- *Sampling inside a cluster.* GLOSH-stratified and uniform sampling give the same accuracy (87.13 both). Stratification does not help, because a uniform sample already contains points at all GLOSH levels in their natural proportion. Only the extreme choice (cores only) hurts.
- *`min_cluster_size` and `eom`/`leaf`.* The clustering changes a lot (from 4 to 19 clusters, 48–78% noise, purity from 0.31 to 0.999; Table E4) but the accuracy does not (86.8–87.1). Even at `min_cluster_size` = 200, where one cluster merges several classes, the result is at random level. The noise set, which is sampled in proportion, compensates for most of the changes in the partition.

In practice this is good news: the method has no parameter that needs tuning with labels, as long as the noise points are kept. It is also a warning about how the method works on CIFAR-10. With half the budget going to the noise set and the other half spread over ten dense cores, the selection is not far from *stratified random sampling*. This explains why it behaves like random at 20–30%.

### 6.3 Method v2 and the k-means/GLOSH hybrid on CIFAR-10

**Table E5. Method v2 and the hybrid on CIFAR-10, ResNet-18 test accuracy (%), with the paired difference from random for each seed.** Random, k-means and HDBSCAN v1 rows are from the main grid (same seeds and training).

| Method | Budget | Accuracy | − random, per seed | Mean difference |
|---|---|---|---|---|
| k-means (k=100) | 10% | 82.88 ± 0.78 | −0.57 / +0.85 / +0.04 | +0.11 |
| | 20% | 86.77 ± 0.21 | −0.47 / −0.24 / +0.45 | −0.09 |
| | 30% | 89.90 ± 0.05 | −0.33 / −0.05 / −0.27 | −0.22 |
| HDBSCAN v1 | 10% | 83.34 ± 0.12 | +0.44 / +0.54 / +0.72 | +0.57 |
| | 20% | 87.13 ± 0.23 | +0.31 / +0.02 / +0.50 | +0.28 |
| | 30% | 90.06 ± 0.37 | +0.27 / −0.25 / −0.20 | −0.06 |
| HDBSCAN v2 (assign + trim) | 10% | 83.31 ± 0.20 | +0.45 / +0.57 / +0.59 | +0.54 |
| | 20% | 86.79 ± 0.29 | −0.12 / +0.03 / −0.10 | −0.06 |
| | 30% | 89.96 ± 0.48 | −0.04 / +0.29 / −0.72 | −0.16 |
| k-means + GLOSH trim | 10% | 83.02 ± 0.47 | +0.41 / +0.36 / −0.02 | +0.25 |
| | 20% | 86.59 ± 0.21 | −0.67 / −0.38 / +0.26 | −0.26 |
| | 30% | 89.44 ± 0.17 | −0.77 / −0.40 / −0.87 | −0.68 |

On balanced CIFAR-10, v2 is no better than v1: the same gain at 10%, and random level at 20–30%. The hybrid is the clearest case. It keeps the k-means partition and adds only the 10% GLOSH trim, and at 30% it is *below* random in all three seeds (−0.68 on average) and below plain k-means. Removing the 10% of the pool with the highest outlier scores therefore removes useful images. This is consistent with 6.2: on CIFAR-10, the images that a density model calls outliers are mostly hard but correct examples. ELFS reports that pruning the hardest examples helps at very high pruning rates (80–90%). Our budgets of 10–30% correspond to pruning rates of 70–90%, but our "hardness" is a geometric outlier score, not a training-dynamics score. The two are clearly not interchangeable.

### 6.4 Long-tailed pool (CIFAR-10-LT)

**Table E6. CIFAR-10-LT (imbalance 100, 12,406 images; balanced test set), ResNet-18 test accuracy (%), with the paired difference from random for each seed.** Full pool: 72.51 ± 0.29. All runs use 4,000 training steps.

| Method | Budget | Accuracy | − random, per seed | Mean difference |
|---|---|---|---|---|
| Random | 10% | 35.00 ± 2.24 | – | – |
| | 20% | 47.00 ± 1.40 | – | – |
| | 30% | 53.58 ± 0.53 | – | – |
| k-means (k=100) | 10% | 37.98 ± 0.73 | +0.61 / +2.48 / +5.85 | +2.98 |
| | 20% | 48.40 ± 1.53 | −1.88 / +3.11 / +2.95 | +1.39 |
| | 30% | 54.55 ± 0.40 | +1.88 / +0.22 / +0.82 | +0.97 |
| k-means, √-allocation | 10% | 38.45 ± 1.14 | +2.42 / +2.92 / +5.03 | +3.46 |
| | 20% | 46.75 ± 1.06 | −2.68 / −0.12 / +2.04 | −0.25 |
| | 30% | 54.29 ± 0.53 | +1.19 / −0.05 / +0.99 | +0.71 |
| k-Center greedy | 10% | 33.74 ± 0.73 | −2.82 / −1.72 / +0.78 | −1.25 |
| | 20% | 43.48 ± 1.16 | −3.97 / −4.26 / −2.34 | −3.52 |
| | 30% | 51.85 ± 1.42 | −0.35 / −1.17 / −3.67 | −1.73 |
| D²-lite | 10% | 33.59 ± 0.15 | −3.87 / −1.24 / +0.89 | −1.41 |
| | 20% | 43.98 ± 0.93 | −3.78 / −3.59 / −1.71 | −3.03 |
| | 30% | 52.11 ± 0.51 | −1.16 / −2.07 / −1.18 | −1.47 |
| k-means + GLOSH trim | 10% | 38.42 ± 1.07 | +1.01 / +4.74 / +4.52 | +3.42 |
| | 20% | 47.89 ± 1.15 | −1.42 / +2.67 / +1.41 | +0.89 |
| | 30% | 53.02 ± 0.96 | −0.77 / +0.19 / −1.09 | −0.56 |
| HDBSCAN v1 | 10% | 38.42 ± 0.89 | +1.82 / +3.88 / +4.56 | +3.42 |
| | 20% | **51.47 ± 0.73** | +3.46 / +5.18 / +4.75 | **+4.46** |
| | 30% | 57.34 ± 0.29 | +4.60 / +3.14 / +3.56 | +3.77 |
| HDBSCAN v2 (assign + trim) | 10% | **40.23 ± 0.93** | +3.77 / +4.48 / +7.46 | **+5.24** |
| | 20% | 51.19 ± 0.93 | +1.87 / +4.34 / +6.34 | +4.18 |
| | 30% | **59.01 ± 1.05** | +6.02 / +6.19 / +4.10 | **+5.44** |

![Figure E4](figures/fig_lt.png)

*Figure E4. CIFAR-10-LT. (a) Paired difference from random selection. (b) Per-class test accuracy at 30% budget; the number under each class is its size in the pool, black marks show the model trained on the full pool.*

**HDBSCAN helps where the data is imbalanced.** Both HDBSCAN variants beat random in all 18 paired comparisons (3 budgets × 3 seeds × 2 variants), by 3.4–5.4 points on average. If the methods were equal, the chance that one variant wins all 9 of its pairs would be $2^{-9} \approx 0.002$. The best variant at 30%, v2, reaches 59.0% against 53.6% for random and 54.6% for k-means, which closes 29% of the gap between random selection and the full pool. k-means gains about 3 points at 10% but only 1 point at 30%. The hybrid is not consistently better than k-means (better at 10%, worse at 20% and 30%) and falls below random at 30%. So the GLOSH scores are not the source of the gain.

**Partition or allocation rule?** HDBSCAN differs from the k-means baseline in two ways: the partition and the √-allocation. The control runs separate them. Giving k-means the same √-allocation changes little: +0.5 points at 10%, −1.7 at 20% and −0.3 at 30% against proportional k-means. With the rule held equal, HDBSCAN v1 is level with k-means at 10% (−0.04) and ahead by 4.7 points at 20% and 3.1 points at 30%, in all three seeds at both budgets. v2 is ahead by 1.8, 4.4 and 4.7 points, in all nine pairs. The rule alone therefore does not explain the gain; it needs the HDBSCAN partition. The reason is the granularity of the partition. With k = 100, a frequent class is spread over many clusters of similar size, so a rule based on cluster size cannot see that the class is frequent. HDBSCAN puts the cars into one cluster of 1,814 images and the horses into one of 83, and the square root then moves budget between them. This also limits the claim. We did not run HDBSCAN with proportional allocation on this pool, nor k-means with a small k, so we cannot say whether a coarse partition of another kind would work as well.

**The other baselines.** k-Center and D²-lite are below random at every budget on average (−1.3 to −3.5 points). k-Center does select more trucks and ships than random does, but it also spends budget on isolated images of frequent classes, as on balanced CIFAR-10.

**Mechanism: where the budget goes.** Table E7 shows how each method spends the budget across the classes. The labels are used here only for analysis.

**Table E7. CIFAR-10-LT at 30% budget: selected images per class (mean over seeds) and per-class test accuracy (%).**

| | plane | car | bird | cat | deer | dog | frog | horse | ship | truck |
|---|---|---|---|---|---|---|---|---|---|---|
| Images in the pool | 5000 | 2997 | 1796 | 1077 | 645 | 387 | 232 | 139 | 83 | 50 |
| Selected: random | 1527 | 876 | 533 | 326 | 201 | 113 | 67 | 43 | 23 | 14 |
| Selected: k-means | 1501 | 901 | 537 | 323 | 192 | 117 | 71 | 40 | 25 | 16 |
| Selected: k-means, √ | 1476 | 915 | 542 | 323 | 194 | 120 | 62 | 42 | 25 | 23 |
| Selected: HDBSCAN v1 | 1613 | 651 | 638 | 289 | 212 | 114 | 64 | 79 | 50 | 13 |
| Selected: HDBSCAN v2 | 1472 | 606 | 763 | 269 | 277 | 96 | 59 | 113 | 61 | 6 |
| Accuracy: full pool | 97.8 | 98.9 | 85.9 | 81.1 | 80.6 | 61.2 | 73.8 | 59.6 | 47.8 | 38.4 |
| Accuracy: random | 95.7 | 96.7 | 74.7 | 67.1 | 59.9 | 39.1 | 47.2 | 36.6 | 10.0 | 8.7 |
| Accuracy: k-means | 95.6 | 97.1 | 73.0 | 67.3 | 58.2 | 43.3 | 52.6 | 36.6 | 10.1 | 11.7 |
| Accuracy: k-means, √ | 95.3 | 96.7 | 75.0 | 66.6 | 59.5 | 40.6 | 44.4 | 34.8 | 12.4 | 17.6 |
| Accuracy: HDBSCAN v1 | 95.8 | 96.4 | 74.7 | 65.6 | 60.7 | 40.9 | 51.0 | 50.5 | 28.8 | 9.0 |
| Accuracy: HDBSCAN v2 | 95.2 | 96.0 | 79.5 | 66.2 | 67.7 | 40.7 | 47.9 | 58.8 | 35.4 | 2.9 |

k-means with proportional allocation reproduces the class distribution of the pool almost exactly, so it cannot correct the imbalance. HDBSCAN with √-allocation does change it. It takes about 270 images from the car class and gives them to bird, horse and ship. Horse and ship, two rare classes, receive 2–3 times as many images as under random selection. Their accuracy rises from 36.6% to 58.8% (horse) and from 10.0% to 35.4% (ship) with v2. The horse accuracy then nearly equals that of the model trained on the *full* pool (59.6%). These two classes form their own dense regions in DINOv2 space, so HDBSCAN finds them as separate clusters, and √-allocation gives them more than their proportional share. This is exactly the mechanism we hypothesised.

**Failure case: the rarest class.** The truck class, with only 50 images in the pool, is *not* protected. v2 selects 6 truck images (random: 14), and truck accuracy falls to 2.9%. The cluster membership shows why (`results/tables/classes_lt.md`). The class nearest to trucks in embedding space is the much larger car class (cosine similarity of the class centroids 0.61). Trucks form no cluster of their own: 92% of them are noise. When v2 joins noise points to clusters, 96% of the trucks go to the car cluster, whose share √-allocation shrinks, and the 10% trim removes 48% of them because of their high GLOSH scores. Dogs and frogs have no cluster of their own either. Almost all of them join the cat cluster, which explains why v2 selects fewer of them than random does. A density method can protect a rare mode only if the mode is dense enough to be found. A rare class that sits on the border of a frequent, similar class looks like a set of outliers and is lost. This is the same limitation that k-means has with small modes (Section 4), but now at a smaller scale.

**Worst-class accuracy** on CIFAR-10-LT is close to zero for every method at 10–20% (0.1–5.8%) and at most 12% at 30%, because 10–20% of 50 trucks or 83 ships is too few images to learn from. With such low values the worst-class metric cannot rank the methods. The per-class view in Table E7 is more informative.

**The linear probe gives a different ranking.** Table E9 reports the second trainer on the same subsets.

**Table E9. CIFAR-10-LT, linear probe on frozen DINOv2 features: test accuracy (%) and mean paired difference from random.** Full pool: 93.62 ± 0.04. Per-seed values are in `results/tables/lt.md`.

| Method | 10% | 20% | 30% |
|---|---|---|---|
| Random | 86.04 ± 0.75 | 90.60 ± 1.33 | 91.02 ± 1.41 |
| k-means (k=100) | 87.80 ± 1.22 (+1.76) | 89.54 ± 0.53 (−1.05) | 91.47 ± 0.77 (+0.45) |
| k-means, √-allocation | 89.43 ± 1.72 (+3.39) | 91.75 ± 0.72 (+1.15) | 91.77 ± 0.34 (+0.74) |
| k-Center greedy | **89.72 ± 0.63 (+3.68)** | **92.03 ± 0.54 (+1.44)** | **92.26 ± 0.32 (+1.24)** |
| D²-lite | 84.69 ± 0.18 (−1.35) | 90.48 ± 0.03 (−0.11) | 91.88 ± 0.12 (+0.85) |
| k-means + GLOSH trim | 85.94 ± 2.21 (−0.10) | 88.22 ± 1.58 (−2.38) | 90.35 ± 0.18 (−0.67) |
| HDBSCAN v1 | 88.18 ± 0.53 (+2.14) | 90.62 ± 1.42 (+0.03) | 90.06 ± 0.50 (−0.96) |
| HDBSCAN v2 | 84.41 ± 1.97 (−1.63) | 87.58 ± 3.31 (−3.01) | 90.24 ± 0.66 (−0.79) |

Here HDBSCAN v1 helps only at 10%, v2 is below random at every budget, and k-Center, which is among the worst methods for the ResNet, is the best one. This contradicts a general claim that density-aware selection is better on imbalanced data, so the cause matters. With frozen DINOv2 features, most classes are easy even from very few images: with random selection at 10%, frogs reach 87% from 23 images and horses 88% from 12. What is left to gain or lose is mostly the rarest class. Truck accuracy under the probe ranges from 9% (D²-lite, 2 trucks) to 70% (k-Center, 11 trucks) at 10%. Over the 24 runs at each budget, probe accuracy correlates with the number of selected trucks at r = 0.88 (10%), 0.74 (20%) and 0.65 (30%). HDBSCAN v2 selects about 2 trucks at 10%, as few as D²-lite, and the fewest of all methods at 20–30%, for the reason given above, and pays for it here. The ResNet trained from scratch cannot learn trucks from so few images under any method, so this weakness hardly shows there, while the extra horses, ships and birds do.

The two trainers therefore measure different things. If the model is trained from scratch, density-aware allocation gives the best result of the methods tested. If a strong pretrained encoder is available and only a classifier is trained on top, what counts is to include a few images of every rare class. k-Center or k-means with √-allocation is then the better choice, and HDBSCAN should not be used in its present form.

### 6.5 RQ3: representation

**Table E8. Effect of the representation at 20% budget, ResNet-18 test accuracy (%).** HDBSCAN fit time excludes the reduction step (PCA 1.5 s, UMAP about 150 s).

| Representation | k-means (k=100) | HDBSCAN | HDBSCAN − k-means | HDBSCAN worst class | Clusters | Noise | HDBSCAN fit (s) |
|---|---|---|---|---|---|---|---|
| DINOv2 + PCA-50 (main) | 86.77 ± 0.21 | 87.13 ± 0.23 | +0.36 | 75.5 | 10 | 54.5% | 54 |
| CLIP + PCA-50 | 87.03 ± 0.29 | 86.06 ± 0.28 | −0.97 | 74.5 | 5 | 52.9% | 34 |
| DINOv2 + UMAP-10 | 86.73 ± 0.13 | 85.52 ± 0.30 | −1.21 | 63.2 | 18 | 1.5% | 4 |

k-means is stable across representations (86.7–87.0%). HDBSCAN is not. In both alternative settings it loses about 1 point to k-means, and the diagnostics in Table E4 show why.

- *CLIP + PCA-50.* With `eom`, HDBSCAN finds only 5 clusters, and one of them holds about 19,000 images from several classes (purity 0.35). √-allocation gives this merged cluster much less than its proportional share, so the classes inside it are under-sampled. CLIP features, trained to match captions, separate the CIFAR classes less cleanly than DINOv2 features (k-means k = 10: ARI 0.64 vs 0.83).
- *DINOv2 + UMAP-10.* UMAP packs the data into dense regions, so almost nothing is noise (1.5%). This removes the noise set that, as 6.2 showed, carries the useful hard examples. At the same time, a cluster of 15,571 images (about three classes) survives, and √-allocation under-samples it again. The worst-class accuracy falls to 63.2%, 12 points below the PCA setting. UMAP is often recommended before HDBSCAN, but for selection it hurts here.

Both failures can be detected **without labels** before any training. The noise fraction and the share of the pool in the largest cluster are known as soon as HDBSCAN has run. A largest cluster with 30–45% of the pool, against an expected share of 10% for a ten-class dataset, signals that the hierarchy has merged modes and that √-allocation will under-sample them. In that case proportional allocation, or k-means, is the safer choice.

### 6.6 Cost

**Table E3. Selection cost on CIFAR-10 (50,000 images, PCA-50; NVIDIA L4 and 8 vCPUs).** "Fit" is done once per grid and reused for all budgets and seeds.

| Method | Fit (s) | Sampling (s) | One ResNet-18 run (s) |
|---|---|---|---|
| Random | 0 | < 0.01 | 275–289 |
| k-means (k=100) | 5.2 | 0.01 | 275–280 |
| k-Center greedy | – | 0.5–1.7 (GPU) | 275–280 |
| D²-lite | 5.6 | 0.06–0.16 | 275–280 |
| HDBSCAN | 54.0 | 0.01 | 275–280 |

![Figure E2](figures/fig_cost.png)

*Figure E2. Accuracy against selection time at 20% budget (log scale).*

HDBSCAN is the most expensive selector, 10 times slower than k-means. Its fit runs on 8 CPU cores, and its cost grows with dimension: the same algorithm takes 54 s on PCA-50, 34 s on CLIP PCA-50 and 4 s on UMAP-10. Measured against training, however, all the selectors are cheap. The HDBSCAN fit costs a fifth of one ResNet-18 run, and the fit is reused for every budget. ELFS, for comparison, needs deep clustering plus at least ten training runs on the pool before it can select (research report, Section 4.1). For a pool of millions of images, the CPU implementation would become the bottleneck, and a GPU implementation (for example RAPIDS cuML) or a smaller dimension would be needed. We did not test scaling beyond 50,000 images.

### 6.7 Discussion: why the modification works, when it does not, and when to use it

**Why it works on the long tail.** HDBSCAN finds clusters by density, not by count. A rare class that forms its own dense region becomes its own cluster, however small it is. √-allocation then gives it more than its proportional share. k-means with proportional allocation, by contrast, splits frequent classes into many clusters and gives each the same weight per image, so the selection keeps the imbalance of the pool. Changing k-means to √-allocation does not repair this, because the many small clusters hide which classes are frequent (Section 6.4). This is why HDBSCAN gains 3.4–5.4 points on CIFAR-10-LT and k-means gains 1–3 points when a ResNet is trained from scratch.

**Why it does not help on balanced CIFAR-10.** When all classes are equally large and compact, there is no rare mode to protect. Random sampling already gives every class its share. In this setting HDBSCAN is at best equal to random. The small gain at 10% probably comes from the noise set, which shifts the budget slightly towards the harder classes.

**Why the gain disappears with a linear probe.** On strong frozen features a few images per class are enough, so the number of images of the rarest class decides the result. HDBSCAN treats that class as noise and v2 trims it.

**What we got wrong.** We expected the GLOSH score to be useful for removing harmful outliers, as training-dynamics scores are in ELFS. In our experiment it was not. Trimming by GLOSH never helped on balanced data and hurt the hybrid at 30%. On CIFAR-10, high-GLOSH images are hard examples, not label noise, and the network needs them. We also expected stratified sampling by GLOSH to help, and it made no difference.

**When to use the method.** Our results suggest the following rules for label-free selection with foundation-model embeddings:

1. If the pool is known or suspected to be imbalanced and the model is trained from scratch, prefer density-aware allocation (HDBSCAN with √-allocation) to k-means or random. If only a classifier on frozen features is trained, prefer k-Center or k-means with √-allocation.
2. Always keep the HDBSCAN noise points, in at least their pool share. Never select only cluster cores.
3. Run HDBSCAN on PCA features, not UMAP features, and check the largest cluster's share of the pool before selecting. If one cluster holds far more than its expected share, fall back to proportional allocation or k-means.
4. Do not expect gains on balanced, well-separated data. There, random is a strong baseline and is free.

**Threats to validity.**

- *Three seeds.* Differences below about 0.5 points cannot be distinguished from noise. Our main claims rest on consistent signs across all seeds, not on means alone.
- *One long-tailed pool.* CIFAR-10-LT was built once (pool seed 0, imbalance 100). A different draw of the rare-class images, or a different imbalance ratio, could change the size of the gain. Rerunning the LT grid on a second pool would make the conclusion more secure.
- *Source of the long-tail gain.* The control runs show that √-allocation alone is not enough, but not whether density as such, or only a coarse partition, is needed (Section 6.4). They were designed after the first long-tail results were known.
- *Dependence on the trainer.* The long-tail gain holds for a ResNet-18 trained from scratch and not for a linear probe. Fine-tuning a pretrained model, the most common case in practice, was not tested.
- *One dataset and short training.* All runs use CIFAR-10 and 8,000 (LT: 4,000) training steps, shorter than in the literature (full-data accuracy 94.0% vs 95.5% in ELFS). Longer training could reduce the differences between subsets.
- *Simplified baselines.* D²-lite is a label-free, untuned version of D² Pruning, so it is a lower bound on what D² can do. ELFS was not reproduced because of its cost.
- *Causes of the 10% gain.* The class-membership analysis supports the explanation in 6.1, but we did not isolate the effect with a separate training run.

## 7. How to run

Tested on Linux with an NVIDIA L4 (and T4 for the smoke run).

```bash
# 0. environment (install PyTorch with CUDA first: https://pytorch.org/get-started/locally/)
pip install -r requirements.txt

# 1. embeddings (downloads CIFAR-10 and the encoder; cached in data/embeddings/)
python src/extract_embeddings.py --dataset cifar10 --model dinov2_s
python src/extract_embeddings.py --dataset cifar10 --model clip_b32      # RQ3 only

# 2. quick end-to-end check: all methods at 10%, 300 training steps (a few minutes)
python src/run_grid.py --config configs/smoke.yaml
python src/summarize.py --name smoke

# 3. main comparison (48 ResNet runs, about 4 h on an L4) and ablation (about 3 h)
python src/run_grid.py --config configs/main.yaml
python src/run_grid.py --config configs/ablation.yaml
python src/summarize.py --name main
python src/summarize.py --name ablation

# 3b. method v2 / hybrid, long-tailed pool, representation (about 1.5 + 2 + 1 h)
for g in improve lt repr_clip repr_umap; do
    python src/run_grid.py --config configs/$g.yaml && python src/summarize.py --name $g
done

# 3c. control runs for the long-tailed pool (27 ResNet runs, about 1 h)
python src/run_grid.py --config configs/lt_extra.yaml && python src/summarize.py --name lt_extra

# 4. clustering diagnostics (CPU) and all tables and figures
python src/cluster_diagnostics.py
python src/class_diagnostics.py --pool full
python src/class_diagnostics.py --pool lt
python src/make_figures.py
```

Finished runs are appended to `results/<grid>/runs_shard*.jsonl` and skipped on restart, so an interrupted grid resumes with the same command. For long runs on a remote machine, start the grid detached from the terminal (for example `nohup setsid python src/run_grid.py ... &`): our first launch was lost when the remote studio stopped. One process per GPU is enough: a single run already keeps the L4 above 90% busy, and two parallel runs were slower in total than two sequential ones (636 s each vs 280 s).

## 8. Use of large language models

An LLM assistant (Claude Code, Anthropic, models `claude-opus-5-5` and, from 2026-12-25, `claude-opus-5-6`) was used to scaffold the repository, write the experiment code, run the grids on the remote GPU, produce the tables and figures (`src/make_figures.py`), and draft this report, including the analysis of the results in Section 6. Every use is logged with dates and files in `docs/llm_usage.md`. The LLM is not part of the experimental method: no model output is used for selection, training or evaluation. All numbers in this report come from the run logs in `results/`.

**How the code and the numbers were checked.** (1) Unit checks on synthetic blobs: every selector returns exactly the requested number of unique indices, and HDBSCAN recovers the three planted clusters. (2) An end-to-end smoke run of all methods before the main grids. (3) After the selector was extended for method v2, the old and the new code gave identical selections on all ablation settings, and two HDBSCAN fits on the same features gave identical labels. (4) The mean accuracies in the tables were recomputed from the raw logs, independently of the table script. These checks were carried out with the LLM assistant and are recorded in the usage log.
