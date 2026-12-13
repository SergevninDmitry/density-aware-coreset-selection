# Experiment Report: Density-Aware Label-Free Coreset Selection with HDBSCAN

*Practical experiment, Frontiers in Big Data Computing, Harbin Institute of Technology, Autumn 2026*

Code: this repository (`src/`, `configs/`). Raw results: `results/<grid>/runs_shard*.jsonl`; tables: `results/tables/`; figures: `report/figures/`.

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

- **PCA-50: pure cores plus a large noise set.** For `min_cluster_size` between 25 and 100, HDBSCAN keeps 10–19 clusters that are almost pure (purity 0.83–0.999 against the true classes) and labels 54–78% of the pool as noise. It finds the dense core of each class and gives up on everything between the cores. At `min_cluster_size` = 200 the hierarchy collapses: 4 clusters, one of them holding 21,582 points from several classes (purity 0.31). Each fit takes about 57 s on 8 CPU cores.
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
- *Ablation grid* (`configs/ablation.yaml`): variants of our method at the 20% budget, 3 seeds each. One factor changes at a time from the default (√-allocation, GLOSH-stratified, noise in proportion, `min_cluster_size` 50, `eom`).
- *Representation grid* (RQ3): k-means and HDBSCAN at 20% with CLIP instead of DINOv2, and with UMAP-10 instead of PCA-50.

**Seeds.** Seed $s$ fixes the sampling generator (seeded with $[s, 1000 \cdot \text{budget}]$) and the training (initialisation, batch order, augmentation). Clusterings are fitted once with a fixed seed, so seed-to-seed variation reflects sampling and training noise, not different clusterings.

**Metrics.**
- *Quality:* test accuracy (mean ± standard deviation over 3 seeds); worst-class accuracy; difference from random at the same budget and seed (paired).
- *Cost:* wall-clock time of fitting (clustering, kNN graph) and of sampling; training time.
- *Diagnostics (labels used only for analysis):* class balance of the subset (normalised class entropy, size of the smallest class); coverage (mean distance from each pool point to its nearest selected point in feature space); for clusterings, the number of clusters, the noise fraction, and ARI / NMI / purity against the true classes.

**Fairness checklist.** Same embeddings, features, test set, training script and step budget for every method; seeds fixed and logged; every selected subset saved (`results/<grid>/selections/*.npy`) so any run can be retrained; hardware and library versions recorded above; negative results reported as they are.

## 6. Results and analysis

> TODO: fill in when the grids finish. Planned content:
> - Table E1 (`results/tables/main.md`): accuracy of every method at 10/20/30%, ResNet and linear probe. Figure E1 (`fig_acc_vs_budget.png`): accuracy vs budget and paired difference from random.
> - RQ1 discussion: does HDBSCAN beat random and k-means? Where does it lose? Worst-class accuracy and class balance.
> - Table E2 / Figure E3 (`ablation.md`, `fig_ablation.png`): allocation, within-cluster sampling, noise share, `min_cluster_size`, `eom` vs `leaf`. RQ2 discussion.
> - Table E3 / Figure E2 (`cost.md`, `fig_cost.png`): selection cost vs accuracy.
> - Table E4 (`clusters.md`): clusterings of the pool (clusters, noise, ARI/NMI) for PCA vs UMAP, DINOv2 vs CLIP; RQ3 discussion.
> - Why the modification works or does not; costs and trade-offs; when it is applicable.

Results available so far (random baseline, 3 seeds): 82.77 ± 0.23% at 10%, 86.86 ± 0.27% at 20%, about 90.1% at 30%, against 93.98 ± 0.12% for the full data. The linear probe reaches 96.5% with 10% of the data against 97.6% with all of it, so it barely separates subsets; the ResNet trained from scratch is the main metric.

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

# 4. clustering diagnostics (CPU) and all tables and figures
python src/cluster_diagnostics.py
python src/make_figures.py
```

Finished runs are appended to `results/<grid>/runs_shard*.jsonl` and skipped on restart, so an interrupted grid resumes with the same command. For long runs on a remote machine, start the grid detached from the terminal (for example `nohup setsid python src/run_grid.py ... &`): our first launch was lost when the remote studio stopped. One process per GPU is enough: a single run already keeps the L4 above 90% busy, and two parallel runs were slower in total than two sequential ones (636 s each vs 280 s).

## 8. Use of large language models

An LLM assistant (Claude Code, Anthropic, model `claude-opus-5-5`) was used to scaffold the repository, write the experiment code, run the grids on the remote GPU, and draft parts of this report. Every use is logged with dates and files in `docs/llm_usage.md`. The LLM is not part of the experimental method: no model output is used for selection, training or evaluation. All numbers in this report come from the run logs in `results/`.

> TODO (by me): describe how I verified the code (unit checks on synthetic blobs, smoke run, reading every selector) and which parts I changed myself.
