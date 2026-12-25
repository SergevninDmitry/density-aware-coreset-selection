# Label-Free Data Selection and Coreset Extraction for AI-Ready Data: Methods, Trade-offs and a Density-Aware Perspective

*Research report, Frontiers in Big Data Computing, Harbin Institute of Technology, Autumn 2026*

<!-- MAIN TEXT START (word count runs from here to the end marker) -->

## 1. Introduction: Background and Problem Definition

### 1.1 Background: data is now the expensive part

For most of the last decade, progress in deep learning followed a simple recipe: more parameters, more compute and, above all, more data. Empirical scaling laws describe this recipe: test loss falls as a power law of dataset size (Kaplan et al., 2020). A power law is a slow return. Each further reduction of the error needs a multiplicatively larger dataset, so the cost of data grows much faster than the benefit. Sorscher et al. (2022) showed that this is not a law of nature but a property of *random* data collection. With a good pruning metric, which decides which samples to keep, the error can fall faster than a power law in the number of kept samples. In other words, choosing data well can partly replace collecting more of it.

This matters for two different costs. The first is *training compute*. Large web-scale corpora contain many near-duplicates and low-value samples, and every extra pass over them costs GPU hours and energy. Removing half of a web image–text corpus by semantic deduplication costs little accuracy (Abbas et al., 2023), and filtering the 12.8-million-sample DataComp pool changes which CLIP model one obtains (Gadre et al., 2023). The second cost is *human annotation*, and here selection is even more valuable. In many domains, unlabelled data is cheap to collect but labels are not. A chest X-ray needs a radiologist, a wafer image needs a process engineer, and a preference judgement for model alignment needs a trained rater. In such domains, the label budget, not the amount of raw data, limits the model.

The course frames this as the problem of *AI-ready data*: turning raw, heterogeneous collections into training sets whose size, quality and composition fit the model and the budget. Coreset selection is one of the core operators of such a pipeline. It decides, before any label is bought, which records enter the training set.

### 1.2 Application need and problem definition

Consider an industrial inspection line or a hospital archive. Hundreds of thousands of images accumulate without labels. The team can afford to label a few percent of them once, then train a model. Which images should be labelled? Labelling a random sample is the default, but it spends most of the budget on the most common, easiest cases, while rare defect types or rare pathologies get only a handful of examples or none. Labelling everything is unaffordable. Selecting by model uncertainty requires a model, which in turn requires labels.

This is the **label-free, one-shot coreset selection** problem, defined formally in Section 2.1. Given an unlabelled pool and a budget of $k$ samples, choose a subset that will be labelled once and used to train a model from scratch, so that the model performs as close as possible to one trained on the fully labelled pool. Three requirements follow from the application:

1. **No labels** may be used during selection.
2. **Low cost per sample**: the operator must scale to large pools and ideally be cheap enough to re-run when new data arrives.
3. **Robustness to the structure of real data**: imbalanced classes, rare modes and outliers are the rule rather than the exception.

Pretrained foundation models make the first two requirements achievable. A frozen encoder such as DINOv2 (Oquab et al., 2024) maps every image to an embedding in a single forward pass, and in that space semantically similar images lie close together. All recent label-free methods work in such a space. They differ in how they read its geometry, and this is where the third requirement becomes difficult.

### 1.3 Research questions and contributions

This report asks three questions:

- **Q1.** What families of methods exist for label-free data selection, and how do they differ in the signal they use, their computational cost and their conditions of applicability?
- **Q2.** What are the limitations of the two most representative recent methods, D² Pruning (ICLR 2024) and ELFS (ICLR 2025), and what assumptions about the embedding space cause them?
- **Q3.** Can a density-aware reading of the embedding space, based on HDBSCAN clustering (Campello et al., 2013), remove one of these assumptions at low cost, and under which data conditions does it help?

The contributions are as follows. Chapter 2 organises the literature into a taxonomy by selection signal and cost, covering both image coreset selection and data selection for large language models. Chapter 3 analyses D² Pruning and ELFS in depth, using the same five aspects for each: method, cost, experimental setting, findings and applicability. It shows that label-free D² reduces to ranking by a fixed-bandwidth density estimate. Chapter 4 compares the methods side by side and argues that every one of them relies on a single structural assumption about the embedding space. Chapter 5 presents our own experiment, in which a density-aware HDBSCAN selector is compared with random, k-means, k-Center and D²-style selection on CIFAR-10 and on a long-tailed variant of it. It also discusses limitations and open questions. Chapter 6 concludes.

The main experimental finding is conditional. On balanced CIFAR-10, the density-aware selector is at best equal to random selection, but on a long-tailed pool it beats random by 4–5 points and k-means by 2–4.5 points when a ResNet is trained from scratch, because it allocates more of the budget to rare classes that form their own dense regions. The experiment also shows that the points HDBSCAN labels as noise are hard but useful examples: dropping them costs 5–7 points. The advantage on the long tail does not carry over to a linear classifier on frozen features, and we analyse why.

Figure 1 summarises the label-free selection pipeline that is used throughout the report and in the experiment. Images are embedded by a frozen encoder, a selector chooses a subset without labels, only that subset is annotated, and a model is trained on it from scratch.

![Figure 1](figures/fig1_pipeline.png)

*Figure 1 (own drawing): the label-free selection pipeline (top) and the density-aware selector studied in Chapter 5 (bottom).*

## 2. Technical Framework and Representative Methods

### 2.1 Coreset selection as a data-management operator

Coreset selection (also called data pruning) takes a large training pool and returns a small subset. A model trained on the subset should perform close to a model trained on the whole pool. Formally, given a pool $D = \{x_1, \dots, x_N\}$ and a budget $k \le N$, we look for

$$S^* = \arg\min_{S \subset D,\ |S| = k} \ \mathbb{E}_{(x,y)\sim P}\big[\ell(x, y; h_S)\big],$$

where $h_S$ is the model trained on $S$ and $P$ is the test distribution. Two practical settings exist. In the *supervised* setting, every sample in $D$ already has a label, and the aim is to save training compute. In the *label-free* setting, labels do not exist yet. The subset is chosen first and only the chosen samples are sent to annotators, so the aim is to save labelling cost. This report focuses on the label-free setting, because it is the one that matters when labels are expensive: medical images that need a radiologist, defect images that need a process engineer, or preference data that needs a trained rater.

From a big-data point of view, coreset selection is a one-shot operator that sits in the data pipeline before training. It is a form of data governance: it decides which records become "AI-ready" and which are left out. Three properties of this operator matter as much as the accuracy of the final model:

1. **Cost per sample.** The operator must touch all $N$ samples at least once. A method that is linear in $N$ with a small constant (one forward pass of an encoder) scales to billions of samples. A method that needs several training runs over the full pool does not.
2. **What signal it needs.** Some methods need labels, some need a trained model, and some need only a pretrained encoder.
3. **Hyperparameters and their tuning cost.** A method whose best setting must be found by training many models on many candidate subsets is much more expensive than its selection step suggests.

These three axes, together with accuracy, are used to compare methods in Chapter 4.

### 2.2 A taxonomy of selection signals

The literature can be organised by the signal a method uses to score or group samples. Table 1 summarises the families; Figure 2 shows the same taxonomy as a diagram.

**Table 1. Families of coreset and data-selection methods, grouped by the signal they use.** "Labels" means ground-truth labels of the whole pool; "training" means at least one model must be trained on the pool before selection.

| Family | Signal | Labels? | Training? | Representative methods |
|---|---|---|---|---|
| Random | none | no | no | uniform sampling |
| Geometry / coverage | distances in an embedding space | no | no | k-Center greedy (Sener & Savarese, 2018); prototypicality (Sorscher et al., 2022); FreeSel (Xie et al., 2023); SemDeDup (Abbas et al., 2023); ZCore (Griffin et al., 2026) |
| Class-wise geometry | distances or topology inside each class | yes | feature extractor, or none | Moderate coreset (Xia et al., 2023); TopoPrune (Roy et al., 2026) |
| Difficulty / training dynamics | loss, forgetting, AUM, EL2N | yes | yes | Forgetting (Toneva et al., 2019); EL2N (Paul et al., 2021); AUM (Pleiss et al., 2020) |
| Difficulty + coverage | difficulty scores plus a sampling rule that spreads the budget | yes, or pseudo-labels | yes | CCS (Zheng et al., 2023); **D² Pruning** (Maharana et al., 2024); **ELFS** (Zheng et al., 2025) |
| Gradient / influence | similarity of per-sample gradients to a target | target set | yes (warm-up) | LESS (Xia et al., 2024) |
| Learned quality scorers (LLM data) | scores from a trained scorer model, plus a diversity filter | no | scorer training | DEITA (Liu et al., 2024) |
| Cluster-based reweighting | cluster membership, cluster weights updated during training | no | yes | Diversify and Conquer (Yu et al., 2025) |

![Figure 2](figures/fig2_taxonomy.png)

*Figure 2 (own drawing): the same families arranged by the training (columns) and the labels (rows) they need before selection. The position inside a cell has no meaning.*

**Random sampling** is the reference point for every other family. It is unbiased, has zero cost, and, as Chapter 3 shows, it is surprisingly hard to beat when most of the data is removed.

**Geometry-based methods** work in the embedding space of some model. Greedy k-Center picks the point that is farthest from everything selected so far, so it maximises coverage in the worst case. Prototypicality (Sorscher et al., 2022) runs k-means on self-supervised embeddings and treats the distance from a sample to its cluster centre as its difficulty. These methods need no labels and no training on the pool, which makes them cheap. Close relatives work inside each class and therefore need labels: Moderate coreset, for example, keeps samples at a median distance from their class centre. Their weakness is that distance in the embedding space is only a rough proxy for how useful a sample is to the model being trained. Greedy k-Center, for example, is attracted to isolated points, which are often atypical or corrupted images.

Two papers from 2026 continue this line. ZCore (Griffin et al., 2026) scores unlabelled images in many random low-dimensional subspaces of foundation-model embeddings. An image gains score when it covers a region of a subspace and loses score when its neighbours already do. It rewards samples in sparse regions, as k-Center does, but adds a redundancy penalty, and with 10% of ImageNet it reports 53.99% accuracy without labels or training. TopoPrune (Roy et al., 2026) argues that distances in an embedding space are unstable across encoders and under feature noise. It first builds a manifold embedding, then ranks samples by persistent homology, a multi-scale description of shape. It needs class labels in its standard form, but its motivation is close to ours: a single distance scale is a poor summary of the structure of the data. HDBSCAN and persistent homology both track how clusters appear and merge as the scale changes.

**Difficulty scores from training dynamics** record how a model behaves on each sample during training. The forgetting score counts how often a sample goes from correctly to incorrectly classified. EL2N measures the error norm early in training. AUM (area under the margin) averages, over epochs, the gap between the logit of the true class and the largest other logit. These scores are informative, but selecting only the hardest samples fails badly at high pruning rates: at 90% pruning on CIFAR-10, an EL2N-only coreset reaches about 30% accuracy against 79% for random (Maharana et al., 2024, Table 1). The reason is that the hardest samples include label noise and ambiguous images, and a small coreset made only of them does not cover the dense, typical regions of the data.

**Difficulty plus coverage** is the family that fixes this. Coverage-centric coreset selection (CCS) first removes a fraction $\beta$ of the hardest samples and then samples evenly across bins of the difficulty score. D² Pruning (Section 3.1) spreads the budget over a nearest-neighbour graph instead of over score bins. ELFS (Section 3.2) keeps the CCS-style logic but removes the need for labels by computing the scores with pseudo-labels.

**Gradient- and influence-based methods** such as LESS score training samples by how similar their gradients are to the gradients of a small target set. LESS reports that training on 5% of the instruction data chosen this way often beats training on the full set. The price is a warm-up training run and per-sample gradient features, which are far more expensive to compute and store than embeddings.

**Beyond images.** The same trade-offs appear in the database community. Hadar et al. (2025) build coresets of *tabular* data for gradient-boosted trees from "datamaps", which record training dynamics, and compute them within minutes. The survey of Moser et al. (2025) organises the whole field into training-free, training-oriented and label-free approaches, a division that agrees with the two axes of Figure 2. It names robustness, outlier filtering and the adaptation to foundation models as open challenges.

**Class imbalance** has only recently become a topic of its own. Tsai et al. (2025) show, on network-intrusion and medical data, that class-agnostic selection over-represents easy majority classes and neglects rare, informative ones. Their remedy is to select in proportion to the class sizes. Zhang et al. (2025) go further and give each class a budget that depends on its difficulty. Both need class labels to define the groups. In the label-free setting the groups themselves must be discovered, and this is the gap that our experiment examines.

### 2.3 The same ideas in large-model data selection

The same families reappear in data selection for large language models, which shows that the problem is not specific to image classification. DEITA (Liu et al., 2024) scores instruction–response pairs for complexity and quality with trained scorer models. It then adds a sample only if it is not too close, in embedding space, to samples already chosen. With about 6,000 selected examples, it matches alignment models trained on more than ten times as much data. This is the "difficulty plus coverage" pattern again: a quality score decides the order, and an embedding-distance filter enforces diversity.

Diversify and Conquer (Yu et al., 2025) goes further in the geometric direction. It clusters instruction data with k-means on embeddings, and its first finding is that "cluster, then sample at random inside each cluster" already competes with much more expensive selectors. It reports about 7% over random selection and 3.8% over prior state-of-the-art sampling methods. This result motivates the k-means baseline in our own experiment: if clustering plus random sampling is that strong, any new method has to beat it, not only plain random sampling.

### 2.4 The common backbone: frozen foundation-model embeddings

Almost every label-free method above relies on the embedding space of a pretrained encoder: SwAV (Caron et al., 2020) in prototypicality and label-free D², DINO (Caron et al., 2021) in ELFS, CLIP (Radford et al., 2021) in DataComp filtering. Since 2023 the quality of these spaces has risen sharply. Self-supervised ViTs such as DINOv2 produce features in which a linear classifier reaches high accuracy without fine-tuning (in our own runs, a linear probe on frozen DINOv2-S features gives 97.6% on CIFAR-10). This has two consequences for coreset selection.

First, the embedding becomes the main source of information, and the selection algorithm becomes a question of how to read the geometry of that space: how to find its clusters, its dense cores and its sparse fringes. Second, the cost structure becomes favourable for big-data settings. Computing embeddings is one forward pass per sample and is embarrassingly parallel. Everything after that works on vectors of a few hundred dimensions, where tools from the vector-database world apply directly: approximate nearest-neighbour indexes such as FAISS (Johnson et al., 2021), GPU k-means, and density-based clustering (Campello et al., 2013; McInnes et al., 2017). The rest of this report asks how much of the gap to supervised selection can be closed in that space alone, and at what cost.

## 3. In-Depth Analysis of Representative Papers

Two papers are analysed in detail: D² Pruning (ICLR 2024) and ELFS (ICLR 2025). They represent the two main ways to make label-free selection better than geometry alone. D² propagates scores over a neighbourhood graph. ELFS manufactures training-dynamics scores with pseudo-labels. Each analysis covers the same five aspects: core method, computational cost, experimental setting, main findings, and conditions of applicability. ELFS builds on and compares against D², so D² is presented first.

### 3.1 D² Pruning: message passing for diversity and difficulty

**Core method.** Maharana, Yadav and Bansal (2024) start from an observation about the two dominant approaches. Selecting for diversity alone (for example k-Center) gives a coreset that covers the space but is dominated by easy samples, because most of the data lies in dense, easy regions. Selecting by difficulty alone drops the easy samples that a model still needs in order to learn the basic shape of each class. D² Pruning combines both signals on a graph (Figure 3).

1. *Graph initialisation.* Each sample is a node. Its feature is a difficulty score $x_i$ (forgetting for CIFAR, AUM for ImageNet). Each node is connected to its $k$ nearest neighbours in the embedding space, with edge weight $e_{ij} = \exp(-\gamma_f\, d(i,j)^2)$, where $d$ is the Euclidean distance.
2. *Forward message passing.* One round of propagation updates every score with its neighbours' scores: $x_i \leftarrow x_i + \sum_{j \in N(i)} e_{ij}\, x_j$. A sample now scores high if it is hard itself or sits in a neighbourhood of hard or numerous samples.
3. *Selection by reverse message passing.* The highest-scoring node $s_k$ is selected. Each of its neighbours is then penalised, $x_j \leftarrow x_j - \exp(-\gamma_r\, d(k,j)^2)\, x_k$, so the next pick tends to come from a different region. This repeats until the budget is filled.

The two hyperparameters $k$ and $\gamma_r$ control the balance. A small $k$ and a large $\gamma_r$ (weak penalties) keep the coreset close to "hardest first". A large $k$ and a small $\gamma_r$ spread the budget widely over the graph.

![Figure 3](figures/fig3_d2.png)

*Figure 3 (own computation on a toy 2-D pool, after the idea of Maharana et al., 2024, Fig. 1): graph initialisation, forward message passing, and selection with reverse message passing.*

**Computational cost.** The expensive part is the k-NN graph. The authors compute it with PyTorch on one A100 GPU in under 2 minutes for CIFAR-10/100 and about 12 minutes for ImageNet-1K. For the 12.8 million image–text pairs of DataComp-small they use a CPU FAISS index, which takes about 55 minutes with 8 workers. The selection loop is linear in $N$ in their optimised implementation and takes under 5 minutes on DataComp. For the supervised variant, however, these numbers hide the main cost: the difficulty scores come from a model trained on the full labelled dataset, and the best $(k, \gamma_r)$ is chosen by a sweep over $k \in \{1, 5, 10, 15\}$ and $\gamma_r \in \{0, 0.1, \dots, 1.0\}$. Each point of that sweep means training a model on a candidate coreset.

**Experimental setting.** Vision: CIFAR-10 and CIFAR-100 with ResNet-18, and ImageNet-1K with ResNet-34, at pruning rates from 30% to 90%. NLP: ANLI and a 2,000-review subset of IMDb, fine-tuning RoBERTa. Large-scale filtering: DataComp-small, using the CLIP score as the "difficulty" and CLIP embeddings for the graph. Baselines are the standard supervised scores (entropy, forgetting, EL2N, AUM), Moderate coreset, CCS, CCS + k-Center and BADGE.

**Main findings.**
- In the supervised setting, D² gives the best accuracy at low and medium pruning rates on all three vision datasets. On CIFAR-10 it reaches 95.7 / 94.9 / 93.3 / 91.4 / 87.1% at 30 / 50 / 70 / 80 / 90% pruning, against 94.3 / 93.4 / 90.9 / 88.0 / 79.0% for random. At 90% pruning CCS is about equal or better: 57.3 vs 56.9% on CIFAR-100, and 57.3 vs 55.6% on ImageNet-1K.
- On NLP data the gains are large where the data is redundant: on IMDb at 90% pruning, D² reaches 90.3% against 81.3% for random. On ANLI, which was built adversarially and is therefore less redundant, all methods are close.
- On DataComp, D² with image and text embeddings improves the average zero-shot score over plain CLIP-score filtering (17.0 vs 16.0 in the authors' reproduction), mostly through VTAB (+1.2 points). It reduces redundancy that score-only filtering ignores.
- The self-supervised variant (SwAV embeddings, uniform initial scores) improves on CCS over prototypicality scores by about 3 points at 80% pruning on ImageNet-1K, and on plain prototypicality by about 1 and 5 points at 30% and 50% pruning, but, as the authors state, it still "falls short of random pruning".

**Conditions of applicability and assessment.** D² is a strong choice when good difficulty scores exist, either from labels or from a proxy such as the CLIP score, and when the k-NN graph fits in memory. Its label-free form is weak, and the reason is instructive. With uniform initial scores, the forward pass gives $x_i = 1 + \sum_j e_{ij}$, which is a kernel density estimate. The method then ranks samples by *local density* and uses the reverse pass to stop it from taking too many neighbours. This is exactly the setting in which ELFS later reports label-free D² *below* random on CIFAR-10 at 90% pruning (71.4% vs 79.0%; Zheng et al., 2025, Table 1). A density estimate from a fixed $k$ and a single bandwidth $\gamma$ does not separate a dense cluster core from a dense but uninformative region, and it does not adapt to clusters of different scale. This is the gap that our density-aware method, which uses HDBSCAN's variable-density cluster hierarchy, tries to address (Chapter 5).

### 3.2 ELFS: label-free coreset selection with proxy training dynamics

**Core method.** Zheng, Tsai et al. (2025) argue that geometry-based label-free methods lose to supervised ones because their difficulty scores are poor, and that training dynamics give better scores. Since training dynamics need labels, ELFS creates labels (Figure 4):

1. *Pseudo-labels by deep clustering.* Images are embedded with a pretrained encoder (SwAV or DINO). The 50 nearest neighbours of each sample are computed (cosine distance). TEMI (Adaloglou et al., 2023), a deep clustering method, trains an ensemble of 50 clustering heads for 200 epochs to assign each sample one of $C$ pseudo-classes. The number of classes $C$ is assumed known.
2. *Proxy training dynamics.* A ResNet is trained on the pseudo-labelled pool, and the AUM of every sample is recorded. Forgetting or EL2N work about equally well.
3. *Double-end pruning.* Pseudo-labels are noisy, and the authors show this shifts the score distribution: with pseudo-label scores, CCS selects too many easy samples compared with CCS on true labels. ELFS therefore first removes the $\beta$ hardest samples and then removes the easiest ones until the budget is met.
4. *Label-free choice of $\beta$.* The pseudo-labelled pool is split 90/10. Candidate coresets for each $\beta$ are trained on pseudo-labels and evaluated on the pseudo-labelled validation split. The best $\beta$ is then used on the full pool.

![Figure 4](figures/fig4_elfs.png)

*Figure 4 (redrawn after Zheng et al., 2025, Fig. 2): encoder → k-NN → deep clustering → proxy training → AUM scores → double-end pruning → annotation.*

**Computational cost.** ELFS is much more expensive than any geometry-based method, and the cost lies outside the selection step itself. It requires (a) deep clustering, 200 epochs of training 50 heads on the embeddings; (b) at least one full training run of a ResNet on the whole pseudo-labelled pool to record AUM; and (c) a grid search over $\beta$, where each candidate needs another training run. The authors report that the $\beta$ search for a single pruning rate on ImageNet-1K takes about 17 hours on four A6000 GPUs. Their argument is that this cost is small compared with the cost of human annotation. That is true when annotation is the bottleneck. It is not true when selection must be repeated often, for example on a stream of new data, or when the pool is much larger than ImageNet.

**Experimental setting.** CIFAR-10, CIFAR-100 and STL-10 with ResNet-18, and ImageNet-1K with ResNet-34. Every coreset is trained from scratch with a fixed number of iterations (40,000 at batch size 256 for CIFAR, about 205 full-data epochs), following CCS and D². Pruning rates are 30, 50, 70, 80 and 90%. Baselines are random, prototypicality, label-free D², FreeSel and the active-learning method BADGE (Ash et al., 2020), each evaluated with the same encoder as in its original paper.

**Main findings.**
- ELFS is the first label-free method reported to beat random at every pruning rate. With DINO on CIFAR-10 it reaches 95.5 / 95.2 / 93.2 / 90.7 / 87.3% at 30–90% pruning, close to the best supervised results (95.7 / 94.9 / 93.3 / 91.4 / 87.1%). The largest gains over random are at 90% pruning: +8.3 points on CIFAR-10 and +10.1 points on CIFAR-100 (54.9 vs 44.8%).
- The method tolerates noisy pseudo-labels. DINO pseudo-labels are 92.5% accurate on CIFAR-10 but only 66.3% on CIFAR-100 and 58.8% on ImageNet-1K, and ELFS still beats all label-free baselines.
- The clustering method matters at the extremes. With k-means pseudo-labels instead of TEMI, ELFS on CIFAR-100 at 90% pruning drops from 54.9% to 29.0%, far below random.
- The sampling rule matters more than the score. On CIFAR-100 with the same pseudo-label AUM, double-end pruning beats CCS (54.9 vs 51.8% at 90% pruning) and beats D²-style sampling by a wide margin (27.7%). Changing AUM to forgetting or EL2N changes results by less than about one point in most cells.
- The $\beta$ chosen on pseudo-labels matches the $\beta$ chosen with true labels at four of five pruning rates on CIFAR-100, and costs 0.1 points at the fifth.

**Conditions of applicability and assessment.** ELFS fits the scenario in its title: a one-off selection for annotation, where the number of classes is known, the encoder clusters the data well, and some GPU days are cheap compared with the labelling budget. Three conditions limit it. First, it inherits the assumption of $C$ balanced, class-like clusters from deep clustering. Data with a long tail, unknown $C$ or many outliers (common in industrial and medical data) breaks that assumption, and the k-means ablation shows how fast quality falls when the clusters are wrong. Second, its cost is dominated by repeated model training, so it scales poorly to very large or streaming pools. Third, its improvement over CCS comes from a single scalar $\beta$ that removes the hardest examples. In other words, a large part of the gain comes from deciding *which regions to leave out*. An explicit density model of the embedding space could take that decision directly, without proxy training. This observation is the starting point of the method tested in our experiment.

## 4. Comparative Analysis

Table 2 places the two analysed papers next to the two simplest label-free strategies and the density-based method tested in our experiment. The rows are compared on the axes introduced in Section 2.1: what signal each method uses, what it costs, how it is tuned, and where it breaks.

**Table 2. Comparison of label-free selection strategies.** Costs for D² and ELFS are those reported in the papers; costs for the last three rows are our own measurements on CIFAR-10 (50,000 DINOv2 embeddings, PCA to 50 dimensions, 8 CPU cores and one NVIDIA L4).

| | k-means, cluster-then-sample | D² Pruning, label-free | ELFS | HDBSCAN density-aware (ours) |
|---|---|---|---|---|
| Core idea | split the space into $k$ clusters, sample each in proportion to its size | rank points by kNN-kernel density, spread picks by reverse message passing | create pseudo-labels, compute training-dynamics difficulty, prune both ends | find variable-density clusters and outliers; allocate budget by cluster and outlier status |
| Signal | embedding geometry | embedding geometry (uniform initial scores) | geometry → pseudo-labels → proxy model's AUM | embedding geometry (density hierarchy, GLOSH) |
| Needs number of classes? | no ($k$ is a free parameter) | no | yes ($C$) | no |
| Training before selection | none | none | deep clustering (200 epochs, 50 heads) + full proxy training + one training run per $\beta$ candidate | none |
| Selection cost | about 5 s ($k$ = 100) | under 2 min for kNN on CIFAR (A100) | about 17 h on 4 × A6000 for the $\beta$ search of one pruning rate on ImageNet-1K | about 57 s on PCA-50; about 2 s on UMAP-10 (+150 s for UMAP) |
| Hyperparameters | $k$ | $k$, $\gamma_f$, $\gamma_r$ (swept with labels in the paper) | $\beta$ (searched on pseudo-labels), clustering settings | `min_cluster_size`, allocation rule, noise share |
| Reported strength | competitive with costly selectors for LLM instruction data | strong with supervised scores at 30–70% pruning | beats random at every pruning rate; largest gains at 80–90% pruning | equal to random on balanced CIFAR-10; +4–5 points over random on a long-tailed pool when training from scratch, no gain for a linear probe (Chapter 5) |
| Typical failure | splits dense regions finely, merges small modes | label-free form below random at 90% pruning on CIFAR-10 (71.4 vs 79.0%) | collapses when clusters are wrong (k-means pseudo-labels: 29.0% vs 44.8% random on CIFAR-100 at 90%) | loses rare classes that are not dense enough to form a cluster; merged clusters with CLIP features or UMAP |

### 4.1 Where the cost goes

All three geometry-only methods spend seconds to minutes on a CIFAR-sized pool, and that time is dominated by one pass over the embeddings: a k-means fit, a kNN graph, or a density hierarchy. ELFS is in a different cost class. Its selection step is cheap, but it can only run after deep clustering, a full proxy training run on the whole pool, and a search over $\beta$ that trains one more model per candidate. Supervised D² has a similar hidden cost: its difficulty scores need a model trained on the full labelled pool, and its $(k, \gamma_r)$ sweep needs dozens of training runs.

The scaling behaviour also differs. k-means is linear in $N$ and easy to distribute. kNN graphs scale through approximate indexes: D² processes 12.8 million DataComp samples with a CPU FAISS index in under an hour. HDBSCAN's cost depends strongly on dimension. On our pool the same algorithm takes 57 s on 50-dimensional PCA features and under 2 s on 10-dimensional UMAP features, because its spatial-tree neighbour queries lose their efficiency as dimension grows. For a density-based selector at the scale of billions of samples, the practical recipe would therefore be: reduce dimension first, then run a GPU or distributed implementation of HDBSCAN. A useful unit for comparison with ELFS is one training run. On our hardware, one ResNet-18 run of 8,000 steps takes 280 s. HDBSCAN on PCA-50 costs about a fifth of that, and on UMAP-10 about half of it, mostly for UMAP. ELFS needs deep clustering, one proxy training run and one more run per $\beta$ candidate (nine candidates in its search grid) before it selects anything, that is, at least ten training runs on the same pool.

### 4.2 Experimental settings are not directly comparable

D² and ELFS both train ResNet-18 for a fixed number of iterations on CIFAR (ELFS: 40,000 iterations at batch size 256, about 205 full-data epochs), which makes their tables comparable to each other and to CCS. Their *encoders*, however, differ, and Table 1 of ELFS shows how much that matters. At 90% pruning on CIFAR-10, ELFS reaches 82.5% with SwAV embeddings and 87.3% with DINO embeddings. The encoder alone moves the result by 4.8 points, more than the 3.5-point gain of ELFS-with-SwAV over random. On CIFAR-100 the pattern is the same: 49.8% with SwAV vs 54.9% with DINO. A fair comparison of selection *algorithms* must therefore fix the encoder, as ELFS does in its own tables. A comparison across papers that use different encoders mostly measures the encoders. Our experiment follows this rule: every method receives the same DINOv2 features, and the encoder is changed only in a separate ablation (RQ3).

A second difference is the pruning range. Both papers report 30–90% pruning, and the differences between methods are small at 30% and large at 90%. On CIFAR-10 at 30% pruning, random reaches 94.3% against 95.5% for the best label-free method. At 90% the gap grows to 8.3 points. Any evaluation that wants to separate methods should therefore concentrate on the high-pruning end. This is why our experiment keeps only 10–30% of the data.

### 4.3 What each method assumes about the embedding space

The failure modes in Table 2 have a common cause: each method makes one structural assumption about the embedding space, and fails where that assumption is wrong. k-means assumes compact clusters of similar size. Label-free D² assumes that a single kernel bandwidth describes density everywhere. ELFS assumes that the data splits into $C$ class-like clusters, and the quality of its pseudo-labels decides its accuracy (92.5% pseudo-label accuracy on CIFAR-10 with DINO, 60.7% with SwAV). The density-based alternative drops the assumptions of a known $k$ and a single scale, but it adds its own: clusters must be separated by regions of lower density. When they are not, it labels many points as noise or merges neighbouring classes. Which assumption fits best is an empirical question about a particular dataset and encoder, not a property of the algorithm. Chapter 5 answers it for CIFAR-10 and a long-tailed variant of it, with DINOv2 features.

## 5. Limitations, Independent Reflection and Own Experiment

### 5.1 Limitations of current label-free methods

The previous chapters point to five limitations shared by the methods in this field.

**A single structural assumption.** As Section 4.3 argued, each method reads the embedding space through one fixed lens. k-means assumes compact clusters of similar size and a known $k$. Label-free D² assumes that a single kernel bandwidth describes density everywhere. ELFS assumes that the data splits into $C$ class-like clusters. None of these assumptions is checked before selection, and neither of the two analysed papers reports what happens when it is violated, except indirectly: ELFS shows that its accuracy collapses when the pseudo-labels are poor.

**Dependence on the encoder.** The encoder often matters more than the selection algorithm. In ELFS, replacing SwAV with DINO embeddings changes the result by 4.8 points at 90% pruning on CIFAR-10, more than the gain of the method over random. Every label-free method inherits the blind spots of its encoder. If two classes are not separated in embedding space, no geometry-based selector can balance them.

**Random is a strong baseline.** At moderate pruning rates, random selection is within one or two points of the best methods in every paper we read. It costs nothing, needs no tuning and keeps the class distribution of the pool. A new method must therefore be judged on where it beats random, not on its mean accuracy.

**Hidden tuning with labels.** Supervised D² tunes $(k, \gamma_r)$ by training many models with labels, and ELFS searches $\beta$ by training one model per candidate. A method that is "label-free" at selection time but tuned with labelled validation runs is not fully label-free in practice, and its tuning cost can exceed the cost of the selection itself.

**Scale.** kNN graphs and HDBSCAN both need neighbour queries over the whole pool. For millions or billions of samples this requires approximate indexes, GPU implementations or a lower dimension, and the effect of these approximations on selection quality is rarely measured.

### 5.2 Own idea: density-aware selection

Our idea addresses the first limitation. Instead of assuming one scale, we let a density-based clustering algorithm find the structure. HDBSCAN builds a hierarchy of clusters of different densities, keeps the most stable ones, labels points outside any stable cluster as noise and gives every point an outlier score (GLOSH). Our selector splits the budget across the clusters with weights proportional to the square root of their size, so that small clusters receive more than their proportional share. It samples each cluster across its range of outlier scores, and it gives the noise set its share of the pool. The method uses no labels, no training and no number of classes. Its only real parameter is `min_cluster_size`. The algorithm and its variants are described in the experiment report (Section 4).

### 5.3 Summary of our experiment

We compared the method with random, k-means, k-Center and a label-free version of D² on CIFAR-10 with DINOv2 embeddings, keeping 10%, 20% and 30% of the data and training ResNet-18 from scratch on each subset (3 seeds). To test the hypothesis where it should apply, we also built a long-tailed pool, CIFAR-10-LT, with an imbalance ratio of 100. Table 3 and Figures 5–6 summarise the results; the full analysis is in the experiment report.

**Table 3. Main results of our experiment, ResNet-18 test accuracy (%) and paired difference from random selection (same seed).** Full data: 93.98% (CIFAR-10), 72.51% (CIFAR-10-LT).

| Pool | Budget | Random | k-means | Best other baseline | HDBSCAN (ours) |
|---|---|---|---|---|---|
| CIFAR-10 | 10% | 82.77 | 82.88 (+0.11) | D²-lite 80.82 (−1.95) | **83.34 (+0.57)** |
| CIFAR-10 | 20% | 86.86 | 86.77 (−0.09) | D²-lite **87.27 (+0.41)** | 87.13 (+0.28) |
| CIFAR-10 | 30% | 90.12 | 89.90 (−0.22) | D²-lite **90.53 (+0.41)** | 90.06 (−0.06) |
| CIFAR-10-LT | 10% | 35.00 | 37.98 (+2.98) | k-means, √: 38.45 (+3.46) | **40.23 (+5.24)** |
| CIFAR-10-LT | 20% | 47.00 | 48.40 (+1.39) | k-means, √: 46.75 (−0.25) | **51.47 (+4.46)** |
| CIFAR-10-LT | 30% | 53.58 | 54.55 (+0.97) | k-means, √: 54.29 (+0.71) | **59.01 (+5.44)** |

*For CIFAR-10-LT the HDBSCAN column shows the better of our two variants (v1 at 20%, v2 at 10% and 30%), and "k-means, √" is k-means with the square-root allocation of our method. k-Center and D²-lite are below random at every budget on this pool. Both HDBSCAN variants beat random in all 18 paired comparisons.*

![Figure 5](figures/fig_acc_vs_budget.png)

*Figure 5 (own experiment): CIFAR-10, accuracy against budget (a) and paired difference from random (b).*

![Figure 6](figures/fig_lt.png)

*Figure 6 (own experiment): CIFAR-10-LT, paired difference from random (a) and per-class accuracy at 30% (b).*

Five findings stand out.

**First, on balanced data there is little to gain.** On CIFAR-10, all methods are within a few tenths of a point of random at 20–30%, and the differences are of the same size as the seed-to-seed spread. Our method is the best one at 10% and beats random in every seed there, but only by 0.6 points. The coverage-oriented baselines, k-Center and D²-lite, fall 2–3 points below random at 10%, which agrees with the findings of CCS and ELFS at high pruning rates. The reason is structural: with DINOv2 features, the ten CIFAR-10 classes form compact, similar-sized clusters, which is exactly what k-means and random sampling assume.

**Second, on imbalanced data the density-aware method helps a model trained from scratch.** On CIFAR-10-LT, our method beats random by 4–5 points at every budget, while k-means gains only 1–3 points. The mechanism is visible in the selected subsets. k-means with proportional allocation reproduces the imbalance of the pool. HDBSCAN finds rare classes that form their own dense regions, such as horse and ship, as separate clusters, and the square-root allocation gives them two to three times more images than random selection does. Their accuracy rises by 20–25 points. A control run shows that the allocation rule alone is not the cause: k-means with the same square-root allocation is no better than ordinary k-means at 20–30%, and our two variants beat it there by 3–5 points. With 100 clusters, a frequent class is split into many clusters of ordinary size, so the rule cannot recognise it as frequent. The rule needs a partition whose clusters are close to the real modes of the data.

**Third, "noise" is not noise.** In 50 dimensions, HDBSCAN labels about half of CIFAR-10 as noise and keeps only the dense cores of the classes as clusters (cars and trucks share one). Dropping the noise points, or sampling only the cluster cores, costs 5–7 points, much more than any difference between methods. The images that a density model calls outliers are mostly hard but correct examples, and the network needs them. Removing the 10% of images with the highest outlier scores, which mimics the hard-example pruning of ELFS, did not help on balanced data either. A geometric outlier score is not a substitute for a training-dynamics difficulty score.

**Fourth, the method has its own failure modes.** The rarest class of CIFAR-10-LT, trucks, with 50 images, is not found as a separate cluster. A check of the cluster membership shows why: its nearest class in embedding space is the much larger car class, 92% of the truck images are labelled as noise, and 96% of them join the car cluster when noise points are assigned to their nearest cluster. Our method selects fewer trucks than random selection does. With CLIP features or UMAP reduction, HDBSCAN merges several classes into one large cluster, the square-root allocation under-samples it, and the method loses about one point to k-means. On the positive side, these failures can be seen without labels: the share of the pool in the largest cluster and the noise fraction are known before any training. Finally, the method costs 54 s on 50,000 points, which is ten times more than k-means but only a fifth of one training run, far below the cost of ELFS.

**Fifth, the result depends on what is trained.** When we replace the ResNet by a linear classifier on the frozen DINOv2 features, the ranking on the long-tailed pool changes. The first variant of our method gains 2.1 points over random at a 10% budget and nothing at 20–30%, the second is 0.8–3.0 points *below* random, and k-Center, among the worst methods for the ResNet, becomes the best one (+1.2 to +3.7 points). On strong frozen features, most classes can be learned from a handful of images, so accuracy is decided by the rarest class. Across all runs at a 10% budget, the correlation between accuracy and the number of selected trucks is 0.88. Our method selects too few trucks, for the reason given above. A selector should therefore be evaluated with the kind of training that will be used later. Neither D² nor ELFS makes this dependence visible, because both evaluate vision coresets by training from scratch.

### 5.4 Reflection and open questions

The experiment changed our view of the problem in three ways. First, we had framed density-aware selection as a better *partition* of the embedding space. The ablation shows that, on balanced data, the partition hardly matters: the result barely changes between 4 and 19 clusters. What matters is how much of the budget goes to the sparse regions. Second, we expected outlier scores to identify harmful samples. On a clean dataset like CIFAR-10 they identify useful hard samples instead. Label-free methods probably need a different signal, such as the training dynamics used by ELFS, to separate harmful samples from merely difficult ones. Third, we had treated "a good coreset" as a property of the subset. The linear-probe result shows that it is a property of the subset *and* the training that follows. A foundation model that is good enough to guide the selection may also be good enough to change which selection is best.

Several questions remain open. Does the gain on the long tail hold for real imbalanced data, such as medical or industrial images, where rare classes may not form dense regions at all? Can the allocation rule be chosen automatically from label-free cluster diagnostics, switching to proportional allocation when one cluster is suspiciously large? How do HDBSCAN-based and training-dynamics-based signals combine, for example by using HDBSCAN clusters instead of k-means pseudo-labels in ELFS? And how does the method behave at the scale of millions of samples, where approximate neighbour search and GPU clustering are necessary?

## 6. Conclusion and Future Work

This report studied label-free coreset selection, the problem of choosing which unlabelled samples to annotate when the labelling budget is small. We organised the field by the signal each method uses and analysed two representative methods, D² Pruning and ELFS, in depth. The comparison showed that every method rests on one structural assumption about the embedding space: compact clusters, a single density scale, or class-like clusters. Its failures appear where that assumption is wrong.

Our own experiment tested a density-aware alternative based on HDBSCAN. The answer to our third research question is conditional. On balanced, well-separated data such as CIFAR-10, the method is at best equal to random selection, except for a small gain at a 10% budget. On a long-tailed pool, it beats random by 4–5 points and k-means by 2–4.5 points when a ResNet is trained from scratch, because it finds rare classes as separate density modes and allocates more of the budget to them. The method needs no labels, no training and almost no tuning, but three conditions must hold: the points HDBSCAN calls noise must be kept, rare modes must be dense enough to be found, and the model must be trained from scratch. For a linear classifier on frozen features, the method has no advantage, because it neglects the very rarest class.

Three directions for future work follow. The first is to test the method on real imbalanced data, such as medical and industrial images, and on the data selection problem for large language models, where instruction datasets are highly redundant and imbalanced across tasks. The second is to make the selection incremental, so that new data can be added to an existing HDBSCAN hierarchy without re-clustering the whole pool. The third is scaling to billions of samples with approximate neighbour search and GPU-based density clustering, and measuring how these approximations affect the quality of the selected subset.

<!-- MAIN TEXT END -->

## References

- Abbas, A., Tirumala, K., Simig, D., Ganguli, S., Morcos, A. S. (2023). SemDeDup: Data-efficient learning at web-scale through semantic deduplication. arXiv:2303.09540.
- Adaloglou, N., Michels, F., Kalisch, H., Kollmann, M. (2023). Exploring the limits of deep image clustering using pretrained models (TEMI). arXiv:2303.17896.
- Ash, J. T., Zhang, C., Krishnamurthy, A., Langford, J., Agarwal, A. (2020). Deep batch active learning by diverse, uncertain gradient lower bounds (BADGE). ICLR 2020.
- Campello, R. J. G. B., Moulavi, D., Sander, J. (2013). Density-based clustering based on hierarchical density estimates (HDBSCAN). PAKDD 2013, LNCS 7819, pp. 160–172.
- Campello, R. J. G. B., Moulavi, D., Zimek, A., Sander, J. (2015). Hierarchical density estimates for data clustering, visualization, and outlier detection (GLOSH). ACM Transactions on Knowledge Discovery from Data, 10(1).
- Cao, K., Wei, C., Gaidon, A., Arechiga, N., Ma, T. (2019). Learning imbalanced datasets with label-distribution-aware margin loss (CIFAR-10-LT). NeurIPS 2019.
- Caron, M., Misra, I., Mairal, J., Goyal, P., Bojanowski, P., Joulin, A. (2020). Unsupervised learning of visual features by contrasting cluster assignments (SwAV). NeurIPS 2020.
- Caron, M., Touvron, H., Misra, I., Jégou, H., Mairal, J., Bojanowski, P., Joulin, A. (2021). Emerging properties in self-supervised vision transformers (DINO). ICCV 2021.
- Gadre, S. Y., Ilharco, G., Fang, A., et al. (2023). DataComp: In search of the next generation of multimodal datasets. NeurIPS 2023 Datasets and Benchmarks Track.
- Griffin, B. A., Marks, J., Corso, J. J. (2026). Zero-shot coreset selection via iterative subspace sampling (ZCore). WACV 2026, pp. 2114–2124.
- Hadar, A., Milo, T., Razmadze, K. (2025). Datamap-driven tabular coreset selection for classifier training. Proceedings of the VLDB Endowment, 18(3), 876–888.
- He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep residual learning for image recognition. CVPR 2016.
- Johnson, J., Douze, M., Jégou, H. (2021). Billion-scale similarity search with GPUs (FAISS). IEEE Transactions on Big Data, 7(3), 535–547.
- Kaplan, J., McCandlish, S., Henighan, T., et al. (2020). Scaling laws for neural language models. arXiv:2001.08361.
- Krizhevsky, A. (2009). Learning multiple layers of features from tiny images (CIFAR-10/100). Technical report, University of Toronto.
- Liu, W., Zeng, W., He, K., Jiang, Y., He, J. (2024). What makes good data for alignment? A comprehensive study of automatic data selection in instruction tuning (DEITA). ICLR 2024.
- Maharana, A., Yadav, P., Bansal, M. (2024). D² Pruning: Message passing for balancing diversity and difficulty in data pruning. ICLR 2024.
- McInnes, L., Healy, J., Astels, S. (2017). hdbscan: Hierarchical density based clustering. Journal of Open Source Software, 2(11), 205.
- McInnes, L., Healy, J., Melville, J. (2018). UMAP: Uniform manifold approximation and projection for dimension reduction. arXiv:1802.03426.
- Moser, B. B., Shanbhag, A. S., Frolov, S., Raue, F., Folz, J., Dengel, A. (2025). A coreset selection of coreset selection literature: Introduction and recent advances. arXiv:2505.17799.
- Oquab, M., Darcet, T., Moutakanni, T., et al. (2024). DINOv2: Learning robust visual features without supervision. Transactions on Machine Learning Research.
- Paul, M., Ganguli, S., Dziugaite, G. K. (2021). Deep learning on a data diet: Finding important examples early in training (EL2N). NeurIPS 2021.
- Pleiss, G., Zhang, T., Elenberg, E., Weinberger, K. Q. (2020). Identifying mislabeled data using the area under the margin ranking (AUM). NeurIPS 2020.
- Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable visual models from natural language supervision (CLIP). ICML 2021.
- Roy, A., Malettira, P. G., Nagaraj, M., Roy, K. (2026). TopoPrune: Robust data pruning via unified latent space topology. NeurIPS 2026 (as stated by the authors on arXiv:2602.02739).
- Sener, O., Savarese, S. (2018). Active learning for convolutional neural networks: A core-set approach. ICLR 2018.
- Sorscher, B., Geirhos, R., Shekhar, S., Ganguli, S., Morcos, A. (2022). Beyond neural scaling laws: beating power law scaling via data pruning. NeurIPS 2022.
- Toneva, M., Sordoni, A., Combes, R. T. d., Trischler, A., Bengio, Y., Gordon, G. J. (2019). An empirical study of example forgetting during deep neural network learning. ICLR 2019.
- Tsai, E., Zheng, H., Prakash, A. (2025). Class-proportional coreset selection for difficulty-separable data. ICCV 2025 Workshop on Curated Data for Efficient Learning. arXiv:2507.10904.
- Xia, M., Malladi, S., Gururangan, S., Arora, S., Chen, D. (2024). LESS: Selecting influential data for targeted instruction tuning. ICML 2024.
- Xia, X., Liu, J., Yu, J., Shen, X., Han, B., Liu, T. (2023). Moderate coreset: A universal method of data selection for real-world data-efficient deep learning. ICLR 2023.
- Xie, Y., Ding, M., Tomizuka, M., Zhan, W. (2023). Towards free data selection with general-purpose models (FreeSel). NeurIPS 2023.
- Yu, S., Chen, L., Ahmadian, S., Fadaee, M. (2025). Diversify and conquer: Diversity-centric data selection with iterative refinement. ICML 2025.
- Zhang, H., Xing, Z., He, R., Yang, W., Ma, C., Tan, W., Yan, B. (2025). Non-uniform class-wise coreset selection for vision model fine-tuning (NUCS). arXiv:2504.13234.
- Zheng, H., Liu, R., Lai, F., Prakash, A. (2023). Coverage-centric coreset selection for high pruning rates (CCS). ICLR 2023.
- Zheng, H., Tsai, E., Lu, Y., Sun, J., Bartoldson, B. R., Kailkhura, B., Prakash, A. (2025). ELFS: Label-free coreset selection with proxy training dynamics. ICLR 2025.

*Venues checked against the proceedings / OpenAlex on 2026-12-13: LESS (PMLR v235), FreeSel and DataComp (NeurIPS 2023), Cao et al. (NeurIPS 2019); SemDeDup and TEMI are cited as arXiv preprints because no proceedings version was found. Added on 2026-12-25: ZCore (WACV open-access proceedings), Hadar et al. (Crossref record), TopoPrune, Moser et al., Tsai et al. and Zhang et al. (arXiv records).*

## Appendix A. Use of large language models

This appendix is not part of the main text and is excluded from the word count.

An LLM assistant (Claude Code, Anthropic, models `claude-opus-5-5` and, for the revision of 2026-12-25, `claude-opus-5-6`) was used in the preparation of this report, in the following ways:

- **Literature:** reading the full texts of D² Pruning (arXiv:2310.07931) and ELFS (arXiv:2406.04273) and extracting method details, costs and numbers from their tables; checking publication venues in OpenAlex.
- **Writing:** drafting chapters 1–4 from my outline (`docs/report_outline.md`) and my literature notes (`docs/literature.md`), and chapters 5–6 from the results of my experiment.
- **Analysis:** summarising the experiment results for Chapter 5 (Table 3, Figures 5–6 are produced by `src/make_figures.py` from the run logs).
- **Revision (2026-12-25):** a check of the report against the course requirements, the search for literature from 2025–2026, the control runs for the long-tailed pool, and the resulting corrections.
- **Figures:** the scripts that draw Figures 1–4 (`src/make_diagrams.py`).
- **Experiment:** see the separate experiment report (section 8) for the use of the LLM in code and analysis.

**Verification.** The numbers quoted from D² Pruning and ELFS were taken by the assistant from the tables in the papers. Venues were checked against the proceedings or OpenAlex; sources without a proceedings version (SemDeDup, TEMI, Moser et al., Zhang et al.) are cited as arXiv preprints. ZCore, TopoPrune, Hadar et al., Moser et al., Tsai et al. and Zhang et al. are cited from their abstracts and, for ZCore and TopoPrune, from selected passages; they were not read in full. All numbers from our own experiment were recomputed from the run logs.

The LLM is not part of any method studied in this report. A dated log of all LLM use in the project is kept in `docs/llm_usage.md`.
