# Literature Notes

Status legend: ✅ venue verified online (2026-12-04) · ⚠️ venue NOT verified yet, check DBLP or the proceedings before citing · 📘 background (outside the 2024–2026 window, cite only as context).

The course requires papers from 2024–2026, mainly from CCF-A venues. The course document explicitly lists SIGMOD, VLDB, KDD, WWW, ICDE, SIGIR, NeurIPS, ICML, **ICLR**, ACL, SOSP and OSDI, so ICLR papers are acceptable. At least **two** papers must be analysed in depth.

---

## Core papers (in-depth analysis)

### 1. ELFS: Label-Free Coreset Selection with Proxy Training Dynamics ✅ ICLR 2025
- Authors: Haizhong Zheng, Elisa Tsai, et al. (University of Michigan)
- Links: [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/9eda77f505efbb89462970d739143f73-Abstract-Conference.html) · [arXiv 2406.04273](https://arxiv.org/abs/2406.04273) · code: `github.com/eltsai/elfs`
- arXiv v1 title: *Enhancing Label-Free Coreset Selection via Clustering-based Pseudo-Labeling*.
- **Idea:** earlier label-free methods score data only by embedding geometry. ELFS instead:
  1. assigns **pseudo-labels** with deep clustering on pretrained embeddings;
  2. trains a proxy model on the pseudo-labelled data and computes **training-dynamics difficulty scores** (e.g. AUM, forgetting);
  3. compensates for the distribution shift that noisy pseudo-labels cause with **double-end pruning** (removes both the easiest and the hardest samples).
- **Results:** at a 90% pruning rate, +5.3% over the best label-free baseline on CIFAR-10 and +7.1% on CIFAR-100. On ImageNet-1K at 30–50% pruning it is comparable to *supervised* coreset methods. It stays robust with pseudo-label error rates from 7% to 41%.
- **Relevance:** closest to this project. Our method replaces "k-means/deep clustering → pseudo-labels" with "HDBSCAN → density-aware allocation" and **does not need proxy training**, so it should be much cheaper. This cost/accuracy trade-off is a key comparison point.
- Full paper read; clustering method, training budget, hyperparameters and compute cost are recorded in the research report, Section 3.2.

### 2. D² Pruning: Message Passing for Balancing Diversity & Difficulty in Data Pruning ✅ ICLR 2024
- Authors: Adyasha Maharana, Prateek Yadav, Mohit Bansal (UNC)
- Links: [ICLR 2024 poster](https://iclr.cc/virtual/2024/poster/17608) · [arXiv 2310.07931](https://arxiv.org/abs/2310.07931) · code: `github.com/adymaharana/d2pruning`
- **Idea:** represent the dataset as a **kNN graph** in embedding space, with edges weighted by embedding distance.
  1. Node initialisation: a difficulty score for each sample.
  2. **Forward message passing:** difficulty propagates among neighbours, so dense hard regions get high scores.
  3. **Reverse message passing** during selection: after a node is picked, its neighbours' scores are lowered, so the method avoids oversampling one neighbourhood.
- **Argument:** diversity-only selection favours easy samples, and difficulty-only selection drops easy samples the model still needs. The two must be balanced.
- **Results:** improves over previous state-of-the-art coreset selection for pruning rates up to 70%. Also extended to self-supervised selection and to filtering multimodal data.
- **Relevance:** the graph view is the natural "big data computing" angle: kNN graph construction at scale with a vector-search library (FAISS). This is a second comparison point (graph-based vs density-cluster-based).
- Graph cost, hyperparameters and the self-supervised variant are recorded in the research report, Section 3.1.

---

## Survey chapter: data selection for LLMs (same ideas, different modality)

### 3. DEITA: What Makes Good Data for Alignment? ✅ ICLR 2024
- Authors: Wei Liu, Weihao Zeng, Keqing He, Yong Jiang, Junxian He
- Links: [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/6091f2bb355e960600f62566ac0e2862-Abstract-Conference.html) · [arXiv 2312.15685](https://arxiv.org/abs/2312.15685)
- Scores instruction data along **complexity, quality and diversity**. Uses learned scorers (EVOL Complexity / EVOL Quality) plus an **embedding-based redundancy filter** ("score-first, diversity-aware").
- With only **6K** SFT samples it matches or beats alignment models trained on more than 10× as much data.

### 4. Diversify and Conquer: Diversity-Centric Data Selection with Iterative Refinement ✅ ICML 2025
- Authors: Simon Yu, Liangyu Chen, Sara Ahmadian, Marzieh Fadaee
- Links: [ICML 2025](https://icml.cc/virtual/2025/48684) · [arXiv 2409.11378](https://arxiv.org/abs/2409.11378)
- Treats instruction-data selection as **clustering** (k-means on embeddings). Cluster weights are refined iteratively during training.
- Key finding: **"cluster, then sample randomly from each cluster"** already matches sophisticated selectors, without costly LLM scoring. Reports +7% over random and +3.8% over SOTA selection.
- **Relevance:** direct evidence that cluster-based diversity is a strong baseline. Our k-means baseline (B1) is exactly this simplest variant.

### 5. LESS: Selecting Influential Data for Targeted Instruction Tuning ✅ ICML 2024 (PMLR v235, verified via OpenAlex 2026-12-13)
- Authors: Mengzhou Xia, Sadhika Malladi, Suchin Gururangan, Sanjeev Arora, Danqi Chen
- Links: [arXiv 2402.04333](https://arxiv.org/abs/2402.04333) · code: `github.com/princeton-nlp/LESS`
- **Gradient-based** (influence) selection: LoRA warm-up → low-rank gradient features → similarity to target-task gradients → select the top 5%. Training on about 5% of the data often beats training on the full dataset.
- **Relevance:** represents the "gradient/influence" family in the taxonomy. It costs much more than embedding-based selection.

---

## Related / to check

- **ZCore**: label-free selection using foundation-model embeddings, scoring coverage and redundancy. [arXiv 2411.15349](https://arxiv.org/abs/2411.15349) ✅ WACV 2026, pp. 2114–2124 (checked 2026-12-25).
- **TopoPrune**: data pruning from static pretrained embeddings using a topological score. [arXiv 2602.02739](https://arxiv.org/abs/2602.02739) NeurIPS 2026 according to the authors' arXiv comment (checked 2026-12-25). **Very close to our idea (geometry/topology of the embedding space), so read it to position our contribution.**
- **Survey**: *A Coreset Selection of Coreset Selection Literature: Introduction and Recent Advances* (2025), [arXiv 2505.17799](https://arxiv.org/abs/2505.17799). Use for the taxonomy chapter.
- **SemDeDup** 📘 arXiv 2303.09540 (2023; no proceedings version found in OpenAlex on 2026-12-13, cite as arXiv): semantic deduplication via k-means on embeddings and cosine similarity; removing 50% of LAION costs minimal performance. [ICML 2023](https://icml.cc/virtual/2023/26932)

## Background (cite as context, verify details from memory)

- 📘 k-Center greedy coreset: Sener & Savarese, *Active Learning for CNNs: A Core-Set Approach*, ICLR 2018.
- 📘 CCS (Coverage-centric coreset selection): Zheng et al., ICLR 2023.
- 📘 HDBSCAN: Campello, Moulavi & Sander, PAKDD 2013; the `hdbscan` library: McInnes et al., JOSS 2017. GLOSH outlier score: Campello et al., TKDD 2015.
- 📘 DINOv2: Oquab et al., TMLR 2024. CLIP: Radford et al., ICML 2021.
- 📘 UMAP: McInnes et al., 2018 (arXiv / JOSS).

## Taxonomy draft (for the report's Chapter 2)

| Family | Signal | Needs labels? | Needs training? | Examples |
|---|---|---|---|---|
| Random | none | no | no | baseline |
| Geometry / coverage | embedding distances | no | no | k-Center, k-means sampling, SemDeDup, ZCore, **ours (HDBSCAN)** |
| Difficulty / training dynamics | loss, forgetting, AUM | yes (or pseudo) | yes (proxy) | CCS, **ELFS** |
| Hybrid diversity + difficulty | graph + scores | optional | optional | **D² Pruning**, DEITA |
| Gradient / influence | gradient similarity | yes (target set) | yes (warm-up) | **LESS** |
| Cluster-reweighting during training | cluster weights | no | yes | Diversify & Conquer |
