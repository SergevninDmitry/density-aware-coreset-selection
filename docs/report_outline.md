# Research Report Outline (≥ 5,000 words, English)

Working title: **"Label-Free Data Selection and Coreset Extraction for AI-Ready Data: Methods, Trade-offs and a Density-Aware Perspective"**

Rules from the course document:
- The main text must have **at least 5,000 words**. References, code and appendices **do not count** and go after the main text.
- Required logical structure: background & problem definition → technical framework & representative methods → comparative analysis → limitations & independent reflection → conclusion.
- At least **2 representative papers** (2024–2026, CCF-A) analysed in depth: core method, compute/resource cost, experimental setting, main findings, conditions of applicability.
- Figures and tables must have a number, a title and an explanation, and the text must refer to each of them. Cite the source of reproduced figures. Own diagrams are encouraged.
- Show independent thinking: do not translate or stitch papers together.

**Target: about 5,800 words**, so there is a margin above 5,000.

| # | Chapter | Target words | Content | Figures/Tables |
|---|---|---|---|---|
| 1 | Introduction: Background & Problem Definition | 800 | Cost of data in the era of large models (labelling, training compute, carbon); AI-Ready Data; application need (medical imaging / industrial inspection: expensive labels); formal problem: given an unlabeled pool *U* and budget *b*, choose *S ⊂ U*, \|S\| = b, maximising downstream accuracy; label-free vs supervised selection; research questions | Fig 1: problem setting / pipeline (own) |
| 2 | Technical Framework & Representative Methods | 1,300 | Taxonomy: geometry/coverage, difficulty/training dynamics, hybrid diversity+difficulty, gradient/influence, cluster reweighting; role of foundation-model embeddings; image vs LLM instruction data (DEITA, Diversify & Conquer, LESS) | Fig 2: taxonomy (own); Table 1: method families |
| 3 | In-Depth Analysis of Representative Papers | 1,500 | **3.1 ELFS** (ICLR 2025): pseudo-labels via clustering, proxy training dynamics, double-end pruning, results, cost. **3.2 D² Pruning** (ICLR 2024): kNN graph, forward/reverse message passing, results, cost. ~750 words each | Fig 3–4: method flowcharts (redrawn, source cited) |
| 4 | Comparative Analysis | 700 | Side-by-side: core idea, label needs, compute & memory cost (proxy training vs kNN graph), experimental settings (datasets, pruning rates), main findings, when each works or fails; where k-means assumptions break | Table 2: big comparison table |
| 5 | Limitations, Independent Reflection & Own Experiment | 1,200 | Limitations: k-means sphericity / fixed k, noisy pseudo-labels, graph construction cost at scale, dependence on the embedding model, random is a strong baseline at low pruning. **Own idea:** density-aware selection with HDBSCAN. Summary of own experiment results (details in the experiment report) and what they say; open questions | Fig 5: accuracy vs budget; Fig 6: UMAP of selections |
| 6 | Conclusion & Future Work | 300 | Main takeaways; future work: LLM instruction data, streaming/incremental selection, scaling to billions of samples (approximate kNN, GPU clustering) | – |
| | **Total** | **~5,800** | | |
| | References | – | not counted | |
| | Appendix | – | not counted: extra tables, hyperparameters | |

## Notes
- Chapter 5 is where the grade for "independent thinking" comes from. Make it concrete and link it to the experiment.
- Each paper analysis (Ch. 3) covers the same five aspects the course asks for: method · cost · experimental setting · findings · applicability.
- Keep a running word count, e.g. with a script that counts words in the main-text chapters only.
- Separate deliverable: **experiment report** (code + report, 40%). No word minimum is stated, but it must include: objective, data & environment, methods & baselines, own modification, experimental design, results & analysis, run instructions, and LLM usage disclosure.
