# LLM Usage Disclosure

The course requires disclosing how large language models were used (for understanding the literature, developing code or writing the report) and verifying the relevant content. **Undisclosed use is graded as a pass only (及格).**

Keep this log up to date. Add a row whenever an LLM is used.

| Date | Tool / model | Purpose | What was produced | How it was verified |
|---|---|---|---|---|
| 2026-12-04 | Claude Code (Anthropic, `claude-opus-5-5`) | Reading the course assessment documents; topic brainstorming; literature search | Topic shortlist; list of candidate papers with venues | Venues of ELFS, D² Pruning, DEITA and Diversify & Conquer checked against the official ICLR/ICML pages (links in `literature.md`); unverified items marked ⚠️ |
| 2026-12-04 | Claude Code (Anthropic, `claude-opus-5-5`) | Scaffolding the repository, drafting the experiment design and report outline | `README.md`, `docs/*.md`, `notes/*.md` | Reviewed by me; design decisions to be confirmed during the experiment |

| 2026-12-04 | Claude Code (Anthropic, `claude-opus-5-5`) | Writing the experiment code and running it on the Lightning AI studio | All files in `src/` and `configs/` (embedding extraction, selection methods incl. the HDBSCAN method, ResNet-18/linear-probe training, grid runner, summary) | Unit checks on synthetic blobs (exact budgets, no duplicates, HDBSCAN recovers 3 clusters); end-to-end smoke run on CIFAR-10. Still to do by me: read and understand every function before the main runs |
| 2026-12-06 | Claude Code (Anthropic, `claude-opus-5-5`) | Syncing the Lightning AI studio with the repo, timing ResNet-18 training on the L4 GPU, choosing the step budget, launching the main and ablation grids | `resnet.steps` set to 8000 in `configs/main.yaml` and `configs/ablation.yaml` (34 ms/step measured on an L4); run script for both grids | Timing measured on the server; step budget checked against the 40–60 epoch range in `experiment_design.md`; results to be checked by me |
| 2026-12-13 | Claude Code (Anthropic, `claude-opus-5-5`) | Restarting the main and ablation grids on the studio after it stopped; reading the full texts of ELFS and D² Pruning; drafting report chapters 2 (taxonomy) and 3 (in-depth analysis of D² and ELFS); word-count script | `report/research_report.md` ch. 2–3, `report/wordcount.py`, `logs/run_all.sh` on the server | All numbers in ch. 3 were taken from the papers' tables (arXiv 2310.07931, 2406.04273). Still to do by me: re-read both chapters against the papers and rewrite in my own words where needed |
| 2026-12-13 | Claude Code (Anthropic, `claude-opus-5-5`) | Clustering diagnostics script and run; figure/table script; draft of the experiment report (sections 1–5, 7, 8); RQ3 configs (CLIP, UMAP) and `hdb_leaf` ablation variant; CLIP embedding extraction | `src/cluster_diagnostics.py`, `src/make_figures.py`, `report/experiment_report.md`, `configs/repr_*.yaml`, `configs/ablation.yaml` | Scripts tested on the partial results; cluster statistics checked against the smoke-run log (10 clusters, 54% noise). Still to do by me: check the method descriptions against the code |
| 2026-12-13 | Claude Code (Anthropic, `claude-opus-5-5`) | After the clustering diagnostics: method v2 (noise assignment + 10% GLOSH trim), k-means/GLOSH hybrid, long-tailed CIFAR-10-LT pool; queueing the extra grids | `src/selection.py` (`nearest_labelled`, `trim_outliers`, `select_kmeans_glosh`, `noise="assign"`, `trim`), `src/data.py` (`long_tail_indices`), `src/features.py` (`reduce_subset`), `src/run_grid.py` (pool support), `configs/improve.yaml`, `configs/lt.yaml` | Settings fixed before results (documented in the experiment report, sec. 4.1). Old and new selector give identical selections on all ablation settings; HDBSCAN fits are deterministic; new selectors return exactly n unique indices |

## Policy for the rest of the project
- Any LLM-generated code is read, tested and understood before it is used. Note which files or functions were LLM-assisted.
- LLM-suggested claims about papers are checked against the original paper before they go into the report.
- The final report text is my own writing. If an LLM is used for language polishing, it is listed here.
- LLMs are not part of the experimental method itself. (If that changes, record the model, prompts and key settings.)
