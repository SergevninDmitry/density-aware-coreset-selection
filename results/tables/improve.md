### Method v2 and the k-means/GLOSH hybrid on CIFAR-10, ResNet-18 test accuracy (%)

Random, k-means and HDBSCAN v1 rows are from the main grid (same seeds, same training).

| Method | Budget | Accuracy | − random, per seed | mean | Worst class |
|---|---|---|---|---|---|
| Random | 10% | 82.77 ± 0.23 | – | – | 69.8 |
| Random | 20% | 86.86 ± 0.27 | – | – | 74.7 |
| Random | 30% | 90.12 ± 0.10 | – | – | 79.1 |
| k-means (k=100) | 10% | 82.88 ± 0.78 | -0.57 / +0.85 / +0.04 | +0.11 | 67.8 |
| k-means (k=100) | 20% | 86.77 ± 0.21 | -0.47 / -0.24 / +0.45 | -0.09 | 74.6 |
| k-means (k=100) | 30% | 89.90 ± 0.05 | -0.33 / -0.05 / -0.27 | -0.22 | 79.2 |
| HDBSCAN (ours) | 10% | 83.34 ± 0.12 | +0.44 / +0.54 / +0.72 | +0.57 | 70.8 |
| HDBSCAN (ours) | 20% | 87.13 ± 0.23 | +0.31 / +0.02 / +0.50 | +0.28 | 75.5 |
| HDBSCAN (ours) | 30% | 90.06 ± 0.37 | +0.27 / -0.25 / -0.20 | -0.06 | 78.5 |
| HDBSCAN v2 (assign + trim) | 10% | 83.31 ± 0.20 | +0.45 / +0.57 / +0.59 | +0.54 | 69.7 |
| HDBSCAN v2 (assign + trim) | 20% | 86.79 ± 0.29 | -0.12 / +0.03 / -0.10 | -0.06 | 74.4 |
| HDBSCAN v2 (assign + trim) | 30% | 89.96 ± 0.48 | -0.04 / +0.29 / -0.72 | -0.16 | 80.7 |
| k-means + GLOSH trim | 10% | 83.02 ± 0.47 | +0.41 / +0.36 / -0.02 | +0.25 | 69.3 |
| k-means + GLOSH trim | 20% | 86.59 ± 0.21 | -0.67 / -0.38 / +0.26 | -0.26 | 74.2 |
| k-means + GLOSH trim | 30% | 89.44 ± 0.17 | -0.77 / -0.40 / -0.87 | -0.68 | 78.5 |

