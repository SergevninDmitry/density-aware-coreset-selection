### CIFAR-10-LT (imbalance 100, 12,406 images), ResNet-18 test accuracy (%) on the balanced test set

Full pool (100%): 72.51 ± 0.29, worst class 38.4 (n = 3 seeds)

| Method | Budget | Accuracy | − random, per seed | mean | Worst class |
|---|---|---|---|---|---|
| Random | 10% | 35.00 ± 2.24 | – | – | 0.5 |
| Random | 20% | 47.00 ± 1.40 | – | – | 2.6 |
| Random | 30% | 53.58 ± 0.53 | – | – | 7.0 |
| k-means (k=100) | 10% | 37.98 ± 0.73 | +0.61 / +2.48 / +5.85 | +2.98 | 1.1 |
| k-means (k=100) | 20% | 48.40 ± 1.53 | -1.88 / +3.11 / +2.95 | +1.39 | 2.9 |
| k-means (k=100) | 30% | 54.55 ± 0.40 | +1.88 / +0.22 / +0.82 | +0.97 | 9.1 |
| k-means + GLOSH trim | 10% | 38.42 ± 1.07 | +1.01 / +4.74 / +4.52 | +3.42 | 0.5 |
| k-means + GLOSH trim | 20% | 47.89 ± 1.15 | -1.42 / +2.67 / +1.41 | +0.89 | 2.8 |
| k-means + GLOSH trim | 30% | 53.02 ± 0.96 | -0.77 / +0.19 / -1.09 | -0.56 | 4.7 |
| HDBSCAN (ours) | 10% | 38.42 ± 0.89 | +1.82 / +3.88 / +4.56 | +3.42 | 2.0 |
| HDBSCAN (ours) | 20% | 51.47 ± 0.73 | +3.46 / +5.18 / +4.75 | +4.46 | 5.6 |
| HDBSCAN (ours) | 30% | 57.34 ± 0.29 | +4.60 / +3.14 / +3.56 | +3.77 | 9.0 |
| HDBSCAN v2 (assign + trim) | 10% | 40.23 ± 0.93 | +3.77 / +4.48 / +7.46 | +5.24 | 0.6 |
| HDBSCAN v2 (assign + trim) | 20% | 51.19 ± 0.93 | +1.87 / +4.34 / +6.34 | +4.18 | 1.8 |
| HDBSCAN v2 (assign + trim) | 30% | 59.01 ± 1.05 | +6.02 / +6.19 / +4.10 | +5.44 | 2.9 |

### CIFAR-10-LT at 30%: per-class test accuracy (%), mean over seeds

| Method | airplane | automobile | bird | cat | deer | dog | frog | horse | ship | truck |
|---|---|---|---|---|---|---|---|---|---|---|
| Full pool | 97.8 | 98.9 | 85.9 | 81.1 | 80.6 | 61.2 | 73.8 | 59.6 | 47.8 | 38.4 |
| Random | 95.7 | 96.7 | 74.7 | 67.1 | 59.9 | 39.1 | 47.2 | 36.6 | 10.0 | 8.7 |
| k-means (k=100) | 95.6 | 97.1 | 73.0 | 67.3 | 58.2 | 43.3 | 52.6 | 36.6 | 10.1 | 11.7 |
| k-means + GLOSH trim | 95.5 | 96.5 | 72.6 | 67.8 | 58.8 | 41.8 | 49.4 | 35.1 | 7.5 | 5.2 |
| HDBSCAN (ours) | 95.8 | 96.4 | 74.7 | 65.6 | 60.7 | 40.9 | 51.0 | 50.5 | 28.8 | 9.0 |
| HDBSCAN v2 (assign + trim) | 95.2 | 96.0 | 79.5 | 66.2 | 67.7 | 40.7 | 47.9 | 58.8 | 35.4 | 2.9 |

### CIFAR-10-LT at 30%: selected images per class, mean over seeds (labels used for analysis only)

| Method | airplane | automobile | bird | cat | deer | dog | frog | horse | ship | truck |
|---|---|---|---|---|---|---|---|---|---|---|
| Pool (all) | 5000 | 2997 | 1796 | 1077 | 645 | 387 | 232 | 139 | 83 | 50 |
| Random | 1527 | 876 | 533 | 326 | 201 | 113 | 67 | 43 | 23 | 14 |
| k-means (k=100) | 1501 | 901 | 537 | 323 | 192 | 117 | 71 | 40 | 25 | 16 |
| k-means + GLOSH trim | 1461 | 932 | 528 | 346 | 199 | 117 | 73 | 38 | 21 | 8 |
| HDBSCAN (ours) | 1613 | 651 | 638 | 289 | 212 | 114 | 64 | 79 | 50 | 13 |
| HDBSCAN v2 (assign + trim) | 1472 | 606 | 763 | 269 | 277 | 96 | 59 | 113 | 61 | 6 |
