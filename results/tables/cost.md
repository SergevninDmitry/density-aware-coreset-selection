### Selection cost (seconds, NVIDIA L4 + 8 vCPU; CIFAR-10, 50,000 points, PCA-50)

| Method | Budget | Fit (clustering / kNN) | Sampling | Total selection | ResNet training | Acc. |
|---|---|---|---|---|---|---|
| Random | 10% | 0.0 | 0.00 | 0.0 | 275 | 82.77 |
| Random | 20% | 0.0 | 0.00 | 0.0 | 277 | 86.86 |
| Random | 30% | 0.0 | 0.00 | 0.0 | 289 | 90.12 |
| k-means (k=100) | 10% | 5.2 | 0.01 | 5.2 | 275 | 82.88 |
| k-means (k=100) | 20% | 5.2 | 0.01 | 5.2 | 277 | 86.77 |
| k-means (k=100) | 30% | 5.2 | 0.01 | 5.2 | 280 | 89.90 |
| k-Center greedy | 10% | 0.0 | 0.54 | 0.5 | 275 | 79.83 |
| k-Center greedy | 20% | 0.0 | 1.08 | 1.1 | 276 | 87.03 |
| k-Center greedy | 30% | 0.0 | 1.65 | 1.6 | 280 | 90.31 |
| D²-lite | 10% | 5.6 | 0.06 | 5.7 | 275 | 80.82 |
| D²-lite | 20% | 5.6 | 0.11 | 5.7 | 277 | 87.27 |
| D²-lite | 30% | 5.6 | 0.16 | 5.8 | 280 | 90.53 |
| HDBSCAN (ours) | 10% | 54.0 | 0.01 | 54.0 | 275 | 83.34 |
| HDBSCAN (ours) | 20% | 54.0 | 0.01 | 54.0 | 277 | 87.13 |
| HDBSCAN (ours) | 30% | 54.0 | 0.01 | 54.0 | 280 | 90.06 |
