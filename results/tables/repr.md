### Representation (RQ3): ResNet-18 test accuracy (%) at 20% budget

| Representation | k-means (k=100) | HDBSCAN | HDBSCAN − k-means | HDBSCAN worst class | Clusters | Noise | HDBSCAN fit (s) |
|---|---|---|---|---|---|---|---|
| DINOv2 + PCA-50 (main) | 86.77 ± 0.21 | 87.13 ± 0.23 | +0.36 | 75.5 | 10 | 54.5% | 54 |
| CLIP + PCA-50 | 87.03 ± 0.29 | 86.06 ± 0.28 | -0.97 | 74.5 | 5 | 52.9% | 34 |
| DINOv2 + UMAP-10 | 86.73 ± 0.13 | 85.52 ± 0.30 | -1.21 | 63.2 | 18 | 1.5% | 4 |
