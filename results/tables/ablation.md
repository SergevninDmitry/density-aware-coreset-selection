### Ablation of the HDBSCAN method, ResNet-18 test accuracy (%) at 20% budget

| Factor | Variant | Accuracy | Worst class | n_clusters | Noise fraction |
|---|---|---|---|---|---|
| Allocation across clusters | proportional | 86.41 ± 0.11 (n=3) | 74.8 | 10 | 0.545 |
| Allocation across clusters | √size (default) | 87.13 ± 0.23 (n=3) | 75.5 | 10 | 0.545 |
| Allocation across clusters | equal | 86.56 ± 0.29 (n=3) | 73.8 | 10 | 0.545 |
| Sampling inside a cluster | random | 87.13 ± 0.38 (n=3) | 76.3 | 10 | 0.545 |
| Sampling inside a cluster | stratified by GLOSH (default) | 87.13 ± 0.23 (n=3) | 75.5 | 10 | 0.545 |
| Sampling inside a cluster | core only (lowest GLOSH) | 80.39 ± 0.35 (n=3) | 54.6 | 10 | 0.545 |
| Share of noise points | 0 (drop noise) | 81.87 ± 0.17 (n=3) | 55.8 | 10 | 0.545 |
| Share of noise points | 5% | 83.49 ± 0.42 (n=3) | 60.7 | 10 | 0.545 |
| Share of noise points | 20% | 85.39 ± 0.39 (n=3) | 67.2 | 10 | 0.545 |
| Share of noise points | pool share (default) | 87.13 ± 0.23 (n=3) | 75.5 | 10 | 0.545 |
| min_cluster_size | 25 | 86.87 ± 0.38 (n=3) | 76.3 | 16 | 0.619 |
| min_cluster_size | 50 (default) | 87.13 ± 0.23 (n=3) | 75.5 | 10 | 0.545 |
| min_cluster_size | 100 | 86.93 ± 0.68 (n=3) | 76.5 | 10 | 0.617 |
| min_cluster_size | 200 | 86.77 ± 0.43 (n=3) | 74.7 | 4 | 0.485 |
| Cluster selection | eom (default) | 87.13 ± 0.23 (n=3) | 75.5 | 10 | 0.545 |
| Cluster selection | leaf | 87.07 ± 0.12 (n=3) | 74.9 | 19 | 0.775 |
