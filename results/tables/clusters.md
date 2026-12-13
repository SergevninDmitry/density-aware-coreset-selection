### Clusterings of the CIFAR-10 training pool (ARI/NMI/purity on clustered points; analysis only)

| Embedding | Reduction | Clustering | Clusters | Noise | Size min / median / max | ARI | NMI | Purity | Time (s) |
|---|---|---|---|---|---|---|---|---|---|
| dinov2_s | pca50 | kmeans k=10 | 10 | 0.0% | 4359 / 4821 / 6529 | 0.829 | 0.856 | 0.919 | 0.6 |
| dinov2_s | pca50 | kmeans k=100 | 100 | 0.0% | 288 / 492 / 847 | 0.158 | 0.611 | 0.940 | 5.0 |
| dinov2_s | pca50 | hdbscan mcs=25 eom | 16 | 61.9% | 29 / 911 / 3899 | 0.973 | 0.962 | 0.994 | 60.5 |
| dinov2_s | pca50 | hdbscan mcs=50 eom | 10 | 54.5% | 486 / 1395 / 7532 | 0.780 | 0.924 | 0.834 | 57.1 |
| dinov2_s | pca50 | hdbscan mcs=100 eom | 10 | 61.7% | 519 / 1159 / 5691 | 0.820 | 0.934 | 0.859 | 59.1 |
| dinov2_s | pca50 | hdbscan mcs=200 eom | 4 | 48.5% | 250 / 1946 / 21582 | 0.097 | 0.380 | 0.309 | 58.5 |
| dinov2_s | pca50 | hdbscan mcs=50 leaf | 19 | 77.5% | 53 / 232 / 3775 | 0.954 | 0.935 | 0.999 | 56.7 |
| dinov2_s | pca50 | hdbscan mcs=100 leaf | 14 | 73.2% | 199 / 616 / 3594 | 0.959 | 0.955 | 0.997 | 58.7 |
| dinov2_s | umap10 | kmeans k=10 | 10 | 0.0% | 4466 / 4966 / 5677 | 0.911 | 0.914 | 0.959 | 0.2 |
| dinov2_s | umap10 | kmeans k=100 | 100 | 0.0% | 162 / 477 / 1450 | 0.178 | 0.632 | 0.960 | 1.8 |
| dinov2_s | umap10 | hdbscan mcs=25 eom | 25 | 2.8% | 25 / 355 / 15571 | 0.607 | 0.801 | 0.769 | 1.8 |
| dinov2_s | umap10 | hdbscan mcs=50 eom | 18 | 1.5% | 81 / 793 / 15571 | 0.621 | 0.816 | 0.772 | 1.8 |
| dinov2_s | umap10 | hdbscan mcs=100 eom | 12 | 0.5% | 395 / 2728 / 15571 | 0.568 | 0.790 | 0.677 | 2.1 |
| dinov2_s | umap10 | hdbscan mcs=200 eom | 13 | 0.7% | 390 / 2742 / 15571 | 0.621 | 0.821 | 0.774 | 2.6 |
| dinov2_s | umap10 | hdbscan mcs=50 leaf | 99 | 54.6% | 50 / 161 / 1233 | 0.268 | 0.673 | 0.983 | 1.8 |
| dinov2_s | umap10 | hdbscan mcs=100 leaf | 64 | 52.0% | 100 / 293 / 1151 | 0.332 | 0.710 | 0.983 | 2.0 |
