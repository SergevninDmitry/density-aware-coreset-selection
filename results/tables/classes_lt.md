### CIFAR-10-LT (min_cluster_size = 15)

13 clusters, 62.6% noise

| Cluster | Size | Majority class | Purity | Composition (classes with at least 3%) |
|---|---|---|---|---|
| 0 | 34 | ship | 0.971 | ship 33 |
| 1 | 1814 | automobile | 0.998 | automobile 1810 |
| 2 | 83 | horse | 0.988 | horse 82 |
| 3 | 313 | deer | 1.000 | deer 313 |
| 4 | 159 | bird | 1.000 | bird 159 |
| 5 | 782 | cat | 0.665 | cat 520, dog 147, frog 103 |
| 6 | 152 | bird | 1.000 | bird 152 |
| 7 | 358 | bird | 1.000 | bird 358 |
| 8 | 17 | airplane | 1.000 | airplane 17 |
| 9 | 241 | airplane | 1.000 | airplane 241 |
| 10 | 40 | airplane | 1.000 | airplane 40 |
| 11 | 24 | airplane | 1.000 | airplane 24 |
| 12 | 622 | airplane | 0.998 | airplane 621 |

| Class | Images | Noise | In a cluster where it is the majority | After v2 joining: same | Most common cluster after joining (majority class) | Removed by the 10% trim | Nearest class centroid (cosine) |
|---|---|---|---|---|---|---|---|
| airplane | 5000 | 80.9% | 18.9% | 91.5% | 12 (airplane), 63.7% | 12.2% | automobile (0.43) |
| automobile | 2997 | 39.6% | 60.4% | 99.6% | 1 (automobile), 99.6% | 6.7% | truck (0.61) |
| bird | 1796 | 62.5% | 37.2% | 86.6% | 7 (bird), 49.5% | 12.1% | deer (0.56) |
| cat | 1077 | 51.7% | 48.3% | 99.3% | 5 (cat), 99.3% | 4.0% | dog (0.70) |
| deer | 645 | 51.3% | 48.5% | 93.0% | 3 (deer), 93.0% | 9.3% | bird (0.56) |
| dog | 387 | 62.0% | 0.0% | 0.0% | 5 (cat), 95.9% | 7.2% | cat (0.70) |
| frog | 232 | 55.6% | 0.0% | 0.0% | 5 (cat), 99.6% | 5.6% | cat (0.52) |
| horse | 139 | 41.0% | 59.0% | 89.9% | 2 (horse), 89.9% | 16.5% | deer (0.53) |
| ship | 83 | 60.2% | 39.8% | 96.4% | 0 (ship), 96.4% | 25.3% | truck (0.41) |
| truck | 50 | 92.0% | 0.0% | 0.0% | 1 (automobile), 96.0% | 48.0% | automobile (0.61) |
