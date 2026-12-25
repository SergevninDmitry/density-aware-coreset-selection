### CIFAR-10 (min_cluster_size = 50)

10 clusters, 54.5% noise

| Cluster | Size | Majority class | Purity | Composition (classes with at least 3%) |
|---|---|---|---|---|
| 0 | 7532 | truck | 0.509 | truck 3834, automobile 3692 |
| 1 | 790 | bird | 1.000 | bird 790 |
| 2 | 1118 | dog | 0.999 | dog 1117 |
| 3 | 3775 | ship | 0.999 | ship 3771 |
| 4 | 3249 | horse | 1.000 | horse 3248 |
| 5 | 1043 | deer | 1.000 | deer 1043 |
| 6 | 761 | cat | 1.000 | cat 761 |
| 7 | 2341 | airplane | 0.986 | airplane 2309 |
| 8 | 1672 | frog | 0.969 | frog 1620 |
| 9 | 486 | bird | 1.000 | bird 486 |

| Class | Images | Noise | In a cluster where it is the majority | After v2 joining: same | Most common cluster after joining (majority class) | Removed by the 10% trim | Nearest class centroid (cosine) |
|---|---|---|---|---|---|---|---|
| airplane | 5000 | 53.7% | 46.2% | 95.8% | 7 (airplane), 95.8% | 3.6% | ship (0.44) |
| automobile | 5000 | 26.2% | 0.0% | 0.0% | 0 (truck), 99.7% | 1.6% | truck (0.63) |
| bird | 5000 | 73.8% | 25.5% | 84.6% | 9 (bird), 46.9% | 19.4% | deer (0.55) |
| cat | 5000 | 84.1% | 15.2% | 68.6% | 6 (cat), 68.6% | 15.1% | dog (0.69) |
| deer | 5000 | 78.9% | 20.9% | 91.1% | 5 (deer), 91.1% | 16.5% | bird (0.55) |
| dog | 5000 | 77.6% | 22.3% | 76.4% | 2 (dog), 76.4% | 29.5% | cat (0.69) |
| frog | 5000 | 67.6% | 32.4% | 99.5% | 8 (frog), 99.5% | 3.8% | cat (0.51) |
| horse | 5000 | 35.0% | 65.0% | 98.0% | 4 (horse), 98.0% | 7.1% | deer (0.54) |
| ship | 5000 | 24.5% | 75.4% | 98.2% | 3 (ship), 98.2% | 1.6% | airplane (0.44) |
| truck | 5000 | 23.3% | 76.7% | 99.4% | 0 (truck), 99.4% | 1.8% | automobile (0.63) |
