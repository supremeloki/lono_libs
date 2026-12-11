# Metric performance

Measured on Python 3.15.2, AMD64, NumPy 2.5.5, best of 5 calls after a warm-up call.

| Statistic | Value |
|---|---:|
| Metrics | 1000 |
| Total sweep | 132.0 ms |
| Median call | 42 µs |
| 95th percentile | 492 µs |
| Slowest call | 5194 µs |

## Ten slowest

| Metric | Kind | Time |
|---|---|---:|
| `ts_dtw_distance` | series | 5194 µs |
| `approximate_entropy` | discrete | 5150 µs |
| `sample_entropy` | discrete | 4968 µs |
| `silhouette_max` | features_labels | 2748 µs |
| `ts_kendall_forecast` | series | 2694 µs |
| `mean_pairwise_percent_agreement` | ratings | 2140 µs |
| `silhouette_min` | features_labels | 1828 µs |
| `silhouette_median` | features_labels | 1777 µs |
| `silhouette_cosine` | features_labels | 1753 µs |
| `silhouette_manhattan` | features_labels | 1665 µs |

## Five fastest

| Metric | Kind | Time |
|---|---|---:|
| `token_dice_distance` | strings | 1.9 µs |
| `token_cosine_distance` | strings | 2.2 µs |
| `token_jaccard_distance` | strings | 2.2 µs |
| `hamming_string_distance` | strings | 2.7 µs |
| `ngram_cosine_3` | strings | 5.3 µs |

The quadratic entries above are the ones that build an n x n table: the
cluster-internal indices (`silhouette_*`, `c_index`, `dunn_index`), the
pairwise agreement measures, and the two entropy estimators
(`approximate_entropy`, `sample_entropy`) that compare every pair of
subsequences. Their cost grows with the number of rows, not with the
catalog; the median metric is one vectorised pass over 60-80 rows.
