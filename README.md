## Package to cluster communities in Flanders based on demographic/socio-economic data

### Traditional clustering algorithm family

The behavioural / trend clustering runs on a **fixed representation** (behavioural
descriptors or per-feature slope vectors) but is now compared across a family of
dependency-light clustering algorithms, all numpy-only and registered in
`trend_clustering.ALGOS`:

- **KMeans** — hard, spherical k-means++ baseline;
- **GMM** — full-covariance Gaussian mixture (EM), soft/elliptical clusters;
- **Ward** — agglomerative hierarchical clustering, Ward linkage (deterministic);
- **Spectral** — normalised-cut spectral clustering on an RBF affinity graph.

Adding an algorithm is a one-line entry in `ALGOS`; the ablation, the cross-algorithm
agreement matrix, the stability check and the label export all iterate that registry.

```bash
python trend_clustering.py          # per-feature-set metrics + pairwise ARI matrix
python behavioral_clustering.py     # behavioural typology + exports all label combinations
python compare_algorithms.py        # writes the comparison figures + metrics table
```

`compare_algorithms.py` writes three figures to `figs/` and a metrics table to
`data/cluster_labels/algorithm_comparison_summary.csv`:

- `algorithm_agreement.png` — per-feature-set algorithm × algorithm ARI heatmaps;
- `algorithm_metrics.png` — silhouette / coherence / stability grouped bars;
- `algorithm_decomposition.png` — the behavioural decomposition *across algorithms*: for
  each algorithm, the coherence of its partition against every behavioural family
  (`level`, `trend`, `volatility`, `crisis2015`, `crisis2020`, `recovery`), one
  algorithm × family heatmap per feature set. A high `level` cell flags a partition that
  keyed on municipality size rather than behaviour;
- `by_representation/maps_grid__<rep>.png` — one choropleth grid **per behavioural
  representation** (`level`, `trend`, `volatility`, `crisis2015`, `crisis2020`, `recovery`,
  `all_combined`): rows = feature sets, columns = algorithms, clustered on that
  representation alone (cluster ids ordered by size so colours are comparable across panels);
- `by_representation/timeseries_grid__<rep>.png` — the matching per-cluster time-series grid
  for each representation (same rows × columns and colours): each cell shows every cluster's
  median trajectory with a 25-75% IQR band and the 2015 / 2020-21 crisis windows shaded, so
  the map and the time-series line up cell-for-cell.

Restrict the set with `--viz-representations trend,volatility,level` (default `all`).

The behavioural families now include **`level`** (the pre-crisis cross-sectional
magnitude) alongside trend, volatility, the two crisis shocks and recovery, so the
decomposition can reveal size-driven partitions. `behavioral_clustering.py` prints the
same per-family decomposition per algorithm in its combined typology.

`behavioral_clustering.py` exports one label column per
`feature_set × representation × algorithm` combination to
`data/cluster_labels/behavioral_cluster_labels.csv`, which `visualize_clusters.py` renders
as individual per-combination maps and time-series.

### Alternative clustering experiments

Run the dependency-light alternatives for the 13-year municipal time series:

```bash
python alternative_clustering.py --n-boot 10
```

This implements:

- model-based clustering on behavioural descriptors;
- growth/trajectory-coefficient clustering using 2015 and 2020-2021 crisis basis terms;
- sparse PCA/factor-score clustering to reduce correlated variables;
- fuzzy c-means for soft municipal profiles.

Outputs are written to `data/cluster_labels/`:

- `alternative_cluster_profiles.csv`: one row per municipality index with labels and uncertainty scores;
- `alternative_cluster_summary.csv`: k, sizes, silhouette, bootstrap ARI stability, BIC/ICL where available;
- `alternative_factor_loadings.csv`: sparse factor loadings used by the factor-score option.
