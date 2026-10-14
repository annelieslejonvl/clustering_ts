"""Optimal clustering algorithm per (feature_set, representation), read from the
by-representation performance table.

The per-channel MAIN figures should show a single, defensible partition instead of
every algorithm side by side. This module picks, for each (feature_set, representation),
the algorithm with the highest ``silhouette`` in
``data/cluster_labels/scores_by_rep_feature_algo.csv`` -- the same numbers rendered in
the ``scores_by_rep_feature_algo_*.tex`` tables. Silhouette (cohesion/separation) gives a
Ward/KMeans mix, unlike stability_ari, which is dominated by Spectral/GMM.

Feature-set keys are those in ``baseline_traditional.FEATURE_SETS`` (births, deaths,
internal_immigration, internal_emigration, external_immigration); callers that use
display names (e.g. overview_by_variable's "Fertility"/"mortality") must map to these
first. Representation keys match ``behavioral_clustering.representations`` (level, trend,
volatility, crisis2015, crisis2020, recovery, all_combined).
"""
import ast
import os

import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))
SCORES_CSV = os.path.join(_DIR, "data", "cluster_labels", "scores_by_rep_feature_algo.csv")
METRIC = "silhouette"
# A partition is only admissible if its smallest cluster has at least this many members;
# tiny clusters give a high silhouette on a handful of outliers but no usable typology.
MIN_CLUSTER_SIZE = 10


def _min_size(sizes_cell):
    """Smallest cluster size from the CSV's ``sizes`` column (e.g. "[69, 62, 154]")."""
    sizes = ast.literal_eval(sizes_cell) if isinstance(sizes_cell, str) else sizes_cell
    return min(sizes) if len(sizes) else 0


def optimal_table(scores_path=SCORES_CSV, metric=METRIC, min_cluster_size=MIN_CLUSTER_SIZE):
    """Winning algorithm per (feature_set, representation) as a tidy DataFrame.

    Selection = highest ``metric`` among algorithms whose *smallest* cluster has at least
    ``min_cluster_size`` members. A high silhouette carried by a 2-3 municipality cluster is
    not a usable typology, so such partitions are excluded first. If no algorithm clears the
    threshold for a group, the least-bad one (largest minimum cluster) is kept so the group
    still resolves; ``admissible`` flags whether the winner met the constraint.

    Columns: feature_set, representation, algorithm, <metric>, min_cluster_size, admissible.
    One row per group."""
    df = pd.read_csv(scores_path)
    df = df.assign(min_cluster_size=df["sizes"].map(_min_size))
    valid = df[df["min_cluster_size"] >= min_cluster_size]

    rows = []
    for key, grp in df.groupby(["feature_set", "representation"], sort=False):
        ok = valid[(valid["feature_set"] == key[0]) & (valid["representation"] == key[1])]
        if len(ok):
            win = ok.loc[ok[metric].idxmax()]
            admissible = True
        else:                      # nothing clears the threshold: keep the roomiest split
            win = grp.loc[grp["min_cluster_size"].idxmax()]
            admissible = False
        rows.append(dict(feature_set=key[0], representation=key[1],
                         algorithm=win["algorithm"], **{metric: win[metric]},
                         min_cluster_size=int(win["min_cluster_size"]),
                         admissible=admissible))
    return pd.DataFrame(rows)


def optimal_map(scores_path=SCORES_CSV, metric=METRIC, min_cluster_size=MIN_CLUSTER_SIZE):
    """{(feature_set, representation): algorithm} of the ``metric`` winner per group,
    restricted to partitions whose smallest cluster has >= ``min_cluster_size`` members."""
    tbl = optimal_table(scores_path, metric, min_cluster_size)
    return {(r.feature_set, r.representation): r.algorithm for r in tbl.itertuples()}


if __name__ == "__main__":
    tbl = optimal_table()
    print(f"Optimal algorithm per (feature_set, representation) by {METRIC} "
          f"(min cluster size >= {MIN_CLUSTER_SIZE}):\n")
    print(tbl.to_string(index=False))
    n_relaxed = int((~tbl["admissible"]).sum())
    if n_relaxed:
        print(f"\n{n_relaxed} group(s) had no admissible partition; "
              f"kept the largest-minimum-cluster split instead (admissible=False).")
