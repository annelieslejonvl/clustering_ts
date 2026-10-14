"""Compare the traditional clustering algorithms across every feature set and visualise
all combinations.

This is the comparison deliverable for the extension of the behavioural / trend
clustering to a *family* of algorithms (KMeans, GMM, Ward, Spectral -- see
``trend_clustering.ALGOS``). On one fixed representation it answers three questions and
draws one figure for each:

  1. Do the algorithms agree?  -> per-feature-set algorithm x algorithm ARI heatmaps
     (``algorithm_agreement.png``). High off-diagonal = structure is algorithm-independent.
  2. Which algorithm partitions best?  -> grouped bars of silhouette / coherence /
     subsample-stability per algorithm (``algorithm_metrics.png``).
  2b. What behaviour does each algorithm key on?  -> the behavioural decomposition: per
     algorithm, the coherence of the partition against each family (level, trend,
     volatility, crisis2015, crisis2020, recovery) as an algorithm x family heatmap per
     feature set (``algorithm_decomposition.png``). A high ``level`` cell flags a partition
     that rediscovered municipality size rather than behaviour.
  3. What do the partitions look like, per behavioural axis?  -> for every representation
     (level, trend, volatility, crisis2015, crisis2020, recovery, all_combined) two matching
     small-multiples grids, rows = feature sets, columns = algorithms: a choropleth map and
     the per-cluster median+IQR time series, written to ``by_representation/``. Cluster ids
     are canonicalised by descending size so colours are comparable across panels and the
     map/time-series grids line up cell-for-cell. So each axis (trend, volatility, level, ...)
     is visualised per algorithm and feature set, not only the combined representation.

A tidy metrics table is also written to
``data/cluster_labels/algorithm_comparison_summary.csv``.

numpy + pandas + matplotlib (+ geopandas for the map grid), reusing the existing modules.

Usage:
    python compare_algorithms.py                     # all feature sets, combined rep
    python compare_algorithms.py --representation trend
    python compare_algorithms.py --feature births --out figs
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import importlib.util

_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_DIR)


def _load(mod, fname):
    spec = importlib.util.spec_from_file_location(mod, os.path.join(_DIR, fname))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


b = _load("baseline_traditional", "baseline_traditional.py")
tc = _load("trend_clustering", "trend_clustering.py")
bc = _load("behavioral_clustering", "behavioral_clustering.py")
vc = _load("visualize_clusters", "visualize_clusters.py")

K = bc.K


# --------------------------------------------------------------------------- helpers
def canonicalize(labels):
    """Relabel clusters 0..k-1 by descending size so colours match across algorithms."""
    labels = np.asarray(labels)
    order = [lab for lab, _ in sorted(
        ((lab, np.sum(labels == lab)) for lab in np.unique(labels)),
        key=lambda kv: -kv[1])]
    remap = {lab: new for new, lab in enumerate(order)}
    return np.array([remap[lab] for lab in labels])


def build_representation(fam, rep_name):
    reps = bc.representations(fam)
    if rep_name not in reps:
        raise ValueError(f"Unknown representation '{rep_name}'. Available: {list(reps)}")
    return reps[rep_name]


def run_all_algos(S, fam):
    """Fit every algorithm in tc.ALGOS on representation S; return labels + metrics.

    Each partition's coherence is also *decomposed per behavioural family* (level, trend,
    volatility, crisis2015, crisis2020, recovery): the fraction of that family's variance
    the partition explains. This shows which behavioural axis each algorithm actually keys
    on -- e.g. a high ``coh_level`` means the algorithm rediscovered municipality size.
    """
    scaled_fam = {fn: bc.scaled(M) for fn, M in fam.items()}
    labels_by_algo, rows = {}, []
    for algo, fit in tc.ALGOS.items():
        lab = fit(S, K, seed=0)
        stab, std = tc.stability(S, K, fit)
        labels_by_algo[algo] = lab
        row = {
            "algorithm": algo,
            "sizes": np.bincount(lab, minlength=K).astype(int).tolist(),
            "silhouette": b.silhouette(S, lab),
            "coherence": bc.coherence(S, lab),
            "stability_ari": stab,
            "stability_sd": std,
        }
        for fn, Sf in scaled_fam.items():
            row[f"coh_{fn}"] = bc.coherence(Sf, lab)
        rows.append(row)
    return labels_by_algo, rows


def compute_labels_grid(rep_name, features, fam_by_feature):
    """{feature: {algo: canonical labels}} for one representation (fast, no stability).

    Used to render a map + time-series grid for each behavioural representation (level,
    trend, volatility, crisis2015, crisis2020, recovery, all_combined) so every axis is
    visualised per algorithm and feature set, not only the combined one.
    """
    grid = {}
    for feature in features:
        S = build_representation(fam_by_feature[feature], rep_name)
        grid[feature] = {algo: canonicalize(fit(S, K, seed=0))
                         for algo, fit in tc.ALGOS.items()}
    return grid


# --------------------------------------------------------------------------- figures
def plot_agreement(agreement_by_feature, out_path):
    features = list(agreement_by_feature)
    fig, axes = plt.subplots(1, len(features), figsize=(4.6 * len(features), 4.4))
    if len(features) == 1:
        axes = [axes]
    for ax, feature in zip(axes, features):
        names, M = agreement_by_feature[feature]
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(len(names)), names, fontsize=9)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                        color="white" if M[i, j] < 0.6 else "black", fontsize=8)
        ax.set_title(feature, fontsize=11)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="ARI")
    fig.suptitle("Cross-algorithm agreement (adjusted Rand index)", fontsize=13)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_metrics(summary, out_path):
    metrics = [("silhouette", "silhouette"), ("coherence", "coherence"),
               ("stability_ari", "stability (ARI)")]
    features = list(dict.fromkeys(summary["feature_set"]))
    algos = list(dict.fromkeys(summary["algorithm"]))
    colors = plt.get_cmap("tab10", len(algos))

    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4.4), sharey=False)
    x = np.arange(len(features))
    width = 0.8 / len(algos)
    for ax, (col, label) in zip(axes, metrics):
        for a, algo in enumerate(algos):
            vals = [summary[(summary["feature_set"] == f) & (summary["algorithm"] == algo)][col].iloc[0]
                    for f in features]
            ax.bar(x + a * width, vals, width, label=algo, color=colors(a))
        ax.set_xticks(x + width * (len(algos) - 1) / 2, features, rotation=20, ha="right", fontsize=9)
        ax.set_title(label, fontsize=11)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.5)
        ax.axhline(0, color="black", linewidth=0.6)
    axes[-1].legend(fontsize=8, title="algorithm")
    fig.suptitle(f"Algorithm comparison metrics (k={K})", fontsize=13)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_decomposition(summary, families, out_path):
    """Per-family coherence decomposition: one heatmap (algorithm x family) per feature set.

    Cell = fraction of that behavioural family's variance the algorithm's partition
    explains. Reads off which axis each algorithm keys on and lets you compare algorithms
    axis-by-axis (the behavioural decomposition, now across algorithms).
    """
    features = list(dict.fromkeys(summary["feature_set"]))
    algos = list(dict.fromkeys(summary["algorithm"]))
    cols = [f"coh_{fn}" for fn in families]

    vmax = max(0.05, float(summary[cols].to_numpy().max()))
    fig, axes = plt.subplots(1, len(features), figsize=(4.9 * len(features), 3.8))
    if len(features) == 1:
        axes = [axes]
    for ax, feature in zip(axes, features):
        sub = summary[summary["feature_set"] == feature].set_index("algorithm")
        M = np.array([[sub.loc[algo, f"coh_{fn}"] for fn in families] for algo in algos])
        im = ax.imshow(M, vmin=0, vmax=vmax, cmap="magma", aspect="auto")
        ax.set_xticks(range(len(families)), families, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(len(algos)), algos, fontsize=9)
        for i in range(len(algos)):
            for j in range(len(families)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                        color="white" if M[i, j] < vmax * 0.6 else "black", fontsize=8)
        ax.set_title(feature, fontsize=11)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="coherence (variance explained)")
    fig.suptitle("Behavioural decomposition by algorithm -- coherence per family", fontsize=13)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_timeseries_grid(X_by_feature, labels_grid, out_path, rep_name=""):
    """Per-cluster time-series small-multiples, matching the map grid cell-for-cell.

    Rows = feature sets, columns = algorithms; each cell shows, per canonical cluster, the
    median trajectory (mean over feature channels) with a 25-75% inter-quartile band, in the
    same colours as the matching ``maps_grid__*.png``. The two crisis windows (2015, 2020-21) are
    shaded so the per-group crisis response is readable.
    """
    features = list(labels_grid)
    algos = list(next(iter(labels_grid.values())))
    cmap = plt.get_cmap("tab10", K)

    fig, axes = plt.subplots(len(features), len(algos),
                             figsize=(3.4 * len(algos), 2.9 * len(features)),
                             squeeze=False, sharex=True)
    for r, feature in enumerate(features):
        X = X_by_feature[feature]
        series = X.mean(axis=2)                       # (n, T) mean over channels
        years = np.arange(b.BASE_YEAR, b.BASE_YEAR + X.shape[1])
        for c, algo in enumerate(algos):
            ax = axes[r][c]
            labels = labels_grid[feature][algo]
            for (cs, ce) in b.CRISIS_WINDOWS:
                ax.axvspan(cs - 0.4, ce + 0.4, color="#bbbbbb", alpha=0.25, linewidth=0)
            for cl in range(K):
                grp = series[labels == cl]
                if len(grp) == 0:
                    continue
                med = np.median(grp, axis=0)
                q25, q75 = np.percentile(grp, [25, 75], axis=0)
                ax.fill_between(years, q25, q75, color=cmap(cl), alpha=0.15, linewidth=0)
                ax.plot(years, med, color=cmap(cl), linewidth=1.8,
                        label=f"group {cl} (n={int((labels == cl).sum())})")
            ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5)
            ax.tick_params(labelsize=7)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if r == 0:
                ax.set_title(algo, fontsize=12)
            if c == 0:
                ax.set_ylabel(feature, fontsize=10, fontweight="bold")
    handles = [plt.Line2D([0], [0], color=cmap(i), lw=2, label=f"group {i}") for i in range(K)]
    fig.legend(handles=handles, loc="lower center", ncol=K, fontsize=9, frameon=True)
    scope = f"representation '{rep_name}'" if rep_name else "all feature-set x algorithm combinations"
    fig.suptitle(f"Per-cluster time series -- {scope}  (median + IQR; crisis windows shaded)",
                 fontsize=13)
    fig.subplots_adjust(bottom=0.08, top=0.93, wspace=0.12, hspace=0.12)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_map_grid(gdf, nis_codes, labels_grid, out_path, rep_name=""):
    """Small-multiples choropleth: rows = feature sets, cols = algorithms."""
    features = list(labels_grid)
    algos = list(next(iter(labels_grid.values())))
    cmap = plt.get_cmap("tab10", K)

    # Size cells to the plotted extent's aspect (the labels cover only Flanders -- wide and
    # short -- so a near-square cell would letterbox each map with vertical whitespace).
    first = labels_grid[features[0]][algos[0]]
    ref_gdf, _ = vc._align_geodata(gdf, first, len(first), nis_codes)
    ref_gdf = ref_gdf[ref_gdf.geometry.notna()]
    bounds = ref_gdf.total_bounds
    n_samples = len(first)
    cell_w = 3.1
    cell_h = cell_w / vc._map_aspect(ref_gdf)
    top_in, bot_in = 0.5, 0.55
    fig_w, fig_h = cell_w * len(algos), cell_h * len(features) + top_in + bot_in

    fig, axes = plt.subplots(len(features), len(algos),
                             figsize=(fig_w, fig_h), squeeze=False)
    for r, feature in enumerate(features):
        for c, algo in enumerate(algos):
            ax = axes[r][c]
            labels = labels_grid[feature][algo]
            map_gdf, aligned = vc._align_geodata(gdf, labels, n_samples, nis_codes)
            map_gdf = map_gdf[map_gdf.geometry.notna()].copy()
            map_gdf["cluster_color"] = [cmap(int(v)) for v in map_gdf["cluster"]]
            map_gdf.plot(color=map_gdf["cluster_color"], linewidth=0.15,
                         edgecolor="black", ax=ax)
            ax.set_xlim(bounds[0], bounds[2])
            ax.set_ylim(bounds[1], bounds[3])
            ax.set_axis_off()
            if r == 0:
                ax.set_title(algo, fontsize=12)
            if c == 0:
                ax.text(-0.03, 0.5, feature.replace("_", "\n"), transform=ax.transAxes,
                        rotation=90, va="center", ha="center", fontsize=9,
                        fontweight="bold", linespacing=0.9)
    handles = [plt.matplotlib.patches.Patch(color=cmap(i), label=f"group {i}") for i in range(K)]
    fig.legend(handles=handles, loc="lower center", ncol=K, fontsize=9, frameon=True)
    scope = f"representation '{rep_name}'" if rep_name else "all feature-set x algorithm combinations"
    fig.suptitle(f"Cluster maps -- {scope}  (groups ordered by size)", fontsize=13)
    fig.subplots_adjust(left=0.04, right=0.995, bottom=bot_in / fig_h,
                        top=1 - top_in / fig_h, wspace=0.01, hspace=0.04)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- driver
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature", default="all",
                        help="feature set key, comma list, or 'all'")
    parser.add_argument("--representation", default=bc.REPRESENTATION_NAME,
                        help="representation for the metrics/agreement/decomposition figures "
                             "(level|trend|volatility|crisis2015|crisis2020|recovery|all_combined)")
    parser.add_argument("--viz-representations", default="all",
                        help="representations to render as map + time-series grids: 'all' "
                             "(default, one grid pair per behavioural axis) or a comma list")
    parser.add_argument("--out", default=os.path.join(_DIR, "figs"),
                        help="output directory for figures")
    parser.add_argument("--shapefile",
                        default=os.path.join(_ROOT, "belgium_municipalities_shape",
                                             "gemeenten_refnis_2025.geojson"))
    parser.add_argument("--nis-codes",
                        default=os.path.join(_ROOT, "notebooks", "refnis_codes_new.txt"))
    parser.add_argument("--no-maps", action="store_true",
                        help="skip the choropleth grid (no geopandas needed)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    features = vc._feature_keys(args.feature, b.FEATURE_SETS)

    agreement_by_feature, labels_grid, summary_rows = {}, {}, []
    X_by_feature, fam_by_feature = {}, {}
    families = None
    for feature in features:
        X = b.load_series(b.FEATURE_SETS[feature])
        X_by_feature[feature] = X
        fam = bc.feature_families(X)
        fam_by_feature[feature] = fam
        families = list(fam)
        S = build_representation(fam, args.representation)
        labels_by_algo, rows = run_all_algos(S, fam)

        names, M = tc.pairwise_ari(labels_by_algo)
        agreement_by_feature[feature] = (names, M)
        labels_grid[feature] = {algo: canonicalize(lab)
                                for algo, lab in labels_by_algo.items()}
        for row in rows:
            row["feature_set"] = feature
            row["representation"] = args.representation
            summary_rows.append(row)

        print(f"== {feature}  rep='{args.representation}'  dims={S.shape[1]} ==")
        for row in rows:
            print(f"  [{row['algorithm']:8s}] sizes={row['sizes']}  "
                  f"sil={row['silhouette']:+.3f}  coherence={row['coherence']:.3f}  "
                  f"stability={row['stability_ari']:.3f}±{row['stability_sd']:.3f}")
            decomp = "  ".join(f"{fn}:{row[f'coh_{fn}']:.2f}" for fn in families)
            print(f"             decomposition (coherence by family): {decomp}")
        print("  cross-algorithm agreement (ARI):")
        print(tc.format_pairwise(names, M, indent="    "), "\n")

    summary = pd.DataFrame(summary_rows)
    summary_path = os.path.join(_DIR, "data", "cluster_labels",
                                "algorithm_comparison_summary.csv")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    summary.to_csv(summary_path, index=False)
    print(f"Wrote metrics table -> {summary_path}")

    agree_png = plot_agreement(agreement_by_feature, os.path.join(args.out, "algorithm_agreement.png"))
    print(f"Saved agreement heatmaps -> {agree_png}")
    metrics_png = plot_metrics(summary, os.path.join(args.out, "algorithm_metrics.png"))
    print(f"Saved metrics bars -> {metrics_png}")
    decomp_png = plot_decomposition(summary, families,
                                    os.path.join(args.out, "algorithm_decomposition.png"))
    print(f"Saved decomposition heatmaps -> {decomp_png}")

    # ---- per-representation cluster visualisations (map + time series) ----
    all_reps = list(bc.representations(fam_by_feature[features[0]]))
    if args.viz_representations == "all":
        viz_reps = all_reps
    else:
        viz_reps = [r.strip() for r in args.viz_representations.split(",") if r.strip()]
        unknown = [r for r in viz_reps if r not in all_reps]
        if unknown:
            raise ValueError(f"Unknown representation(s): {unknown}. Available: {all_reps}, all")

    viz_dir = os.path.join(args.out, "by_representation")
    os.makedirs(viz_dir, exist_ok=True)
    grids = {rep: compute_labels_grid(rep, features, fam_by_feature) for rep in viz_reps}

    for rep in viz_reps:
        ts = plot_timeseries_grid(X_by_feature, grids[rep],
                                  os.path.join(viz_dir, f"timeseries_grid__{rep}.png"),
                                  rep_name=rep)
        print(f"Saved time-series grid [{rep}] -> {ts}")

    if not args.no_maps:
        try:
            gdf = vc._load_geodata(args.shapefile)
            n_samples = len(X_by_feature[features[0]])
            nis_codes = vc._load_nis_codes(args.nis_codes, n_samples)
            for rep in viz_reps:
                mp = plot_map_grid(gdf, nis_codes, grids[rep],
                                   os.path.join(viz_dir, f"maps_grid__{rep}.png"),
                                   rep_name=rep)
                print(f"Saved map grid [{rep}] -> {mp}")
        except Exception as exc:
            print(f"Skipped map grids ({exc}). Re-run with geopandas, or pass --no-maps.")


if __name__ == "__main__":
    main()
