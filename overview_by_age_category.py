"""Per-age-category overview of the clustering results.

This mirrors ``overview_by_variable.py`` but swaps the feature-set variable dimension for the
age/category dimension already present in ``normed_demography.csv``. Each figure is a
small-multiples grid for one age/category series (e.g. ``emigratie_0_15_norm``), with rows =
behavioural representation and columns = clustering algorithm.

Output directory: ``clustering_ts/figs/by_age_category/``

Usage:
    python clustering_ts/overview_by_age_category.py                  # all age/category columns
    python clustering_ts/overview_by_age_category.py --category 0_15,16_25
    python clustering_ts/overview_by_age_category.py --category immigratie_16_25_norm
"""

import argparse
import importlib.util
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_DIR)
_DATA_PATH = os.path.join(_ROOT, "normed_demography.csv")


def _load(mod, fname):
    spec = importlib.util.spec_from_file_location(mod, os.path.join(_DIR, fname))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


b = _load("baseline_traditional", "baseline_traditional.py")
tc = _load("trend_clustering", "trend_clustering.py")
bc = _load("behavioral_clustering", "behavioral_clustering.py")
vc = _load("visualize_clusters", "visualize_clusters.py")
ca = _load("compare_algorithms", "compare_algorithms.py")

K = bc.K


def _all_category_columns():
    if not os.path.exists(_DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {_DATA_PATH}")
    cols = pd.read_csv(_DATA_PATH, nrows=0).columns.tolist()
    return [c for c in cols if c not in {"refnis", "jaar"}]


def _category_lookup():
    cols = _all_category_columns()
    lookup = {c: c for c in cols}
    for c in cols:
        stripped = c.replace("_norm", "")
        lookup.setdefault(stripped, c)
        lookup.setdefault(stripped.replace("_", " "), c)
    return lookup


def _display_name(column):
    text = column.replace("_norm", "")
    text = text.replace("_", " ")
    return text


REP_NL = {
    "level": "niveau",
    "trend": "trend",
    "volatility": "volatiliteit",
    "crisis2015": "crisis2015",
    "crisis2020": "crisis2020",
    "recovery": "herstel",
    "all_combined": "alles gecombineerd",
}


def _rep_nl(rep):
    return REP_NL.get(rep, str(rep).replace("_", " ")).replace(" ", "\n")


TEXTCOL = "#34444A"
CRISIS_SHADE = "#D5D5D5"
CLUSTER_COLORS = ["#4B6C7A", "#D18955", "#75C4AF", "#A5A059", "#71A3B8", "#795032",
                  "#8ED2EE", "#4E7E71"]


def _cluster_color(i):
    return CLUSTER_COLORS[int(i) % len(CLUSTER_COLORS)]


def _series_for_category(column):
    df = pd.read_csv(_DATA_PATH, usecols=["refnis", "jaar", column], dtype={"refnis": int})
    years = np.arange(b.BASE_YEAR, b.BASE_YEAR + b.N_TIMEPOINTS)
    pivot = df.pivot(index="refnis", columns="jaar", values=column).sort_index()
    pivot = pivot.reindex(index=sorted(pivot.index.unique()), columns=years, fill_value=np.nan)

    # Do not zero-fill missing observations. Interpolate over the time axis for each
    # municipality, then fill any remaining gaps with the column median and only then
    # fall back to zero for truly degenerate cases.
    pivot = pivot.interpolate(axis=1, method="linear", limit_direction="both")
    pivot = pivot.apply(lambda s: s.fillna(s.median()), axis=0)
    pivot = pivot.fillna(0.0)

    values = pivot.to_numpy(dtype=float)
    return values[:, :, None]


def compute_category_grid(X):
    fam = bc.feature_families(X)
    reps = bc.representations(fam)
    grid = {}
    for rep_name, S in reps.items():
        grid[rep_name] = {algo: ca.canonicalize(fit(S, K, seed=0))
                          for algo, fit in tc.ALGOS.items()}
    return grid


def plot_map_grid(gdf, nis_codes, labels_grid, out_path, category=""):
    reps = list(labels_grid)
    algos = list(next(iter(labels_grid.values())))

    first = labels_grid[reps[0]][algos[0]]
    ref_gdf, _ = vc._align_geodata(gdf, first, len(first), nis_codes)
    ref_gdf = ref_gdf[ref_gdf.geometry.notna()]
    bounds = ref_gdf.total_bounds
    n_samples = len(first)
    cell_w = 3.1
    cell_h = cell_w / vc._map_aspect(ref_gdf)
    top_in, bot_in = 0.5, 0.55
    fig_w, fig_h = cell_w * len(algos), cell_h * len(reps) + top_in + bot_in

    fig, axes = plt.subplots(len(reps), len(algos), figsize=(fig_w, fig_h), squeeze=False)
    for r, rep in enumerate(reps):
        for c, algo in enumerate(algos):
            ax = axes[r][c]
            labels = labels_grid[rep][algo]
            map_gdf, _ = vc._align_geodata(gdf, labels, n_samples, nis_codes)
            map_gdf = map_gdf[map_gdf.geometry.notna()].copy()
            map_gdf["cluster_color"] = [_cluster_color(v) for v in map_gdf["cluster"]]
            map_gdf.plot(color=map_gdf["cluster_color"], linewidth=0.15,
                         edgecolor="#eeeeee", ax=ax)
            ax.set_xlim(bounds[0], bounds[2])
            ax.set_ylim(bounds[1], bounds[3])
            ax.set_axis_off()
            if r == 0:
                ax.set_title(algo, fontsize=12, color=TEXTCOL)
            if c == 0:
                ax.text(-0.03, 0.5, _rep_nl(rep), transform=ax.transAxes,
                        rotation=90, va="center", ha="center", fontsize=9,
                        fontweight="bold", linespacing=0.9, color=TEXTCOL)
    handles = [plt.matplotlib.patches.Patch(color=_cluster_color(i), label=f"groep {i}")
               for i in range(K)]
    fig.legend(handles=handles, loc="lower center", ncol=K, fontsize=9, frameon=True,
               labelcolor=TEXTCOL)
    fig.suptitle(f"Clusterkaarten -- {_display_name(category)}  "
                 f"(rijen: representatie, kolommen: algoritme; groepen op grootte geordend)",
                 fontsize=13, color=TEXTCOL)
    fig.subplots_adjust(left=0.04, right=0.995, bottom=bot_in / fig_h,
                        top=1 - top_in / fig_h, wspace=0.01, hspace=0.04)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_timeseries_grid(X, labels_grid, out_path, category=""):
    reps = list(labels_grid)
    algos = list(next(iter(labels_grid.values())))

    series = X.mean(axis=2)
    years = np.arange(b.BASE_YEAR, b.BASE_YEAR + X.shape[1])

    fig, axes = plt.subplots(len(reps), len(algos),
                             figsize=(3.4 * len(algos), 2.6 * len(reps)),
                             squeeze=False, sharex=True)
    for r, rep in enumerate(reps):
        for c, algo in enumerate(algos):
            ax = axes[r][c]
            labels = labels_grid[rep][algo]
            for (cs, ce) in b.CRISIS_WINDOWS:
                ax.axvspan(cs - 0.4, ce + 0.4, color=CRISIS_SHADE, alpha=0.6, linewidth=0)
            for cl in range(K):
                grp = series[labels == cl]
                if len(grp) == 0:
                    continue
                med = np.median(grp, axis=0)
                q25, q75 = np.percentile(grp, [25, 75], axis=0)
                col = _cluster_color(cl)
                ax.fill_between(years, q25, q75, color=col, alpha=0.15, linewidth=0)
                ax.plot(years, med, color=col, linewidth=1.8)
            ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5)
            ax.tick_params(labelsize=7, colors=TEXTCOL)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if r == 0:
                ax.set_title(algo, fontsize=12, color=TEXTCOL)
            if c == 0:
                ax.set_ylabel(_rep_nl(rep), fontsize=9, fontweight="bold",
                              linespacing=0.9, color=TEXTCOL)
    handles = [plt.Line2D([0], [0], color=_cluster_color(i), lw=2, label=f"groep {i}")
               for i in range(K)]
    fig.legend(handles=handles, loc="lower center", ncol=K, fontsize=9, frameon=True,
               labelcolor=TEXTCOL)
    fig.suptitle(f"Tijdreeksen per cluster -- {_display_name(category)}  "
                 f"(rijen: representatie, kolommen: algoritme; mediaan + IQR, "
                 f"crisisperiodes gearceerd)", fontsize=13, color=TEXTCOL)
    fig.subplots_adjust(bottom=0.06, top=0.94, wspace=0.12, hspace=0.14)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="all",
                        help="comma-separated category column name(s), or 'all'")
    parser.add_argument("--out", default=os.path.join(_DIR, "figs", "by_age_category"),
                        help="output directory")
    parser.add_argument("--shapefile",
                        default=os.path.join(_ROOT, "belgium_municipalities_shape",
                                             "gemeenten_refnis_2025.geojson"))
    parser.add_argument("--nis-codes",
                        default=os.path.join(_ROOT, "notebooks", "refnis_codes_new.txt"))
    parser.add_argument("--no-maps", action="store_true",
                        help="skip choropleth grids")
    args = parser.parse_args()

    cols = _all_category_columns()
    lookup = _category_lookup()
    if args.category == "all":
        categories = cols
    else:
        requested = [c.strip() for c in args.category.split(",") if c.strip()]
        categories = []
        for c in requested:
            if c not in lookup:
                raise ValueError(
                    f"Unknown category '{c}'. Available examples: {cols[:5]} ... {cols[-1]}"
                )
            categories.append(lookup[c])

    os.makedirs(args.out, exist_ok=True)

    n_expected = None
    if os.path.exists(args.nis_codes):
        try:
            n_expected = len(pd.read_csv(args.nis_codes, header=None))
        except Exception:
            n_expected = None

    for column in categories:
        X = _series_for_category(column)
        labels_grid = compute_category_grid(X)
        print(f"== {column}  n={X.shape[0]} T={X.shape[1]} F={X.shape[2]} ==")

        ts_path = os.path.join(args.out, f"timeseries_grid__{column}.png")
        plot_timeseries_grid(X, labels_grid, ts_path, category=column)
        print(f"Saved time-series grid -> {ts_path}")

        if not args.no_maps:
            try:
                import geopandas as gpd  # noqa: F401
                gdf = vc._load_geodata(args.shapefile)
                nis_codes = vc._load_nis_codes(args.nis_codes, X.shape[0])
                map_path = os.path.join(args.out, f"maps_grid__{column}.png")
                plot_map_grid(gdf, nis_codes, labels_grid, map_path, category=column)
                print(f"Saved map grid -> {map_path}")
            except Exception as exc:
                print(f"Skipping map generation for {column}: {exc}")


if __name__ == "__main__":
    main()
