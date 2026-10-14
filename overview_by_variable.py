"""Per-variable overview of the clustering results: one grid **per variable**, rows =
behavioural representation (level, trend, volatility, crisis2015, crisis2020, recovery,
all_combined), columns = clustering algorithm (KMeans, GMM, Ward, Spectral).

This is the transpose of ``compare_algorithms.py``'s ``by_representation/`` grids (which fix
one representation and vary the variable down the rows). Here we fix one variable and lay
out every representation x algorithm combination, so each figure is a self-contained
overview of *all* the clustering results for that variable.

Variables (a.k.a. flows / feature groups):
    Fertility            -> ts_matrix_birth_normed.csv      (births)
    mortality            -> ts_matrix_overlijden_normed.csv (deaths)
    internal_immigration -> ts_matrix_interneimm_normed.csv (internal in-migration)
    internal_emigration  -> ts_matrix_interneem_normed.csv  (internal out-migration)

For every variable it writes, to ``figs/by_variable/``:
    maps_grid__<variable>.png        choropleth per representation x algorithm
    timeseries_grid__<variable>.png  matching per-cluster median+IQR trajectories

numpy + pandas + matplotlib (+ geopandas for the maps), reusing the existing modules.

Usage:
    python overview_by_variable.py                       # all four variables, maps + ts
    python overview_by_variable.py --variable mortality
    python overview_by_variable.py --no-maps
"""
import argparse
import importlib.util
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
ca = _load("compare_algorithms", "compare_algorithms.py")

K = bc.K

# Variable -> data file. Display-named view of baseline_traditional.FEATURE_SETS.
# Internal migration is split into its two flows: immigration (moves into the municipality
# from elsewhere in Belgium) and emigration (moves out), which are separate feature sets.
VARIABLES = {
    "Fertility":           "ts_matrix_birth_normed.csv",
    "mortality":           "ts_matrix_overlijden_normed.csv",
    "internal_immigration": "ts_matrix_interneimm_normed.csv",
    "internal_emigration":  "ts_matrix_interneem_normed.csv",
}

# Dutch display labels for figure headers (keys/filenames stay English).
VAR_NL = {
    "Fertility": "geboortes",
    "mortality": "sterftes",
    "internal_immigration": "interne immigratie",
    "internal_emigration": "interne emigratie",
}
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
    """Dutch representation label, wrapped on spaces for the rotated/side headers."""
    return REP_NL.get(rep, str(rep).replace("_", " ")).replace(" ", "\n")


# --- report colour theme -------------------------------------------------------------
TEXTCOL = "#34444A"
CRISIS_SHADE = "#D5D5D5"   # gray3
# distinct, on-brand categorical colours for the clusters (groups ordered by size):
# maincol1 (blue), pal2col3 (terracotta), pal1col2 (teal-green), then extra palette tints.
CLUSTER_COLORS = ["#4B6C7A", "#D18955", "#75C4AF", "#A5A059", "#71A3B8", "#795032",
                  "#8ED2EE", "#4E7E71"]


def _cluster_color(i):
    return CLUSTER_COLORS[int(i) % len(CLUSTER_COLORS)]


def compute_variable_grid(X):
    """{representation: {algorithm: canonical labels}} for one variable's series."""
    fam = bc.feature_families(X)
    reps = bc.representations(fam)
    grid = {}
    for rep_name, S in reps.items():
        grid[rep_name] = {algo: ca.canonicalize(fit(S, K, seed=0))
                          for algo, fit in tc.ALGOS.items()}
    return grid


# --------------------------------------------------------------------------- figures
def plot_map_grid(gdf, nis_codes, labels_grid, out_path, variable=""):
    """Choropleth small-multiples: rows = representation, cols = algorithm."""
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

    fig, axes = plt.subplots(len(reps), len(algos),
                             figsize=(fig_w, fig_h), squeeze=False)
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
    fig.suptitle(f"Clusterkaarten -- {VAR_NL.get(variable, variable)}  "
                 f"(rijen: representatie, kolommen: algoritme; groepen op grootte geordend)",
                 fontsize=13, color=TEXTCOL)
    fig.subplots_adjust(left=0.04, right=0.995, bottom=bot_in / fig_h,
                        top=1 - top_in / fig_h, wspace=0.01, hspace=0.04)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_timeseries_grid(X, labels_grid, out_path, variable=""):
    """Per-cluster median+IQR trajectories, rows = representation, cols = algorithm.

    Every cell plots the *same* variable series (mean over feature channels); only the
    cluster colouring differs, so you can read how each representation x algorithm splits
    the actual trajectories. Crisis windows (2015, 2020-21) are shaded.
    """
    reps = list(labels_grid)
    algos = list(next(iter(labels_grid.values())))

    series = X.mean(axis=2)                       # (n, T) mean over channels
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
    fig.suptitle(f"Tijdreeksen per cluster -- {VAR_NL.get(variable, variable)}  "
                 f"(rijen: representatie, kolommen: algoritme; mediaan + IQR, "
                 f"crisisperiodes gearceerd)", fontsize=13, color=TEXTCOL)
    fig.subplots_adjust(bottom=0.06, top=0.94, wspace=0.12, hspace=0.14)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- driver
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variable", default="all",
                        help="variable key, comma list, or 'all' "
                             f"({', '.join(VARIABLES)})")
    parser.add_argument("--out", default=os.path.join(_DIR, "figs", "by_variable"),
                        help="output directory for figures")
    parser.add_argument("--shapefile",
                        default=os.path.join(_ROOT, "belgium_municipalities_shape",
                                             "gemeenten_refnis_2025.geojson"))
    parser.add_argument("--nis-codes",
                        default=os.path.join(_ROOT, "notebooks", "refnis_codes_new.txt"))
    parser.add_argument("--no-maps", action="store_true",
                        help="skip the choropleth grids (no geopandas needed)")
    args = parser.parse_args()

    if args.variable == "all":
        variables = list(VARIABLES)
    else:
        variables = [v.strip() for v in args.variable.split(",") if v.strip()]
        unknown = [v for v in variables if v not in VARIABLES]
        if unknown:
            raise ValueError(f"Unknown variable(s): {unknown}. Available: {list(VARIABLES)}, all")

    os.makedirs(args.out, exist_ok=True)

    grids, X_by_var = {}, {}
    for var in variables:
        X = b.load_series(VARIABLES[var])
        X_by_var[var] = X
        grids[var] = compute_variable_grid(X)
        print(f"== {var}  n={X.shape[0]} T={X.shape[1]} F={X.shape[2]}  "
              f"reps={list(grids[var])} ==")

    for var in variables:
        ts = plot_timeseries_grid(X_by_var[var], grids[var],
                                  os.path.join(args.out, f"timeseries_grid__{var}.png"),
                                  variable=var)
        print(f"Saved time-series grid [{var}] -> {ts}")

    if not args.no_maps:
        try:
            gdf = vc._load_geodata(args.shapefile)
            for var in variables:
                n_samples = len(X_by_var[var])
                nis_codes = vc._load_nis_codes(args.nis_codes, n_samples)
                mp = plot_map_grid(gdf, nis_codes, grids[var],
                                   os.path.join(args.out, f"maps_grid__{var}.png"),
                                   variable=var)
                print(f"Saved map grid [{var}] -> {mp}")
        except Exception as exc:
            print(f"Skipped map grids ({exc}). Re-run with geopandas, or pass --no-maps.")


if __name__ == "__main__":
    main()
