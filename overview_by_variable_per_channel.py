"""Per-channel time-series grids, but clustered on the WHOLE feature group.

``overview_by_variable.py`` fixes one variable (feature group), clusters on that group's
behavioural representations (level, trend, volatility, ...) x algorithm (KMeans, GMM, Ward,
Spectral), and draws a single time-series grid in which every cell collapses the channels via
``X.mean(axis=2)``. That mean hides the age/household structure of the flow.

This script keeps the *same* group-level clustering (identical partitions, so the maps in
``overview_by_variable.py`` still describe them), but replaces the one collapsed panel with
ONE time-series grid per channel: for each channel (age band / household type) it plots that
channel's median + IQR per cluster, laid out rows = representation, cols = algorithm. So you
get, per variable, the by_variable picture drawn separately for every age category — while the
clusters themselves are still defined on the full group.

By default the algorithm columns are COMBINED into the single optimal algorithm per
representation, chosen by highest ``silhouette`` in ``optimal_algorithm.py`` (the same
numbers as the scores_by_rep_feature_algo_*.tex tables) — so each representation row shows
one panel, from whichever algorithm (Ward, KMeans, ...) fits that representation best.
Pass ``--all-algos`` to fall back to the full representation x algorithm grid.

Output:
    figs/by_variable_per_channel/<variable>/timeseries_grid__<variable>__<channel>__optimal.png
    figs/by_variable_per_channel/<variable>/timeseries_grid__<variable>__<channel>.png  (--all-algos)

Usage:
    python clustering_ts/overview_by_variable_per_channel.py
    python clustering_ts/overview_by_variable_per_channel.py --all-algos
    python clustering_ts/overview_by_variable_per_channel.py --variable Fertility
    python clustering_ts/overview_by_variable_per_channel.py --variable mortality,internal_emigration
"""
import argparse
import importlib.util
import os

import matplotlib
matplotlib.use("Agg")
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


# Reuse the by_variable clustering + theme wholesale so partitions match exactly.
ov = _load("overview_by_variable", "overview_by_variable.py")
oa = _load("optimal_algorithm", "optimal_algorithm.py")
b = ov.b
K = ov.K

# Display variable -> score-table feature_set key (baseline_traditional.FEATURE_SETS).
# external_emigration is not in the performance table; it falls back to a default algorithm.
_FEATURE_SET = {
    "Fertility": "births",
    "mortality": "deaths",
    "internal_immigration": "internal_immigration",
    "internal_emigration": "internal_emigration",
    "external_immigration": "external_immigration",
    "external_emigration": "external_emigration",
}
_DEFAULT_ALGO = "KMeans"

# Variable -> data file. Extends overview_by_variable.VARIABLES (4 groups) with the two
# external-migration flows, which live in FEATURE_SETS but are not wired into by_variable.
VARIABLES = dict(ov.VARIABLES,
                 external_immigration="ts_matrix_immigr_normed.csv",
                 external_emigration="ts_matrix_emigr_normed.csv")

# Dutch display labels for figure headers (English keys/filenames stay).
VAR_NL = dict(ov.VAR_NL,
              external_immigration="externe immigratie",
              external_emigration="externe emigratie")

# Feature group -> normed_demography column prefix, to recover ordered channel names.
_PREFIX = {
    "Fertility": "togivebirth",
    "mortality": "overlijden",
    "internal_immigration": "interneimmigratie",
    "internal_emigration": "interneemigratie",
    "external_immigration": "immigratie",
    "external_emigration": "emigratie",
}


def channel_names(variable, n_channels):
    """Ordered channel labels for a variable, read from normed_demography.csv.

    Falls back to ch0..chN if the file/prefix is missing or the count does not match."""
    prefix = _PREFIX.get(variable)
    path = os.path.join(_ROOT, "normed_demography.csv")
    if prefix and os.path.exists(path):
        cols = pd.read_csv(path, nrows=0).columns
        names = [c[len(prefix) + 1:].replace("_norm", "")
                 for c in cols if c.startswith(prefix)]
        if len(names) == n_channels:
            return names
    return [f"ch{i}" for i in range(n_channels)]


def plot_channel_grid(X, labels_grid, channel_idx, channel_name, out_path, variable=""):
    """Time-series grid (rows = representation, cols = algorithm) for ONE channel.

    Cluster colouring comes from the group-level ``labels_grid``; only the plotted series is
    restricted to ``channel_idx``. Crisis windows (2015, 2020-21) are shaded."""
    reps = list(labels_grid)
    algos = list(next(iter(labels_grid.values())))

    series = X[:, :, channel_idx]                 # (n, T) single channel
    years = np.arange(b.BASE_YEAR, b.BASE_YEAR + X.shape[1])

    fig, axes = plt.subplots(len(reps), len(algos),
                             figsize=(3.4 * len(algos), 2.6 * len(reps)),
                             squeeze=False, sharex=True)
    for r, rep in enumerate(reps):
        for c, algo in enumerate(algos):
            ax = axes[r][c]
            labels = labels_grid[rep][algo]
            for (cs, ce) in b.CRISIS_WINDOWS:
                ax.axvspan(cs - 0.4, ce + 0.4, color=ov.CRISIS_SHADE, alpha=0.6, linewidth=0)
            for cl in range(K):
                grp = series[labels == cl]
                if len(grp) == 0:
                    continue
                med = np.median(grp, axis=0)
                q25, q75 = np.percentile(grp, [25, 75], axis=0)
                col = ov._cluster_color(cl)
                ax.fill_between(years, q25, q75, color=col, alpha=0.15, linewidth=0)
                ax.plot(years, med, color=col, linewidth=1.8)
            ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5)
            ax.tick_params(labelsize=7, colors=ov.TEXTCOL)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if r == 0:
                ax.set_title(algo, fontsize=12, color=ov.TEXTCOL)
            if c == 0:
                ax.set_ylabel(ov._rep_nl(rep), fontsize=9, fontweight="bold",
                              linespacing=0.9, color=ov.TEXTCOL)
    handles = [plt.Line2D([0], [0], color=ov._cluster_color(i), lw=2, label=f"groep {i}")
               for i in range(K)]
    fig.legend(handles=handles, loc="lower center", ncol=K, fontsize=9, frameon=True,
               labelcolor=ov.TEXTCOL)
    chan_disp = str(channel_name).replace("_", " ")
    fig.suptitle(f"Tijdreeksen per cluster -- {VAR_NL.get(variable, variable)} · "
                 f"{chan_disp}  (clustering op de hele groep; rijen: representatie, "
                 f"kolommen: algoritme; mediaan + IQR, crisisperiodes gearceerd)",
                 fontsize=12, color=ov.TEXTCOL)
    fig.subplots_adjust(bottom=0.06, top=0.94, wspace=0.12, hspace=0.14)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_channel_optimal(X, labels_grid, algo_by_rep, channel_idx, channel_name,
                         out_path, variable="", ncols=3):
    """Compact grid of time-series panels for ONE channel: one cell per representation,
    each drawn from that representation's OPTIMAL algorithm (``algo_by_rep[rep]``).

    Same per-cluster median + IQR as ``plot_channel_grid``, but the algorithm dimension is
    collapsed to the best-silhouette choice; panels are tiled into a ``ncols``-wide grid
    (instead of one tall column) and the chosen algorithm is annotated per cell.

    ``all_combined`` is dropped: it stacks every representation into one vector and adds no
    channel-level insight beyond the individual lenses."""
    reps = [r for r in labels_grid if r != "all_combined"]
    ncols = max(1, min(ncols, len(reps)))
    nrows = int(np.ceil(len(reps) / ncols))

    series = X[:, :, channel_idx]                 # (n, T) single channel
    years = np.arange(b.BASE_YEAR, b.BASE_YEAR + X.shape[1])

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(3.4 * ncols, 2.5 * nrows),
                             squeeze=False, sharex=True)
    flat = axes.flatten()
    for r, rep in enumerate(reps):
        ax = flat[r]
        algo = algo_by_rep[rep]
        labels = labels_grid[rep][algo]
        for (cs, ce) in b.CRISIS_WINDOWS:
            ax.axvspan(cs - 0.4, ce + 0.4, color=ov.CRISIS_SHADE, alpha=0.6, linewidth=0)
        for cl in range(K):
            grp = series[labels == cl]
            if len(grp) == 0:
                continue
            med = np.median(grp, axis=0)
            q25, q75 = np.percentile(grp, [25, 75], axis=0)
            col = ov._cluster_color(cl)
            ax.fill_between(years, q25, q75, color=col, alpha=0.15, linewidth=0)
            ax.plot(years, med, color=col, linewidth=1.8)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5)
        ax.tick_params(labelsize=7, colors=ov.TEXTCOL)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        # representation as the panel title, chosen algorithm annotated inside the cell
        ax.set_title(ov.REP_NL.get(rep, str(rep).replace("_", " ")),
                     fontsize=9, fontweight="bold", color=ov.TEXTCOL)
        ax.text(0.98, 0.95, algo, transform=ax.transAxes, ha="right", va="top",
                fontsize=8, fontweight="bold", color=ov.TEXTCOL,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.8))
    for ax in flat[len(reps):]:               # blank any unused cells
        ax.set_axis_off()
    handles = [plt.Line2D([0], [0], color=ov._cluster_color(i), lw=2, label=f"groep {i}")
               for i in range(K)]
    fig.legend(handles=handles, loc="lower center", ncol=K, fontsize=9, frameon=True,
               labelcolor=ov.TEXTCOL)
    chan_disp = str(channel_name).replace("_", " ")
    fig.suptitle(f"{VAR_NL.get(variable, variable)} · {chan_disp}  "
                 f"(optimaal algoritme o.b.v. silhouette; mediaan + IQR)",
                 fontsize=11, color=ov.TEXTCOL, y=0.995)
    fig.subplots_adjust(left=0.05, right=0.995, bottom=0.09, top=0.91,
                        wspace=0.1, hspace=0.24)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variable", default="all",
                        help="variable key, comma list, or 'all' "
                             f"({', '.join(VARIABLES)})")
    parser.add_argument("--out",
                        default=os.path.join(_DIR, "figs", "by_variable_per_channel"))
    parser.add_argument("--all-algos", action="store_true",
                        help="draw the full representation x algorithm grid instead of "
                             "combining to the optimal algorithm per representation")
    parser.add_argument("--ncols", type=int, default=3,
                        help="columns in the compact optimal-algorithm grid (default 3)")
    args = parser.parse_args()

    if args.variable == "all":
        variables = list(VARIABLES)
    else:
        variables = [v.strip() for v in args.variable.split(",") if v.strip()]
        unknown = [v for v in variables if v not in VARIABLES]
        if unknown:
            raise ValueError(f"Unknown variable(s): {unknown}. "
                             f"Available: {list(VARIABLES)}, all")

    optimal = None if args.all_algos else oa.optimal_map()

    for var in variables:
        X = b.load_series(VARIABLES[var])
        grid = ov.compute_variable_grid(X)          # group-level clustering, once per variable
        names = channel_names(var, X.shape[2])
        var_dir = os.path.join(args.out, var)
        os.makedirs(var_dir, exist_ok=True)
        print(f"== {var}  n={X.shape[0]} T={X.shape[1]} channels={X.shape[2]} ==")

        if args.all_algos:
            for ci, name in enumerate(names):
                out = os.path.join(var_dir, f"timeseries_grid__{var}__{name}.png")
                plot_channel_grid(X, grid, ci, name, out, variable=var)
                print(f"  channel {name:16s} -> {out}")
            continue

        # Combine to the optimal (best-silhouette) algorithm per representation.
        feature_set = _FEATURE_SET.get(var, var)
        algo_by_rep = {rep: optimal.get((feature_set, rep), _DEFAULT_ALGO) for rep in grid}
        chosen = ", ".join(f"{rep}:{algo}" for rep, algo in algo_by_rep.items())
        print(f"  optimal algo per representation -> {chosen}")
        for ci, name in enumerate(names):
            out = os.path.join(var_dir, f"timeseries_grid__{var}__{name}__optimal.png")
            plot_channel_optimal(X, grid, algo_by_rep, ci, name, out,
                                 variable=var, ncols=args.ncols)
            print(f"  channel {name:16s} -> {out}")


if __name__ == "__main__":
    main()
