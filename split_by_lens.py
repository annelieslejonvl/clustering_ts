"""Split-view figure per (variable x lens): the optimal-algorithm cluster **map** on the
left, the matching per-channel **time series** on the right.

Reorganises the existing overviews (which laid out every representation x algorithm in a
grid, see overview_by_variable.py / overview_by_age_category.py) into one self-contained
panel per perspective:

    LEFT   choropleth of Flanders coloured by the clusters of ONE (feature_set, lens),
           using the OPTIMAL algorithm for that pair -- the highest-silhouette algorithm in
           scores_by_rep_feature_algo.csv (optimal_algorithm.optimal_map).
    RIGHT  one subplot per channel (age band / household / origin group); inside each,
           the K clusters as median line + IQR band over the years, crisis windows shaded.

Clusters are canonicalised by size (group 0 = largest) so map and time-series colours match.
The partition is fit exactly like the score table -- bc.representations(fam)[lens] fed to
tc.ALGOS[algo] at K=bc.K -- so the "optimal" choice corresponds to the drawn clusters.

numpy + pandas + matplotlib (+ geopandas for the maps), reusing the existing modules.

Usage:
    python clustering_ts/split_by_lens.py                       # 3 validated flows x 3 lenses
    python clustering_ts/split_by_lens.py --feature births
    python clustering_ts/split_by_lens.py --lens level,trend
    python clustering_ts/split_by_lens.py --no-maps             # time-series column only
    python clustering_ts/split_by_lens.py --selection ablation --out figs/by_lens_ablation
"""
import argparse
import importlib.util
import math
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
oa = _load("optimal_algorithm", "optimal_algorithm.py")
pa = _load("preprocessing_ablation", "preprocessing_ablation.py")

K = bc.K
# A partition is only drawn if it has at least this many non-empty clusters; combined with
# optimal_algorithm.MIN_CLUSTER_SIZE this is the ">=3 clusters, >=10 per cluster" rule.
MIN_CLUSTERS = 3

# Perspectives drawn by default: the three validated near-orthogonal lenses plus the
# crisis-response lenses (crisis2015, crisis2020, recovery). all_combined is excluded --
# it is a concatenation, not a single interpretable perspective.
LENSES = ("level", "trend", "volatility", "crisis2015", "crisis2020", "recovery")
# Default variables = the validated flows in behavioural_profiles.
DEFAULT_FEATURES = ("births", "deaths", "internal_immigration", "internal_emigration",
                    "external_immigration")

# --- report colour theme (shared with overview_by_variable) --------------------------
TEXTCOL = "#34444A"
CRISIS_SHADE = "#D5D5D5"
CLUSTER_COLORS = ["#4B6C7A", "#D18955", "#75C4AF", "#A5A059", "#71A3B8", "#795032",
                  "#8ED2EE", "#4E7E71"]

NL_VAR = {
    "births": "geboortes",
    "deaths": "sterftes",
    "internal_immigration": "interne immigratie",
    "internal_emigration": "interne emigratie",
    "external_immigration": "externe immigratie",
}
NL_LENS = {"level": "niveau", "trend": "trend", "volatility": "volatiliteit",
           "crisis2015": "crisis 2015", "crisis2020": "crisis 2020", "recovery": "herstel"}

# normed_demography column prefix per feature set, to recover human channel names in order.
_PREFIX = {
    "births": "togivebirth",
    "deaths": "overlijden",
    "internal_immigration": "interneemigratie",
    "internal_emigration": "interneemigratie",
    "external_immigration": "immigratie",
    "external_emigration": "emigratie",
}


def _cluster_color(i):
    return CLUSTER_COLORS[int(i) % len(CLUSTER_COLORS)]


def channel_names(feature_set, n_channels):
    """Ordered channel labels for a feature set, read from normed_demography.csv.

    Falls back to ch0..chN if the file is absent or the count does not match."""
    prefix = _PREFIX.get(feature_set)
    path = os.path.join(_ROOT, "normed_demography.csv")
    if prefix and os.path.exists(path):
        cols = pd.read_csv(path, nrows=0).columns
        names = [c[len(prefix) + 1:].replace("_norm", "")
                 for c in cols if c.startswith(prefix)]
        if len(names) == n_channels:
            return [n.replace("_", " ") for n in names]
    return [f"ch{i}" for i in range(n_channels)]


def ablation_map():
    """{(feature_set, lens): (preprocessing, algorithm)} from the recommended ablation CSV."""
    path = os.path.join(_DIR, "data", "cluster_labels", "preprocessing_ablation_recommended.csv")
    rec = pd.read_csv(path)
    return {
        (r.flow, r.representation): (r.choice, r.algorithm)
        for r in rec.itertuples(index=False)
    }


# --------------------------------------------------------------------------- figure
def _add_map(fig, gs_cell, gdf, nis_codes, labels, n_samples, aspect):
    """Draw the choropleth in a nested gridspec that pins the map to its own aspect,
    vertically centred, so there is no wasted axes whitespace around it."""
    # Height the map should occupy to match its data aspect at the cell's width.
    cell_pos = gs_cell.get_position(fig)
    cell_w_in = cell_pos.width * fig.get_size_inches()[0]
    cell_h_in = cell_pos.height * fig.get_size_inches()[1]
    map_h_in = min(cell_h_in, cell_w_in / aspect)
    pad = max((cell_h_in - map_h_in) / 2.0, 1e-3)
    inner = gs_cell.subgridspec(3, 1, height_ratios=[pad, map_h_in, pad], hspace=0.0)
    ax = fig.add_subplot(inner[1])

    map_gdf, _ = vc._align_geodata(gdf, labels, n_samples, nis_codes)
    map_gdf = map_gdf[map_gdf.geometry.notna()].copy()
    map_gdf["cluster_color"] = [_cluster_color(v) for v in map_gdf["cluster"]]
    map_gdf.plot(color=map_gdf["cluster_color"], linewidth=0.15, edgecolor="#eeeeee", ax=ax)
    bounds = map_gdf.total_bounds
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])
    ax.set_axis_off()
    return ax


def _add_timeseries(fig, gs_cell, X, names, labels, nrows, ncols):
    """Per-channel median+IQR-per-cluster small multiples inside the right cell."""
    years = np.arange(b.BASE_YEAR, b.BASE_YEAR + X.shape[1])
    inner = gs_cell.subgridspec(nrows, ncols, hspace=0.45, wspace=0.28)
    axes = []
    for ci, name in enumerate(names):
        r, c = divmod(ci, ncols)
        ax = fig.add_subplot(inner[r, c])
        axes.append(ax)
        for (cs, ce) in b.CRISIS_WINDOWS:
            ax.axvspan(cs - 0.4, ce + 0.4, color=CRISIS_SHADE, alpha=0.6, linewidth=0)
        for cl in range(K):
            grp = X[labels == cl][:, :, ci]
            if len(grp) == 0:
                continue
            med = np.median(grp, axis=0)
            q25, q75 = np.percentile(grp, [25, 75], axis=0)
            col = _cluster_color(cl)
            ax.fill_between(years, q25, q75, color=col, alpha=0.15, linewidth=0)
            ax.plot(years, med, color=col, linewidth=1.6)
        ax.set_title(name, fontsize=8.5, color=TEXTCOL)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5)
        ax.tick_params(labelsize=7, colors=TEXTCOL)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    return axes


def plot_split(X, names, labels, algo, feature_set, lens, out_path,
               gdf=None, nis_codes=None, draw_map=True, note=""):
    """One split-view figure: optimal-algorithm map (left) + per-channel time series (right)."""
    F = len(names)
    ncols = min(4, F) if F > 6 else min(3, F)
    nrows = math.ceil(F / ncols)
    ts_w = ncols * 3.0
    ts_h = nrows * 2.25

    if draw_map and gdf is not None:
        ref_gdf, _ = vc._align_geodata(gdf, labels, len(labels), nis_codes)
        ref_gdf = ref_gdf[ref_gdf.geometry.notna()]
        aspect = vc._map_aspect(ref_gdf)
        map_w = min(ts_h * aspect, 0.6 * ts_w, 6.5)
        map_w = max(map_w, 3.2)
    else:
        aspect, map_w = None, 0.0

    top_in, bot_in = 0.85, 0.7
    fig_w = map_w + ts_w
    fig_h = ts_h + top_in + bot_in
    fig = plt.figure(figsize=(fig_w, fig_h))
    if draw_map and gdf is not None:
        outer = fig.add_gridspec(1, 2, width_ratios=[map_w, ts_w], wspace=0.06,
                                 left=0.01, right=0.99,
                                 bottom=bot_in / fig_h, top=1 - top_in / fig_h)
        _add_map(fig, outer[0], gdf, nis_codes, labels, len(labels), aspect)
        ts_cell = outer[1]
    else:
        outer = fig.add_gridspec(1, 1, left=0.06, right=0.99,
                                 bottom=bot_in / fig_h, top=1 - top_in / fig_h)
        ts_cell = outer[0]

    _add_timeseries(fig, ts_cell, X, names, labels, nrows, ncols)

    counts = np.bincount(labels, minlength=K)
    handles = [plt.Line2D([0], [0], color=_cluster_color(i), lw=2.5,
                          label=f"groep {i} (n={int(counts[i])})") for i in range(K)]
    fig.legend(handles=handles, loc="lower center", ncol=K, fontsize=9, frameon=True,
               labelcolor=TEXTCOL)
    title = (f"{NL_VAR.get(feature_set, feature_set)} — {NL_LENS.get(lens, lens)}"
             f"   (optimaal algoritme: {algo}; kaart links, tijdreeks per kanaal rechts, "
             f"mediaan + IQR)")
    if note:
        title += f"\n[{note}]"
    fig.suptitle(title, fontsize=12.5, color=TEXTCOL)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature", default=",".join(DEFAULT_FEATURES),
                    help=f"comma-separated feature sets (default: {', '.join(DEFAULT_FEATURES)})")
    ap.add_argument("--lens", default=",".join(LENSES),
                    help=f"comma-separated lenses (default: {', '.join(LENSES)})")
    ap.add_argument("--out", default=os.path.join(_DIR, "figs", "by_lens"))
    ap.add_argument("--selection", choices=["score", "ablation"], default="score",
                    help=("score = optimaal algoritme uit scores_by_rep_feature_algo.csv; "
                          "ablation = aanbevolen voorbewerking + algoritme uit "
                          "preprocessing_ablation_recommended.csv"))
    ap.add_argument("--shapefile",
                    default=os.path.join(_ROOT, "belgium_municipalities_shape",
                                         "gemeenten_refnis_2025.geojson"))
    ap.add_argument("--nis-codes",
                    default=os.path.join(_ROOT, "notebooks", "refnis_codes_new.txt"))
    ap.add_argument("--no-maps", action="store_true", help="time-series column only")
    args = ap.parse_args()

    features = [f.strip() for f in args.feature.split(",") if f.strip()]
    lenses = [l.strip() for l in args.lens.split(",") if l.strip()]
    unknown_f = [f for f in features if f not in b.FEATURE_SETS]
    if unknown_f:
        raise ValueError(f"Unknown feature set(s): {unknown_f}. Available: {list(b.FEATURE_SETS)}")

    os.makedirs(args.out, exist_ok=True)
    optimal = oa.optimal_map()
    recommended = ablation_map() if args.selection == "ablation" else {}

    gdf = None
    if not args.no_maps:
        try:
            gdf = vc._load_geodata(args.shapefile)
        except Exception as exc:
            print(f"Maps disabled ({exc}). Continuing with time-series only.")

    for fs in features:
        X = b.load_series(b.FEATURE_SETS[fs])
        names = channel_names(fs, X.shape[2])
        fam = bc.feature_families(X)
        reps = bc.representations(fam)
        n_samples = X.shape[0]
        nis_codes = (vc._load_nis_codes(args.nis_codes, n_samples)
                     if gdf is not None else None)
        for lens in lenses:
            if lens not in reps:
                print(f"  skip {fs} x {lens}: no such representation")
                continue
            algo = optimal.get((fs, lens))
            prep = "robust"
            S = reps[lens]
            if args.selection == "ablation":
                prep, algo = recommended.get((fs, lens), (prep, algo))
                S = pa.build_representation(X, lens, prep)
            if algo not in tc.ALGOS:
                algo = next(iter(tc.ALGOS))  # score table missing this pair -> first algo
                print(f"  {fs} x {lens}: not in score table, falling back to {algo}")
            labels = ca.canonicalize(tc.ALGOS[algo](S, K, seed=0))
            counts = np.bincount(labels, minlength=K)
            n_clusters = int((counts > 0).sum())
            smallest = int(counts[counts > 0].min())
            # optimal_map returns the best admissible algorithm (>= MIN_CLUSTERS clusters,
            # every cluster >= MIN_CLUSTER_SIZE) for the group, or -- when no algorithm
            # clears the threshold -- the least-bad (largest-minimum-cluster) fallback. The
            # fallback is still drawn, but annotated as an exception so the near-miss is
            # explicit (only case: external_immigration x volatility, KMeans, smallest = 9).
            note = ""
            if smallest < oa.MIN_CLUSTER_SIZE or n_clusters < MIN_CLUSTERS:
                note = (f"uitzondering: geen partitie met {MIN_CLUSTERS} clusters van "
                        f"elk >= {oa.MIN_CLUSTER_SIZE}; beste is {algo}, kleinste cluster "
                        f"n={smallest}")
            if args.selection == "ablation":
                note = f"aanbevolen voorbewerking: {prep}" + (f"; {note}" if note else "")
            out = os.path.join(args.out, f"{fs}__{lens}.png")
            plot_split(X, names, labels, algo, fs, lens, out,
                       gdf=gdf, nis_codes=nis_codes, draw_map=gdf is not None, note=note)
            tag = f"  [i] {note}" if note else ""
            combo = f"{prep}+{algo}" if args.selection == "ablation" else algo
            print(f"{fs:22s} {lens:11s} -> {combo:24s} (min n={smallest})  {out}{tag}")

    print(f"\nsplit-view figures -> {args.out}")


if __name__ == "__main__":
    main()
