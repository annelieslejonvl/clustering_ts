"""Per-channel (per-age-group / per-category) cluster time-series, per lens.

The existing ``*__timeseries_grid.png`` collapses every channel into one line via
``X.mean(axis=2)`` -- so the age/household/origin structure of a flow is invisible and the
mean is dominated by the largest-magnitude channels (see visualize_clusters.py:402). This
script keeps that dimension: for a (feature_set, lens, algorithm) it clusters on the lens
representation and then, per cluster, draws ONE median line per channel (age band /
household type / origin group), so you can read how each age group moves inside each cluster.

Two deliverables:

  MAIN     -- for each feature set x lens, use the OPTIMAL algorithm (highest silhouette in
              the by-representation performance table, i.e. the same numbers as
              scores_by_rep_feature_algo_*.tex) and draw the per-channel grid. One figure
              per (feature_set, lens); chosen algo in the title.
              Index of winners -> data/cluster_labels/optimal_algorithm_by_lens.csv.
  APPENDIX -- the same per-channel grid for EVERY (feature_set, lens, algorithm) combination.

k is selected per (lens, algorithm) in [MIN_K..MAX_K] by stability, matching export_profiles.

numpy + pandas + matplotlib only; reuses baseline_traditional / behavioral_clustering /
multiview_clustering / trend_clustering.

Usage:
    python clustering_ts/per_channel_grids.py                 # main + appendix, 3 flows
    python clustering_ts/per_channel_grids.py --no-appendix   # main only
    python clustering_ts/per_channel_grids.py --feature births,internal_immigration
"""
import argparse
import importlib.util
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_DIR)


def _load(mod, fname):
    spec = importlib.util.spec_from_file_location(mod, os.path.join(_DIR, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


b = _load("b", "baseline_traditional.py")
bh = _load("bh", "behavioral_clustering.py")
mv = _load("mv", "multiview_clustering.py")
tc = _load("tc", "trend_clustering.py")
oa = _load("oa", "optimal_algorithm.py")

# The three validated, near-orthogonal lenses (crisis_resp excluded: too noisy to stand alone).
LENSES = ("level", "trend", "volatility")
# Default feature sets = the validated flows in behavioural_profiles.
DEFAULT_FEATURES = ("births", "internal_immigration", "external_immigration")
MIN_K, MAX_K = 3, 6

# normed_demography column prefix per feature set, to recover human channel names in order.
_PREFIX = {
    "births": "togivebirth",
    "internal_immigration": "interneemigratie",
    "internal_emigration": "interneemigratie",
    "external_immigration": "immigratie",
    "external_emigration": "emigratie",
}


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
            return names
    return [f"ch{i}" for i in range(n_channels)]


def _is_age(name):
    return any(ch.isdigit() for ch in name) or "plus" in name


def channel_style(names):
    """Age bands -> viridis gradient (solid); non-age categories -> distinct dashed lines."""
    age = [n for n in names if _is_age(n)]
    cat = [n for n in names if not _is_age(n)]
    grad = plt.cm.viridis(np.linspace(0.05, 0.9, max(len(age), 1)))
    cat_c = plt.cm.tab10(np.linspace(0, 1, 10))
    style = {}
    ai = ci = 0
    for n in names:
        if _is_age(n):
            style[n] = dict(color=grad[ai], linestyle="-", linewidth=1.7)
            ai += 1
        else:
            style[n] = dict(color=cat_c[ci % 10], linestyle="--", linewidth=1.6)
            ci += 1
    return style


def select_k(S, fit_fn):
    """Pick k in [MIN_K..MAX_K] maximising subsample stability, degenerate-guarded.

    Returns (k, labels, stability)."""
    n = S.shape[0]
    min_size = max(3, int(0.03 * n))
    cand = {}
    for k in range(MIN_K, MAX_K + 1):
        lab = fit_fn(S, k, seed=0)
        counts = np.bincount(lab, minlength=k)
        if counts.min() == 0:
            continue
        stab, _ = tc.stability(S, k, fit_fn)
        cand[k] = (lab, stab, int(counts.min()))
    clean = {k: v for k, v in cand.items() if v[2] >= min_size}
    pool = clean or cand
    if not pool:                       # degenerate everywhere: fall back to k=MIN_K
        lab = fit_fn(S, MIN_K, seed=0)
        return MIN_K, lab, 0.0
    best_k = max(pool, key=lambda k: pool[k][1] if clean else pool[k][2])
    lab, stab, _ = pool[best_k]
    return best_k, lab, stab


def _order_by_size(labels, k):
    """Cluster ids ordered by descending membership (stable colour/position across panels)."""
    counts = np.bincount(labels, minlength=k)
    return list(np.argsort(-counts))


def plot_grid(X, names, labels, k, out_path, title):
    """One subplot per cluster; inside each, one median line per channel over the years."""
    order = _order_by_size(labels, k)
    style = channel_style(names)
    years = np.arange(b.BASE_YEAR, b.BASE_YEAR + X.shape[1])
    fig_w, fig_h = 3.4 * k, 3.2
    fig, axes = plt.subplots(1, k, figsize=(fig_w, fig_h), squeeze=False, sharey=True)
    axes = axes[0]
    for pos, cl in enumerate(order):
        ax = axes[pos]
        members = X[labels == cl]
        for (cs, ce) in b.CRISIS_WINDOWS:
            ax.axvspan(cs - 0.4, ce + 0.4, color="#bbbbbb", alpha=0.25, linewidth=0)
        for ci, name in enumerate(names):
            med = np.median(members[:, :, ci], axis=0)
            ax.plot(years, med, label=name, **style[name])
        ax.set_title(f"cluster {pos + 1} (n={int((labels == cl).sum())})", fontsize=9)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("mediaan rate (per capita)")
    # one shared legend of channels
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=min(len(names), 7),
               fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature", default=",".join(DEFAULT_FEATURES),
                    help="comma-separated feature sets (default: the 3 validated flows)")
    ap.add_argument("--out", default=os.path.join(_DIR, "figs", "per_channel"))
    ap.add_argument("--no-appendix", action="store_true", help="main figures only")
    args = ap.parse_args()

    features = [f.strip() for f in args.feature.split(",") if f.strip()]
    main_dir = os.path.join(args.out, "main")
    app_dir = os.path.join(args.out, "appendix")
    os.makedirs(main_dir, exist_ok=True)
    if not args.no_appendix:
        os.makedirs(app_dir, exist_ok=True)

    optimal = oa.optimal_map()          # (feature_set, lens) -> best-silhouette algorithm
    winners = []
    for fs in features:
        X = b.load_series(b.FEATURE_SETS[fs])
        names = channel_names(fs, X.shape[2])
        V = mv.views(X)
        for lens in LENSES:
            S = V[lens]
            # evaluate every algorithm, keep its best-k partition + stability
            per_algo = {}
            for algo, fit_fn in tc.ALGOS.items():
                k, lab, stab = select_k(S, fit_fn)
                per_algo[algo] = (k, lab, stab)
                if not args.no_appendix:
                    plot_grid(X, names, lab, k,
                              os.path.join(app_dir, f"{fs}__{lens}__{algo}.png"),
                              f"{fs} — {lens} — {algo} (k={k}, stab={stab:.2f})")
            # optimal algorithm = highest silhouette in the by-representation table;
            # fall back to best subsample-ARI stability if the lens is absent there.
            best_algo = optimal.get((fs, lens))
            if best_algo not in per_algo:
                best_algo = max(per_algo, key=lambda a: per_algo[a][2])
            k, lab, stab = per_algo[best_algo]
            plot_grid(X, names, lab, k,
                      os.path.join(main_dir, f"{fs}__{lens}.png"),
                      f"{fs} — {lens} — OPTIMAAL: {best_algo} "
                      f"(silhouette-tabel; k={k}, stab={stab:.2f})")
            winners.append(dict(feature_set=fs, lens=lens, optimal_algorithm=best_algo,
                                k=k, stability=round(stab, 3),
                                **{f"stab_{a}": round(per_algo[a][2], 3) for a in tc.ALGOS}))
            print(f"{fs:22s} {lens:11s} -> {best_algo:8s} k={k} stab={stab:.2f}")

    idx = pd.DataFrame(winners)
    idx_path = os.path.join(_DIR, "data", "cluster_labels", "optimal_algorithm_by_lens.csv")
    os.makedirs(os.path.dirname(idx_path), exist_ok=True)
    idx.to_csv(idx_path, index=False)
    print(f"\nmain figures -> {main_dir}")
    if not args.no_appendix:
        print(f"appendix figures -> {app_dir}")
    print(f"optimal-algorithm index -> {idx_path}")


if __name__ == "__main__":
    main()
