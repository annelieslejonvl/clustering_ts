"""Full preprocessing grid and optimum figures.

This script keeps every candidate in the comparison pool:

    flow x representation x smoothing x transform x reduction x algorithm

and selects four optima per (flow, representation):

    opt_silhouette, opt_coherence, opt_stability, opt_mixed

The mixed score follows the agreed weighting:

    0.50 * stability_ari + 0.35 * coherence + 0.15 * silhouette

Outputs:
    data/cluster_labels/preprocessing_option_grid.csv
    data/cluster_labels/preprocessing_optima.csv
    data/cluster_labels/preprocessing_optima.tex
    data/cluster_labels/preprocessing_optimum_labels.csv
    figs/preprocessing_optima/*_{maps,timeseries}_grid.png
"""
import argparse
import importlib.util
import os

import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_DIR)
_OUT_CSV = os.path.join(_DIR, "data", "cluster_labels")


def _load(mod, fname):
    spec = importlib.util.spec_from_file_location(mod, os.path.join(_DIR, fname))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


b = _load("baseline_traditional", "baseline_traditional.py")
bc = _load("behavioral_clustering", "behavioral_clustering.py")
tc = _load("trend_clustering", "trend_clustering.py")
prep = _load("preprocessing_ablation", "preprocessing_ablation.py")
vc = _load("visualize_clusters", "visualize_clusters.py")
sbl = _load("split_by_lens", "split_by_lens.py")

K = bc.K
MIN_CLUSTER_SIZE = prep.MIN_CLUSTER_SIZE
MIN_CLUSTERS = 3
MIXED_WEIGHTS = {"stability_ari": 0.50, "coherence": 0.35, "silhouette": 0.15}

SELECTIONS = {
    "opt_silhouette": "silhouette",
    "opt_coherence": "coherence",
    "opt_stability": "stability_ari",
    "opt_mixed": "mixed_score",
}


def _split_arg(value, valid=None):
    items = [item.strip() for item in value.split(",") if item.strip()]
    if items == ["all"] and valid is not None:
        return list(valid)
    if valid is not None:
        unknown = [item for item in items if item not in valid]
        if unknown:
            raise ValueError(f"Unknown value(s): {unknown}. Available: {list(valid)}, all")
    return items


def canonicalize(labels):
    labels = np.asarray(labels)
    order = [lab for lab, _ in sorted(
        ((lab, int(np.sum(labels == lab))) for lab in np.unique(labels)),
        key=lambda kv: -kv[1])]
    remap = {lab: new for new, lab in enumerate(order)}
    return np.array([remap[lab] for lab in labels], dtype=int)


def _admissible(sizes):
    nonzero = [int(s) for s in sizes if int(s) > 0]
    return len(nonzero) >= MIN_CLUSTERS and min(nonzero) >= MIN_CLUSTER_SIZE


def _stability(M, fit_fn, n_boot=20, frac=0.9, seed=0):
    rng = np.random.default_rng(seed)
    ref = fit_fn(M, K, seed=0)
    n = M.shape[0]
    aris = []
    for it in range(n_boot):
        idx = rng.choice(n, size=int(frac * n), replace=False)
        lab = fit_fn(M[idx], K, seed=it + 1)
        aris.append(b.adjusted_rand_index(ref[idx], lab))
    return float(np.mean(aris)), float(np.std(aris))


def _reduce(S, reduction):
    if not np.isfinite(S).all():
        return S, S.shape[1], np.nan
    if reduction == "full":
        return S, S.shape[1], 1.0
    if reduction != "pca90":
        raise ValueError(f"Unknown reduction: {reduction}")
    centered = S - S.mean(0, keepdims=True)
    if not np.isfinite(centered).all() or np.allclose(centered.var(0).sum(), 0.0):
        return S, S.shape[1], 1.0
    scores, n_comp, kept = prep.pca_reduce(S, var_keep=0.90)
    return scores, n_comp, kept


def build_matrix(X, representation, smoothing, transform, reduction):
    Xp = prep.SMOOTHERS[smoothing](X)
    S = prep.build_representation(Xp, representation, transform)
    return _reduce(S, reduction)


def evaluate_grid(features, representations, smoothers, transforms, reductions, n_boot):
    rows = []
    for flow in features:
        X = b.load_series(b.FEATURE_SETS[flow])
        for representation in representations:
            allowed_smoothers = smoothers if representation in prep.SMOOTHED_REPS else ["none"]
            for smoothing in allowed_smoothers:
                for transform in transforms:
                    for reduction in reductions:
                        try:
                            S, n_features, retained_variance = build_matrix(
                                X, representation, smoothing, transform, reduction)
                        except Exception as exc:
                            S, n_features, retained_variance = None, np.nan, np.nan
                            build_error = f"build_error: {exc}"
                        else:
                            build_error = None

                        if build_error or S is None or not np.isfinite(S).all():
                            status = build_error or "invalid_matrix"
                            for algorithm in tc.ALGOS:
                                rows.append({
                                    "flow": flow,
                                    "representation": representation,
                                    "smoothing": smoothing,
                                    "transform": transform,
                                    "reduction": reduction,
                                    "algorithm": algorithm,
                                    "k": K,
                                    "n_features": n_features,
                                    "retained_variance": retained_variance,
                                    "silhouette": np.nan,
                                    "coherence": np.nan,
                                    "stability_ari": np.nan,
                                    "stability_sd": np.nan,
                                    "mixed_score": np.nan,
                                    "sizes": [],
                                    "min_cluster_size": 0,
                                    "admissible": False,
                                    "eval_status": status,
                                })
                            print(
                                f"{flow:22s} {representation:12s} smoothing={smoothing:5s} "
                                f"transform={transform:12s} reduction={reduction}  [{status}]"
                            )
                            continue

                        for algorithm, fit in tc.ALGOS.items():
                            labels = fit(S, K, seed=0)
                            sizes = np.bincount(labels, minlength=K).astype(int).tolist()
                            stab, stab_sd = _stability(S, fit, n_boot=n_boot)
                            silhouette = b.silhouette(S, labels)
                            coherence = bc.coherence(S, labels)
                            mixed = (
                                MIXED_WEIGHTS["stability_ari"] * stab
                                + MIXED_WEIGHTS["coherence"] * coherence
                                + MIXED_WEIGHTS["silhouette"] * silhouette
                            )
                            rows.append({
                                "flow": flow,
                                "representation": representation,
                                "smoothing": smoothing,
                                "transform": transform,
                                "reduction": reduction,
                                "algorithm": algorithm,
                                "k": K,
                                "n_features": int(n_features),
                                "retained_variance": round(float(retained_variance), 3),
                                "silhouette": float(silhouette),
                                "coherence": float(coherence),
                                "stability_ari": float(stab),
                                "stability_sd": float(stab_sd),
                                "mixed_score": float(mixed),
                                "sizes": sizes,
                                "min_cluster_size": int(min(sizes)),
                                "admissible": bool(_admissible(sizes)),
                                "eval_status": "ok",
                            })
                        print(
                            f"{flow:22s} {representation:12s} smoothing={smoothing:5s} "
                            f"transform={transform:12s} reduction={reduction}"
                        )
    return pd.DataFrame(rows)


def select_optima(candidates):
    rows = []
    group_cols = ["flow", "representation"]
    for (flow, representation), group in candidates.groupby(group_cols, sort=False):
        admissible = group[group["admissible"]]
        pool = admissible if len(admissible) else group
        for selection, metric in SELECTIONS.items():
            metric_pool = pool[pd.notna(pool[metric])]
            if len(metric_pool) and len(admissible):
                win = metric_pool.loc[metric_pool[metric].idxmax()]
                basis = f"max {metric} among admissible"
            elif len(metric_pool):
                win = metric_pool.loc[metric_pool[metric].idxmax()]
                basis = f"no admissible candidate; max {metric}"
            else:
                win = pool.loc[pool["min_cluster_size"].idxmax()]
                basis = "no admissible candidate; largest minimum cluster"
            row = win.to_dict()
            row["selection"] = selection
            row["selection_metric"] = metric
            row["selection_basis"] = basis
            rows.append(row)
    cols = [
        "flow", "representation", "selection", "selection_metric",
        "smoothing", "transform", "reduction", "algorithm", "k", "n_features",
        "retained_variance", "silhouette", "coherence", "stability_ari",
        "stability_sd", "mixed_score", "sizes", "min_cluster_size",
        "admissible", "selection_basis",
    ]
    return pd.DataFrame(rows)[cols]


def _latex_optima(optima, path):
    show = optima.copy()
    for col in ["silhouette", "coherence", "stability_ari", "stability_sd", "mixed_score"]:
        show[col] = show[col].map(lambda v: f"{float(v):.3f}")
    show = show.rename(columns={
        "flow": "flow",
        "representation": "rep.",
        "selection": "optimum",
        "smoothing": "smooth",
        "transform": "transf.",
        "reduction": "red.",
        "algorithm": "alg.",
        "silhouette": "sil.",
        "coherence": "coh.",
        "stability_ari": "stab.",
        "mixed_score": "mixed",
        "min_cluster_size": "min n",
    })
    keep = [
        "flow", "rep.", "optimum", "smooth", "transf.", "red.", "alg.",
        "sil.", "coh.", "stab.", "mixed", "sizes", "min n", "admissible",
    ]
    caption = (
        "Optimale preprocessing en algoritme per flow en representatie. "
        "Optima worden gekozen op silhouette, coherence, stabiliteit of de gemengde score "
        r"$0.50 \cdot$ stabiliteit $+ 0.35 \cdot$ coherence $+ 0.15 \cdot$ silhouette. "
        rf"Alleen kandidaten met minstens {MIN_CLUSTERS} clusters en minimaal "
        rf"{MIN_CLUSTER_SIZE} gemeenten per cluster zijn toelaatbaar."
    )
    latex = show[keep].to_latex(
        index=False,
        escape=True,
        longtable=True,
        caption=caption,
        label="tab:preprocessing-optima",
    )
    with open(path, "w") as fh:
        fh.write(latex)


def labels_for_optima(optima):
    labels = {}
    cache = {}
    for row in optima.itertuples(index=False):
        key_x = row.flow
        if key_x not in cache:
            cache[key_x] = b.load_series(b.FEATURE_SETS[key_x])
        S, _, _ = build_matrix(
            cache[key_x],
            row.representation,
            row.smoothing,
            row.transform,
            row.reduction,
        )
        lab = tc.ALGOS[row.algorithm](S, K, seed=0)
        labels[(row.flow, row.representation, row.selection)] = canonicalize(lab)
    return labels


def write_label_csv(labels, n_samples, path):
    data = {"muni_index": np.arange(n_samples)}
    for (flow, rep, selection), lab in labels.items():
        data[f"{flow}__{rep}__{selection}"] = lab
    pd.DataFrame(data).to_csv(path, index=False)


def make_figures(optima, labels, out_dir, shapefile, nis_codes_path, no_maps):
    """Write one by_lens_ablation-style split-view figure per optimum row.

    Output layout matches ``split_by_lens.plot_split``: map on the left, one time-series
    panel per channel on the right, same cluster colours and legend.
    """
    os.makedirs(out_dir, exist_ok=True)
    gdf = None
    if not no_maps:
        gdf = vc._load_geodata(shapefile)

    x_cache, names_cache, nis_cache = {}, {}, {}
    out_paths = []
    for row in optima.itertuples(index=False):
        key = (row.flow, row.representation, row.selection)
        if key not in labels:
            continue
        if row.flow not in x_cache:
            X = b.load_series(b.FEATURE_SETS[row.flow])
            x_cache[row.flow] = X
            names_cache[row.flow] = sbl.channel_names(row.flow, X.shape[2])
            nis_cache[row.flow] = (
                vc._load_nis_codes(nis_codes_path, X.shape[0]) if gdf is not None else None
            )

        selection_dir = os.path.join(out_dir, row.selection)
        os.makedirs(selection_dir, exist_ok=True)
        out_path = os.path.join(selection_dir, f"{row.flow}__{row.representation}.png")
        note = (
            f"{row.selection.replace('_', ' ')}; voorbewerking: "
            f"smoothing={row.smoothing}, transform={row.transform}, reductie={row.reduction}; "
            f"sil={float(row.silhouette):.3f}, coh={float(row.coherence):.3f}, "
            f"stab={float(row.stability_ari):.3f}, mixed={float(row.mixed_score):.3f}"
        )
        if not bool(row.admissible):
            note += (
                f"; uitzondering: kleinste cluster n={int(row.min_cluster_size)} "
                f"(< {MIN_CLUSTER_SIZE})"
            )

        out_paths.append(sbl.plot_split(
            x_cache[row.flow],
            names_cache[row.flow],
            labels[key],
            row.algorithm,
            row.flow,
            row.representation,
            out_path,
            gdf=gdf,
            nis_codes=nis_cache[row.flow],
            draw_map=gdf is not None,
            note=note,
        ))
    return out_paths


def main():
    parser = argparse.ArgumentParser()
    all_reps = list(bc.representations(bc.feature_families(
        b.load_series(next(iter(b.FEATURE_SETS.values()))))))
    parser.add_argument("--feature", default="all", help="feature key, comma list, or all")
    parser.add_argument("--representations", default="all", help="representation comma list or all")
    parser.add_argument("--smoothing", default="all", help="none,ma3,sg5p2 or all")
    parser.add_argument("--transforms", default="all", help="transform comma list or all")
    parser.add_argument("--reductions", default="full,pca90", help="full,pca90 or subset")
    parser.add_argument("--stability-boot", type=int, default=20)
    parser.add_argument("--reuse-candidates", action="store_true")
    parser.add_argument("--figures-only", action="store_true",
                        help="read preprocessing_optima.csv and regenerate only figures")
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--no-maps", action="store_true")
    parser.add_argument("--out", default=os.path.join(_DIR, "figs", "preprocessing_optima"))
    parser.add_argument("--shapefile", default=os.path.join(
        _ROOT, "belgium_municipalities_shape", "gemeenten_refnis_2025.geojson"))
    parser.add_argument("--nis-codes", default=os.path.join(
        _ROOT, "notebooks", "refnis_codes_new.txt"))
    args = parser.parse_args()

    features = _split_arg(args.feature, b.FEATURE_SETS)
    representations = _split_arg(args.representations, all_reps)
    smoothers = _split_arg(args.smoothing, prep.SMOOTHERS)
    transforms = _split_arg(args.transforms, prep.TRANSFORMS)
    reductions = _split_arg(args.reductions, ["full", "pca90"])

    os.makedirs(_OUT_CSV, exist_ok=True)
    candidates_path = os.path.join(_OUT_CSV, "preprocessing_option_grid.csv")
    optima_path = os.path.join(_OUT_CSV, "preprocessing_optima.csv")
    latex_path = os.path.join(_OUT_CSV, "preprocessing_optima.tex")
    labels_path = os.path.join(_OUT_CSV, "preprocessing_optimum_labels.csv")

    if args.figures_only:
        optima = pd.read_csv(optima_path)
    elif args.reuse_candidates and os.path.exists(candidates_path):
        candidates = pd.read_csv(candidates_path)
        optima = select_optima(candidates)
        optima.to_csv(optima_path, index=False)
        _latex_optima(optima, latex_path)
    else:
        candidates = evaluate_grid(
            features, representations, smoothers, transforms, reductions,
            n_boot=args.stability_boot)
        candidates.to_csv(candidates_path, index=False)
        optima = select_optima(candidates)
        optima.to_csv(optima_path, index=False)
        _latex_optima(optima, latex_path)

    labels = labels_for_optima(optima)
    n_samples = len(next(iter(labels.values()))) if labels else 0
    write_label_csv(labels, n_samples, labels_path)

    if not args.figures_only:
        print(f"Wrote full option grid -> {candidates_path}")
        print(f"Wrote optima table     -> {optima_path}")
        print(f"Wrote LaTeX table      -> {latex_path}")
    else:
        print(f"Read optima table      -> {optima_path}")
    print(f"Wrote optimum labels   -> {labels_path}")

    if not args.skip_figures:
        paths = make_figures(
            optima, labels, args.out, args.shapefile, args.nis_codes, args.no_maps)
        for path in paths:
            print(f"Saved figure          -> {path}")


if __name__ == "__main__":
    main()
