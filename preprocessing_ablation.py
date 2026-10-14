"""Preprocessing ablation: does smoothing (level/trend) or PCA reduction help?

This is an *evidence check*, deliberately separate from the production grid. It does not
touch ``rebuild_scores`` / ``scores_by_rep_feature_algo.csv`` / the score tables / the
figures, so the 6-lens x 5-flow significance framework is left intact. It answers, in the
same "we don't assume richer == better, we test it" spirit as ``baseline_features.py`` and
``behavioral_clustering.py``, two questions:

  SMOOTHING (level & trend only)
      Smoothing the raw series before extracting a descriptor is only defensible for
      descriptors that estimate a *slowly varying* quantity. That is exactly ``level``
      (pre-crisis mean) and ``trend`` (13-year slope): denoising the year-on-year wiggle
      should sharpen a level/slope estimate. It is the *wrong* move for ``volatility`` (the
      wiggle IS the signal), ``crisis2015`` / ``crisis2020`` (a smoother spreads a sharp
      shock across neighbouring years and shrinks it) and ``recovery`` (an endpoint jump).
      So we smooth only level and trend, with a centred moving average and a Savitzky-Golay
      filter, and measure whether the resulting partition is better separated / more stable,
      and how far it moves from the unsmoothed baseline (ARI).

  PCA (dimension reduction)
      ``all_combined`` concatenates six robust-scaled families -> up to 6*F correlated
      columns (78 for external immigration). PCA replaces them with the few orthogonal
      directions that carry the variance. We reduce each representation to the leading
      components that retain >= VAR_KEEP of the variance and check whether clustering on the
      compact score matrix matches or beats clustering on the full matrix. Low-dimensional
      families (e.g. deaths, F=2) are expected to be unchanged -- that is honest evidence,
      not a bug.

  SCALING / TRANSFORM
      The production scaling is winsorise + median/MAD (``robust``). We compare five
      alternatives: ``asinh`` (heavy-tail compression instead of clipping), ``rank``
      (distribution-free Gaussianised ranks), ``size_regress`` (partial log-population out of
      every descriptor), ``shrink`` (empirical-Bayes shrinkage of the rates toward the common
      rate, weighted by population) and ``clr`` (centred-log-ratio across the channel axis --
      the correct geometry for compositional age structure). ``shrink`` and ``size_regress``
      target the documented size artifact (volatility ~ inverse population); each row also
      reports ``pop_coherence`` -- how much of log-population the partition explains -- so a
      transform that genuinely de-sizes the clusters shows up as a drop in that column while
      holding silhouette/stability. Population is reconstructed in ``population.py`` (the 12
      post-2025-fusion municipalities summed from their pre-fusion constituents).

For every (flow, representation, preprocessing) cell we fit *all* algorithms in
``trend_clustering.ALGOS`` and keep the best admissible one (smallest cluster >=
``MIN_CLUSTER_SIZE``), mirroring ``optimal_algorithm.py`` so the ablation is directly
comparable to the production selection. ``ari_vs_baseline`` compares that winner to the
winner of the corresponding un-preprocessed cell.

numpy + pandas only (population.py builds its cache with geopandas once, up front). Writes:
    data/cluster_labels/preprocessing_ablation_{smoothing,pca,transform}.csv
    preprocessing_ablation_{smoothing,pca,transform}.tex
"""
import importlib.util
import os

import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))
_OUT_CSV = os.path.join(_DIR, "data", "cluster_labels")


def _load(mod, fname):
    spec = importlib.util.spec_from_file_location(mod, os.path.join(_DIR, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


b = _load("baseline_traditional", "baseline_traditional.py")
tc = _load("trend_clustering", "trend_clustering.py")
bc = _load("behavioral_clustering", "behavioral_clustering.py")
pop = _load("population", "population.py")

K = bc.K                                    # fixed k=3, as in the production grid
MIN_CLUSTER_SIZE = 10                       # admissibility rule (see optimal_algorithm.py)

POP_YEARLY = pop.load()                      # (n, 13) population per municipality-year
LOGPOP = np.log(POP_YEARLY.mean(1))          # (n,) size covariate for the diagnostic/regression


# ------------------------------------------------------------------- smoothers (numpy)
def moving_average(X, window=3):
    """Centred moving average along the time axis, reflect-padded to keep length T and
    avoid the edge shrink of a zero-padded convolution."""
    half = window // 2
    Xp = np.pad(X, ((0, 0), (half, half), (0, 0)), mode="reflect")
    out = np.empty_like(X, dtype=float)
    for i in range(X.shape[1]):
        out[:, i, :] = Xp[:, i:i + window, :].mean(1)
    return out


def savitzky_golay(X, window=5, poly=2):
    """Savitzky-Golay filter along the time axis (local least-squares polynomial), pure
    numpy. Interior points use the centre-tap of the SG kernel; the two boundary windows
    are fitted once and the polynomial is evaluated at the true boundary offsets
    (equivalent to scipy's ``mode='interp'``)."""
    n, T, F = X.shape
    window = min(window, T if T % 2 else T - 1)     # must be odd and <= T
    if window % 2 == 0:
        window -= 1
    poly = min(poly, window - 1)
    half = window // 2
    z = np.arange(-half, half + 1)
    A = np.vander(z, poly + 1, increasing=True)     # (window, poly+1)
    H = np.linalg.pinv(A)                            # (poly+1, window)
    out = np.empty_like(X, dtype=float)

    c0 = H[0]                                        # value at centre offset 0
    for i in range(half, T - half):
        out[:, i, :] = np.tensordot(X[:, i - half:i + half + 1, :], c0, axes=([1], [0]))

    def _edge(win, offsets):                         # win: (n, window, F)
        coef = np.tensordot(win, H, axes=([1], [1]))       # (n, F, poly+1)
        for gi, d in offsets:
            powers = d ** np.arange(poly + 1)              # (poly+1,)
            out[:, gi, :] = np.tensordot(coef, powers, axes=([2], [0]))

    _edge(X[:, :window, :], [(i, i - half) for i in range(half)])
    _edge(X[:, T - window:, :], [(i, i - (T - 1 - half)) for i in range(T - half, T)])
    return out


SMOOTHERS = {
    "none": lambda X: X,
    "ma3": lambda X: moving_average(X, window=3),
    "sg5p2": lambda X: savitzky_golay(X, window=5, poly=2),
}
SMOOTHED_REPS = ["level", "trend"]           # the only descriptors smoothing is valid for


# ------------------------------------------------------------------------- PCA (numpy)
def pca_reduce(S, var_keep=0.90, max_comp=None):
    """Project the (already robust-scaled) matrix S onto the leading principal components
    that retain >= ``var_keep`` of the variance (>= 2 components). Returns (scores, r,
    retained_variance_fraction)."""
    Sc = S - S.mean(0, keepdims=True)
    U, sv, Vt = np.linalg.svd(Sc, full_matrices=False)
    var = sv ** 2
    ratio = var / var.sum()
    cum = np.cumsum(ratio)
    r = int(np.searchsorted(cum, var_keep) + 1)
    r = max(2, min(r, Vt.shape[0]))
    if max_comp is not None:
        r = min(r, max_comp)
    scores = Sc @ Vt[:r].T
    return scores, r, float(cum[r - 1])


# ---------------------------------------------------- scaling / transform alternatives
# Each transform yields the final matrix clustered for one (flow, representation). Two act
# on the raw series X (before the descriptor is computed), the rest on the descriptor
# matrix M (replacing the baseline robust scaling). The baseline is ``bc.scaled`` =
# robust-scale(winsorize(M)).
def _robust_z(M):
    med = np.median(M, 0)
    mad = np.median(np.abs(M - med), 0) * 1.4826
    mad[mad == 0] = 1.0
    return (M - med) / mad


def asinh_scale(M):
    """Heavy-tail alternative to winsorizing: arcsinh in robust (MAD) units -- linear near
    the centre, logarithmic in the tails -- then re-standardised. Compresses the big-city
    tail structurally instead of clipping it at the 1/99th percentile."""
    return b._robust_scale(np.arcsinh(_robust_z(M)))


def _rankdata(a):
    """Average ranks (ties shared), scipy-free."""
    a = np.asarray(a, float)
    sorter = np.argsort(a, kind="mergesort")
    inv = np.empty(len(a), int); inv[sorter] = np.arange(len(a))
    a_sorted = a[sorter]
    obs = np.r_[True, a_sorted[1:] != a_sorted[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], len(a)]
    return 0.5 * (count[dense] + count[dense - 1] + 1)


def _norm_ppf(p):
    """Standard-normal quantile (Acklam's rational approximation), scipy-free."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    bb = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
          6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    p = np.clip(p, 1e-12, 1 - 1e-12)
    plow, phigh = 0.02425, 1 - 0.02425
    x = np.empty_like(p)
    lo, hi = p < plow, p > phigh
    mid = ~(lo | hi)
    q = np.sqrt(-2 * np.log(p[lo]))
    x[lo] = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = np.sqrt(-2 * np.log(1 - p[hi]))
    x[hi] = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p[mid] - 0.5; r = q * q
    x[mid] = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((bb[0]*r+bb[1])*r+bb[2])*r+bb[3])*r+bb[4])*r+1)
    return x


def rank_gauss(M):
    """Distribution-free: replace each column by its Gaussianised rank. Discards everything
    except order, so a partition that survives it does not depend on tail magnitudes."""
    n = M.shape[0]
    out = np.empty_like(M, float)
    for j in range(M.shape[1]):
        out[:, j] = _norm_ppf((_rankdata(M[:, j]) - 0.5) / n)
    return out


def size_regress(M):
    """Partial log-population out of every descriptor column (residuals of an OLS on
    [1, log pop]), then robust-scale. Explicitly removes the size-linear component."""
    A = np.column_stack([np.ones_like(LOGPOP), LOGPOP])
    beta, *_ = np.linalg.lstsq(A, M, rcond=None)
    return b._robust_scale(M - A @ beta)


def eb_shrink(X):
    """Empirical-Bayes (Fay-Herriot) shrinkage of the per-capita rates toward the
    cross-sectional mean, per (year, channel). A municipality's rate has sampling variance
    ~ rate/pop (Poisson count over a population denominator), so small municipalities -- the
    ones whose noise drives the volatility size artifact -- are shrunk hardest toward the
    common rate; big municipalities are left essentially untouched."""
    n, T, F = X.shape
    out = X.astype(float).copy()
    for t in range(T):
        p = np.maximum(POP_YEARLY[:, t], 1.0)
        for c in range(F):
            r = X[:, t, c]
            s2 = np.maximum(r, 0) / p                 # per-municipality sampling variance
            m = r.mean()
            tau2 = max(0.0, r.var() - s2.mean())      # between-municipality variance
            B = tau2 / (tau2 + s2) if tau2 > 0 else np.zeros_like(r)
            out[:, t, c] = m + B * (r - m)
    return out


def clr(X, eps=None):
    """Centred-log-ratio transform across the channel axis: the age/category channels of a
    flow are a composition (they partition the flow's total), so clustering on raw Euclidean
    magnitudes uses the wrong geometry. CLR re-expresses each municipality-year as log-shares
    relative to its own geometric mean. Changes the reading from 'how many' to 'what mix'."""
    Xp = X.astype(float)
    if eps is None:
        posmin = Xp[Xp > 0].min() if (Xp > 0).any() else 1e-6
        eps = 0.5 * posmin
    L = np.log(Xp + eps)
    return L - L.mean(axis=2, keepdims=True)


# transform -> (stage, fn). "M": applied to the descriptor matrix (replaces bc.scaled).
# "X": applied to the raw series, then the descriptor is recomputed and robust-scaled.
TRANSFORMS = {
    "robust":       ("M", bc.scaled),          # baseline (production scaling)
    "asinh":        ("M", asinh_scale),
    "rank":         ("M", rank_gauss),
    "size_regress": ("M", size_regress),
    "shrink":       ("X", eb_shrink),
    "clr":          ("X", clr),
}


def _raw_descriptor(fam, rep):
    """Unscaled descriptor matrix for ``rep``. ``all_combined`` is the column-stack of the
    six raw families; since the scalers act per column, ``bc.scaled`` of this equals the
    production ``bc.combined`` (scale-each-then-concatenate)."""
    if rep == bc.REPRESENTATION_NAME:
        return np.column_stack([fam[f] for f in fam])
    return fam[rep]


PCA_LABEL = "pca90"
SMOOTHING_LABELS = ["ma3", "sg5p2"]      # valid only for level/trend (see SMOOTHED_REPS)

# ---------------------------------------------------- composable preprocessing pipelines
# A preprocessing is a composition of (at most) one step per stage, applied in order:
#   series (reshapes the raw series X)  ->  scaling (reshapes the descriptor matrix M)
#   ->  reduction (dimensionality). The nine single techniques are the one-step points of
# this space (e.g. shrink = series:shrink; pca90 = reduction:pca90), so the pipeline grid is
# a strict superset and ``build_representation`` stays backward-compatible with every label.
SERIES_STEPS = {
    "none": lambda X: X,
    "ma3": lambda X: moving_average(X, 3),
    "sg5p2": lambda X: savitzky_golay(X, 5, 2),
    "shrink": eb_shrink,
    "clr": clr,
}
SCALING_STEPS = {
    "robust": bc.scaled,
    "asinh": asinh_scale,
    "rank": rank_gauss,
    "size_regress": size_regress,
}
REDUCTION_STEPS = {"none": None, "pca90": lambda S: pca_reduce(S)[0]}


def pipeline_label(series, scaling, reduction):
    """Canonical '+'-joined label; defaults (none/robust/none) are implicit -> 'robust'."""
    parts = [s for s in (series if series != "none" else "",
                         scaling if scaling != "robust" else "",
                         reduction if reduction != "none" else "") if s]
    return "+".join(parts) if parts else "robust"


def parse_pipeline(label):
    """Inverse of ``pipeline_label``: 'ma3+size_regress+pca90' -> (series, scaling, reduction)."""
    series, scaling, reduction = "none", "robust", "none"
    for tok in label.split("+"):
        if tok in SERIES_STEPS and tok != "none":
            series = tok
        elif tok in SCALING_STEPS:
            scaling = tok
        elif tok in REDUCTION_STEPS and tok != "none":
            reduction = tok
        else:
            raise ValueError(f"unknown pipeline token '{tok}' in '{label}'")
    return series, scaling, reduction


def build_pipeline(X, rep, series, scaling, reduction):
    """Compose series -> scaling -> reduction into the final clustered matrix."""
    M = _raw_descriptor(bc.feature_families(SERIES_STEPS[series](X)), rep)
    S = SCALING_STEPS[scaling](M)
    if reduction != "none":
        S = REDUCTION_STEPS[reduction](S)
    return S


def build_representation(X, rep, prep):
    """Final clustered matrix for (flow, rep) under *any* preprocessing label -- a single
    technique (``robust``/``asinh``/.../``pca90``/``ma3``) or a composite pipeline
    (``shrink+size_regress``, ``clr+pca90``, ...). Deterministic (fixed SVD / seed), so
    ``split_by_lens.py`` can rebuild whichever partition the recommendation selected."""
    return build_pipeline(X, rep, *parse_pipeline(prep))


# ---------------------------------------------------------------- partition selection
def best_partition(S):
    """Winner across tc.ALGOS by admissible silhouette, mirroring optimal_algorithm.py.

    Returns dict(algorithm, labels, silhouette, stability_ari, sizes, min_cluster_size,
    admissible). If no algorithm yields a partition whose smallest cluster has >=
    MIN_CLUSTER_SIZE members, the least-degenerate one (largest minimum cluster) is kept
    and flagged admissible=False."""
    cand = []
    for algo, fit in tc.ALGOS.items():
        lab = fit(S, K, seed=0)
        sizes = np.bincount(lab, minlength=K).astype(int)
        cand.append({
            "algorithm": algo,
            "labels": lab,
            "silhouette": b.silhouette(S, lab),
            "sizes": sizes.tolist(),
            "min_cluster_size": int(sizes.min()),
        })
    ok = [c for c in cand if c["min_cluster_size"] >= MIN_CLUSTER_SIZE]
    if ok:
        win = max(ok, key=lambda c: c["silhouette"]); win["admissible"] = True
    else:
        win = max(cand, key=lambda c: c["min_cluster_size"]); win["admissible"] = False
    stab, _ = tc.stability(S, K, tc.ALGOS[win["algorithm"]])
    win["stability_ari"] = stab
    return win


def _row(flow, rep, prep, S, base_labels):
    win = best_partition(S)
    ari = (np.nan if base_labels is None
           else b.adjusted_rand_index(base_labels, win["labels"]))
    # pop_coherence: fraction of log-population variance the partition explains. High => the
    # clusters are essentially a municipality-size ranking rather than a behavioural typology.
    pop_coh = round(bc.coherence(LOGPOP[:, None], win["labels"]), 3)
    return {
        "flow": flow, "representation": rep, "preprocessing": prep,
        "n_features": S.shape[1], "algorithm": win["algorithm"],
        "silhouette": round(win["silhouette"], 3),
        "stability_ari": round(win["stability_ari"], 3),
        "min_cluster_size": win["min_cluster_size"],
        "admissible": win["admissible"],
        "ari_vs_baseline": (np.nan if np.isnan(ari) else round(ari, 3)),
        "pop_coherence": pop_coh,
    }, win["labels"]


# --------------------------------------------------------------------------- drivers
def smoothing_ablation():
    rows = []
    for flow, filename in b.FEATURE_SETS.items():
        X = b.load_series(filename)
        for rep in SMOOTHED_REPS:
            base_labels = None
            for prep, smooth in SMOOTHERS.items():
                fam = bc.feature_families(smooth(X))
                S = bc.scaled(fam[rep])
                row, labels = _row(flow, rep, prep, S, base_labels)
                if prep == "none":
                    base_labels = labels        # baseline for the ARI of the smoothed cells
                rows.append(row)
    return add_pop_coherence_delta(pd.DataFrame(rows), "none")


def pca_ablation(var_keep=0.90):
    rows = []
    for flow, filename in b.FEATURE_SETS.items():
        X = b.load_series(filename)
        fam = bc.feature_families(X)
        for rep, S in bc.representations(fam).items():
            base_row, base_labels = _row(flow, rep, "full", S, None)
            base_row["retained_variance"] = 1.0
            rows.append(base_row)
            scores, r, kept = pca_reduce(S, var_keep=var_keep)
            pca_row, _ = _row(flow, rep, f"pca{int(var_keep * 100)}", scores, base_labels)
            pca_row["retained_variance"] = round(kept, 3)
            rows.append(pca_row)
    return add_pop_coherence_delta(pd.DataFrame(rows), "full")


def transform_ablation():
    """Scaling/transform ablation across every representation: baseline robust scaling vs
    heavy-tail (asinh), distribution-free (rank), size-partialling (size_regress),
    empirical-Bayes shrinkage (shrink) and compositional (clr). ``ari_vs_baseline`` compares
    each to the robust baseline; ``pop_coherence`` shows whether the partition is a size proxy
    (lower than baseline = the transform weakened the size artifact)."""
    rows = []
    for flow, filename in b.FEATURE_SETS.items():
        X = b.load_series(filename)
        for rep in bc.representations(bc.feature_families(X)):
            base_labels = None
            for prep in TRANSFORMS:
                S = build_representation(X, rep, prep)
                row, labels = _row(flow, rep, prep, S, base_labels)
                if prep == "robust":
                    base_labels = labels
                rows.append(row)
    return add_pop_coherence_delta(pd.DataFrame(rows), "robust")


def add_pop_coherence_delta(df, baseline_preprocessing):
    """Add the population-coherence difference against each ablation's baseline."""
    baseline = (df[df["preprocessing"] == baseline_preprocessing]
                [["flow", "representation", "pop_coherence"]]
                .rename(columns={"pop_coherence": "baseline_pop_coherence"}))
    out = df.merge(
        baseline, on=["flow", "representation"], how="left", validate="many_to_one")
    out["d_pop_coherence_vs_baseline"] = (
        out["pop_coherence"] - out["baseline_pop_coherence"]).round(3)
    return out.drop(columns=["baseline_pop_coherence"])


STAB_FLOOR = 0.5            # a stability_ari below this counts as a "dramatic" drop
MIN_SIL_GAIN = 0.01         # a preprocessing must raise silhouette by >= this over robust to
                            # count as "added value"; otherwise the original (robust) is kept
# clr changes the feature geometry (log-shares, not magnitudes) and is rank-degenerate at
# F=2 (deaths collapses to 1-D, inflating silhouette). Silhouette is only comparable within
# the same space, so clr is excluded from the silhouette-max selection and judged separately.
COMPARABLE_TRANSFORMS = ["robust", "asinh", "rank", "size_regress", "shrink"]


def recommend_transform(tr, stab_floor=STAB_FLOOR, candidates=COMPARABLE_TRANSFORMS):
    """Per (flow, representation), pick the preprocessing by the rule 'favour optimal
    silhouette unless stability dramatically drops'.

    Restricted to ``candidates`` (transforms that cluster the same magnitude descriptors, so
    silhouette is an apples-to-apples yardstick). Among admissible candidates (min cluster >=
    MIN_CLUSTER_SIZE) whose ``stability_ari`` is at least ``stab_floor``, take the highest
    silhouette. If none clears the floor, fall back to the most stable admissible candidate;
    if none is admissible, the least-degenerate one. Reports deltas against the ``robust``
    baseline so a move off baseline is legible."""
    out = []
    for (flow, rep), g in tr.groupby(["flow", "representation"], sort=False):
        g = g[g["preprocessing"].isin(candidates)]
        adm = g[g["admissible"]]
        pool = adm[adm["stability_ari"] >= stab_floor]
        if len(pool):
            win, basis = pool.loc[pool["silhouette"].idxmax()], "max-sil | stab>=floor"
        elif len(adm):
            win, basis = adm.loc[adm["stability_ari"].idxmax()], "max-stab (floor uncleared)"
        else:
            win, basis = g.loc[g["min_cluster_size"].idxmax()], "least-degenerate"
        rob = g[g["preprocessing"] == "robust"].iloc[0]
        out.append({
            "flow": flow, "representation": rep, "choice": win["preprocessing"],
            "algorithm": win["algorithm"], "silhouette": win["silhouette"],
            "stability_ari": win["stability_ari"], "pop_coherence": win["pop_coherence"],
            "d_sil_vs_robust": round(win["silhouette"] - rob["silhouette"], 3),
            "d_pop_coherence_vs_robust": round(
                win["pop_coherence"] - rob["pop_coherence"], 3),
            "d_stab_vs_robust": round(win["stability_ari"] - rob["stability_ari"], 3),
            "basis": basis,
        })
    return pd.DataFrame(out)


def candidate_preprocessings(rep):
    """Every preprocessing raced for (., rep): the six scalings, PCA, and -- for the two
    representations where smoothing is valid -- the two smoothers."""
    cands = list(TRANSFORMS) + [PCA_LABEL]
    if rep in SMOOTHED_REPS:
        cands += SMOOTHING_LABELS
    return cands


def joint_ablation():
    """Long table: one row per (flow, representation, preprocessing, algorithm) across ALL
    candidate preprocessings x every algorithm -- the full combination grid the joint
    recommender selects from. Stability (the costly bootstrap) is computed only for
    admissible partitions and for the robust baseline, since an inadmissible combination can
    only win when nothing is admissible (where the fallback uses cluster size, not stability)."""
    rows = []
    for flow, filename in b.FEATURE_SETS.items():
        X = b.load_series(filename)
        for rep in bc.representations(bc.feature_families(X)):
            for prep in candidate_preprocessings(rep):
                S = build_representation(X, rep, prep)
                for algo, fit in tc.ALGOS.items():
                    lab = fit(S, K, seed=0)
                    sizes = np.bincount(lab, minlength=K).astype(int)
                    adm = int(sizes.min()) >= MIN_CLUSTER_SIZE
                    stab = tc.stability(S, K, fit)[0] if (adm or prep == "robust") else np.nan
                    rows.append({
                        "flow": flow, "representation": rep, "preprocessing": prep,
                        "algorithm": algo, "silhouette": round(b.silhouette(S, lab), 3),
                        "stability_ari": (np.nan if np.isnan(stab) else round(stab, 3)),
                        "pop_coherence": round(bc.coherence(LOGPOP[:, None], lab), 3),
                        "min_cluster_size": int(sizes.min()), "admissible": adm,
                    })
    return pd.DataFrame(rows)


def recommend_joint(long, stab_floor=STAB_FLOOR):
    """Joint selection over the full (preprocessing x algorithm) grid, per (flow, rep):
    the rule 'favour optimal silhouette unless stability dramatically drops' applied to every
    combination at once. Among admissible combinations whose ``stability_ari`` >= ``stab_floor``
    take the highest silhouette; else the most stable admissible; else the least-degenerate.
    Deltas are versus the best admissible ``robust`` combination (the production scaling)."""
    out = []
    for (flow, rep), g in long.groupby(["flow", "representation"], sort=False):
        adm = g[g["admissible"]]
        pool = adm[adm["stability_ari"] >= stab_floor]
        if len(pool):
            win, basis = pool.loc[pool["silhouette"].idxmax()], "max-sil | stab>=floor"
        elif len(adm):
            win, basis = adm.loc[adm["stability_ari"].idxmax()], "max-stab (floor uncleared)"
        else:
            win, basis = g.loc[g["min_cluster_size"].idxmax()], "least-degenerate"
        rob = g[g["preprocessing"] == "robust"]
        rob_adm = rob[rob["admissible"]]
        ref = (rob_adm.loc[rob_adm["silhouette"].idxmax()] if len(rob_adm)
               else rob.loc[rob["silhouette"].idxmax()])
        d_stab = (np.nan if pd.isna(win["stability_ari"]) or pd.isna(ref["stability_ari"])
                  else round(win["stability_ari"] - ref["stability_ari"], 3))
        out.append({
            "flow": flow, "representation": rep, "choice": win["preprocessing"],
            "algorithm": win["algorithm"], "silhouette": win["silhouette"],
            "stability_ari": win["stability_ari"], "pop_coherence": win["pop_coherence"],
            "d_sil_vs_robust": round(win["silhouette"] - ref["silhouette"], 3),
            "d_pop_coherence_vs_robust": round(win["pop_coherence"] - ref["pop_coherence"], 3),
            "d_stab_vs_robust": d_stab, "basis": basis,
        })
    return pd.DataFrame(out)


PREP_ORDER = ["robust", "asinh", "rank", "size_regress", "shrink", "clr", "pca90", "ma3", "sg5p2"]
REP_ORDER = ["level", "trend", "volatility", "crisis2015", "crisis2020", "recovery", "all_combined"]


def _best_per_cell(jl):
    """Per (flow, rep, preprocessing): the best-admissible algorithm's silhouette (else the
    best overall, flagged inadmissible). Collapses the algorithm axis so the comparison table
    shows every preprocessing head-to-head on one silhouette number per cell."""
    rows = []
    for (flow, rep, prep), g in jl.groupby(["flow", "representation", "preprocessing"], sort=False):
        adm = g[g["admissible"]]
        w = (adm.loc[adm["silhouette"].idxmax()] if len(adm)
             else g.loc[g["silhouette"].idxmax()])
        rows.append({"flow": flow, "representation": rep, "preprocessing": prep,
                     "silhouette": w["silhouette"], "algorithm": w["algorithm"],
                     "admissible": bool(len(adm))})
    return pd.DataFrame(rows)


def preprocessing_comparison_tables(jl, path):
    """One LaTeX table per flow: rows = every single preprocessing, columns = representations,
    cell = best-admissible silhouette. The best admissible single per column is bold; a cell
    with no admissible partition carries a dagger; blanks are candidates that do not apply
    (smoothing off level/trend). Lets the reader see all preprocessing choices side by side.
    (The production recommendation may pick a *combination* not shown here; see the recommended
    table for that.)"""
    best = _best_per_cell(jl)
    winner = {}
    for (flow, rep), g in best.groupby(["flow", "representation"], sort=False):
        gad = g[g["admissible"]]
        if len(gad):
            winner[(flow, rep)] = gad.loc[gad["silhouette"].idxmax(), "preprocessing"]
    disp = {"births": "fertiliteit", "deaths": "mortaliteit",
            "internal_immigration": "interne immigratie", "internal_emigration": "interne emigratie",
            "external_immigration": "externe immigratie"}
    chunks = []
    for flow in b.FEATURE_SETS:
        sub = best[best["flow"] == flow]
        reps = [r for r in REP_ORDER if r in set(sub["representation"])]
        preps = [p for p in PREP_ORDER if p in set(sub["preprocessing"])]
        head = " & ".join(["voorbewerking"] + [r.replace("_", "\\_") for r in reps]) + " \\\\"
        body = []
        for p in preps:
            cells = [p.replace("_", "\\_")]
            for rep in reps:
                row = sub[(sub["representation"] == rep) & (sub["preprocessing"] == p)]
                if not len(row):
                    cells.append("--"); continue
                row = row.iloc[0]
                s = f"{row['silhouette']:.2f}"
                if not row["admissible"]:
                    s += "$^\\dagger$"
                if winner.get((flow, rep)) == p:
                    s = f"\\textbf{{{s}}}"
                cells.append(s)
            body.append(" & ".join(cells) + " \\\\")
        chunks.append(
            "\\begin{table}\n\\small\n"
            f"\\caption{{Silhouette per voorbewerking en representatie ({disp.get(flow, flow)}). "
            "Elke cel is de beste toegelaten silhouette over de vier algoritmen; vet = gekozen "
            "voorbewerking (gezamenlijke selectie), $^\\dagger$ = geen toegelaten partitie, "
            "-- = voorbewerking niet van toepassing.}\n"
            f"\\label{{tab:prep_compare_{flow}}}\n"
            "\\begin{tabular}{l" + "r" * len(reps) + "}\n\\toprule\n"
            + head + "\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n"
            "\\end{tabular}\n\\end{table}")
    with open(path, "w") as fh:
        fh.write("\n\n".join(chunks) + "\n")


def pipeline_candidates(rep):
    """Every (series, scaling, reduction) pipeline for a representation. Smoothing applies
    only to level/trend; everything else is the full product."""
    series = ["none", "shrink", "clr"] + (SMOOTHING_LABELS if rep in SMOOTHED_REPS else [])
    return [(s, sc, rd) for s in series for sc in SCALING_STEPS for rd in ("none", "pca90")]


def pipeline_scan():
    """Cheap pass (no bootstrap): silhouette + admissibility for every pipeline x algorithm.
    Returns (long DataFrame, {(flow, rep, pipeline): S} cache) so stability can be computed
    lazily afterwards on only the silhouette front-runners."""
    rows, cache = [], {}
    for flow, filename in b.FEATURE_SETS.items():
        X = b.load_series(filename)
        for rep in bc.representations(bc.feature_families(X)):
            for s, sc, rd in pipeline_candidates(rep):
                S = build_pipeline(X, rep, s, sc, rd)
                lab = pipeline_label(s, sc, rd)
                cache[(flow, rep, lab)] = S
                for algo, fit in tc.ALGOS.items():
                    y = fit(S, K, seed=0)
                    sizes = np.bincount(y, minlength=K)
                    rows.append({
                        "flow": flow, "representation": rep, "pipeline": lab,
                        "series": s, "scaling": sc, "reduction": rd, "algorithm": algo,
                        "n_techniques": int(s != "none") + int(sc != "robust") + int(rd != "none"),
                        "space_change": (s == "clr" or rd == "pca90"),
                        "silhouette": round(b.silhouette(S, y), 3),
                        "pop_coherence": round(bc.coherence(LOGPOP[:, None], y), 3),
                        "min_cluster_size": int(sizes.min()),
                        "admissible": bool(int(sizes.min()) >= MIN_CLUSTER_SIZE),
                    })
    return pd.DataFrame(rows), cache


def _stab(cache, stab_cache, flow, rep, pipe, algo):
    key = (flow, rep, pipe, algo)
    if key not in stab_cache:
        stab_cache[key] = tc.stability(cache[(flow, rep, pipe)], K, tc.ALGOS[algo])[0]
    return stab_cache[key]


def recommend_pipeline(scan, cache, stab_cache, stab_floor=STAB_FLOOR, subset=None):
    """Apply the rule 'max silhouette unless stability drops' over a pipeline pool, per
    (flow, rep). Walks admissible pipelines in descending silhouette, computing stability
    lazily, and takes the first clearing ``stab_floor`` (else the most stable admissible,
    else least-degenerate). ``subset`` filters the candidate pool (e.g. same-space only)."""
    out = []
    for (flow, rep), g0 in scan.groupby(["flow", "representation"], sort=False):
        g = g0 if subset is None else g0[subset(g0)]
        if not len(g):
            continue
        adm = g[g["admissible"]].sort_values("silhouette", ascending=False)
        pick, best_pass, best_any = None, None, None
        for r in adm.itertuples():
            st = _stab(cache, stab_cache, flow, rep, r.pipeline, r.algorithm)
            if best_any is None or st > best_any[1]:
                best_any = (r, st)
            if st >= stab_floor:
                best_pass = (r, st); break
        if best_pass:
            r, st, basis = *best_pass, "max-sil | stab>=floor"
        elif best_any:
            r, st, basis = *best_any, "max-stab (floor uncleared)"
        else:
            r, st, basis = g.loc[g["min_cluster_size"].idxmax()], np.nan, "least-degenerate"
        out.append({
            "flow": flow, "representation": rep, "pipeline": getattr(r, "pipeline"),
            "algorithm": getattr(r, "algorithm"), "silhouette": getattr(r, "silhouette"),
            "stability_ari": (np.nan if st != st else round(st, 3)),
            "pop_coherence": getattr(r, "pop_coherence"),
            "n_techniques": int(getattr(r, "n_techniques")),
            "space_change": bool(getattr(r, "space_change")), "basis": basis,
        })
    return pd.DataFrame(out)


def pipeline_report():
    """Does combining preprocessing techniques beat a single one? Writes the full grid, the
    best pipeline per cell (all pools), and an honest same-space single-vs-combo comparison
    (clr/PCA excluded there, so a space-change silhouette inflation cannot pose as a gain)."""
    scan, cache = pipeline_scan()
    scan.to_csv(os.path.join(_OUT_CSV, "preprocessing_pipeline_grid.csv"), index=False)
    sc = {}
    same = lambda g: ~g["space_change"]
    rec_any = recommend_pipeline(scan, cache, sc)
    rec_single = recommend_pipeline(scan, cache, sc,
                                    subset=lambda g: (g["n_techniques"] <= 1) & same(g))
    rec_combo = recommend_pipeline(scan, cache, sc,
                                   subset=lambda g: (g["n_techniques"] >= 2) & same(g))
    cmp = rec_single.merge(rec_combo, on=["flow", "representation"],
                           suffixes=("_single", "_combo"))
    cmp["d_sil"] = (cmp["silhouette_combo"] - cmp["silhouette_single"]).round(3)
    cmp["d_stab"] = (cmp["stability_ari_combo"] - cmp["stability_ari_single"]).round(3)
    rec_any.to_csv(os.path.join(_OUT_CSV, "preprocessing_pipeline_recommended.csv"), index=False)
    cmp.to_csv(os.path.join(_OUT_CSV, "preprocessing_pipeline_combo_vs_single.csv"), index=False)
    return scan, rec_any, rec_single, rec_combo, cmp


def production_recommendation(scan, cache, stab_cache):
    """The production recommendation: same-space pipeline selection (combinations allowed,
    clr/PCA excluded so no space-change silhouette artifact), with a hard Delta-silhouette
    guard -- an alternative is only eligible if its silhouette is at least the robust
    baseline's (Delta sil >= 0); anything that would *lose* separation versus robust is
    rejected and robust is kept. Among the eligible admissible pipelines the rule is then
    'max silhouette unless stability dramatically drops'. Deltas are versus the best
    admissible robust pipeline (so by construction Delta sil >= 0 wherever robust is
    admissible; the only exception is a cell where robust itself is inadmissible)."""
    same = scan[~scan["space_change"]]
    out = []
    for (flow, rep), g in same.groupby(["flow", "representation"], sort=False):
        rob = g[g["pipeline"] == "robust"]
        rob_adm = rob[rob["admissible"]]
        adm = g[g["admissible"]]
        if len(rob_adm):
            ref = rob_adm.loc[rob_adm["silhouette"].idxmax()]
            # A preprocessing is adopted only if it improves silhouette over robust by at least
            # MIN_SIL_GAIN AND is stable; otherwise the original robust is kept -- "no added
            # value => keep the original". Candidates walked in descending silhouette.
            cand = (adm[adm["silhouette"] >= ref["silhouette"] + MIN_SIL_GAIN - 1e-9]
                    .sort_values("silhouette", ascending=False))
            pick = None
            for r in cand.itertuples():
                st = _stab(cache, stab_cache, flow, rep, r.pipeline, r.algorithm)
                if st >= STAB_FLOOR:
                    pick = (r, st, "max-sil | gain>=0.01 | stab>=floor"); break
            if pick is None:                                  # nothing adds stable value -> original
                st = _stab(cache, stab_cache, flow, rep, "robust", ref["algorithm"])
                pick = (ref, st, "robust: no added value")
            r, st, basis = pick
        else:                                                 # robust inadmissible: no valid baseline
            ref = rob.loc[rob["silhouette"].idxmax()]
            cand = adm.sort_values("silhouette", ascending=False)
            best_pass, best_any = None, None
            for r in cand.itertuples():
                st = _stab(cache, stab_cache, flow, rep, r.pipeline, r.algorithm)
                if best_any is None or st > best_any[1]:
                    best_any = (r, st)
                if st >= STAB_FLOOR:
                    best_pass = (r, st); break
            if best_pass:
                r, st, basis = *best_pass, "max-sil | robust inadmissible | stab>=floor"
            elif best_any:
                r, st, basis = *best_any, "max-stab | robust inadmissible | floor uncleared"
            else:
                r, st, basis = g.loc[g["min_cluster_size"].idxmax()], np.nan, "least-degenerate"

        # Deltas-vs-robust are undefined when the choice *is* robust (it is the baseline) or
        # when robust has no admissible partition (no valid baseline) -> report "--" (NaN),
        # not a number computed against a degenerate robust partition.
        if getattr(r, "pipeline") == "robust" or len(rob_adm) == 0:
            d_sil = d_pop = d_stab = np.nan
        else:
            ref_stab = _stab(cache, stab_cache, flow, rep, "robust", ref["algorithm"])
            d_sil = round(getattr(r, "silhouette") - ref["silhouette"], 3)
            d_pop = round(getattr(r, "pop_coherence") - ref["pop_coherence"], 3)
            d_stab = (np.nan if (st != st or pd.isna(ref_stab)) else round(st - ref_stab, 3))
        out.append({
            "flow": flow, "representation": rep, "choice": getattr(r, "pipeline"),
            "algorithm": getattr(r, "algorithm"), "silhouette": getattr(r, "silhouette"),
            "stability_ari": (np.nan if st != st else round(st, 3)),
            "pop_coherence": getattr(r, "pop_coherence"),
            "d_sil_vs_robust": d_sil, "d_pop_coherence_vs_robust": d_pop,
            "d_stab_vs_robust": d_stab, "basis": basis,
        })
    return pd.DataFrame(out)


def _to_latex(df, path, caption, label):
    body = df.to_latex(index=False, escape=True, na_rep="--",
                       caption=caption, label=label, longtable=False)
    with open(path, "w") as fh:
        fh.write(body)


def main():
    os.makedirs(_OUT_CSV, exist_ok=True)
    print(f"Preprocessing ablation (k={K}, admissibility: min cluster >= {MIN_CLUSTER_SIZE})\n")

    sm = smoothing_ablation()
    sm_csv = os.path.join(_OUT_CSV, "preprocessing_ablation_smoothing.csv")
    sm.to_csv(sm_csv, index=False)
    print("== SMOOTHING (level & trend only) ==")
    print(sm.to_string(index=False), "\n")

    pc = pca_ablation()
    pc_csv = os.path.join(_OUT_CSV, "preprocessing_ablation_pca.csv")
    pc.to_csv(pc_csv, index=False)
    print("== PCA dimension reduction (all representations) ==")
    print(pc.to_string(index=False), "\n")

    tr = transform_ablation()
    tr_csv = os.path.join(_OUT_CSV, "preprocessing_ablation_transform.csv")
    tr.to_csv(tr_csv, index=False)
    print("== SCALING / TRANSFORM (asinh, rank, size_regress, shrink, clr) ==")
    print(tr.to_string(index=False), "\n")
    print("  size-artifact check: mean pop_coherence by transform "
          "(lower = clusters are less of a size proxy)")
    print(tr.groupby("preprocessing", sort=False)["pop_coherence"].mean().round(3).to_string(), "\n")

    scan, cache = pipeline_scan()
    grid_csv = os.path.join(_OUT_CSV, "preprocessing_pipeline_grid.csv")
    scan.to_csv(grid_csv, index=False)
    stab_cache = {}

    rec = production_recommendation(scan, cache, stab_cache)
    rec_csv = os.path.join(_OUT_CSV, "preprocessing_ablation_recommended.csv")
    rec.to_csv(rec_csv, index=False)
    print(f"== RECOMMENDED per (flow, representation): same-space pipeline selection "
          f"(combinations allowed, clr/PCA excluded); max silhouette unless stability_ari "
          f"< {STAB_FLOOR} ==")
    print(rec.to_string(index=False))
    print("\n  chosen pipeline tally:")
    print(rec["choice"].value_counts().to_string(), "\n")

    # exploratory: does a same-space COMBINATION beat the best same-space single technique?
    same = lambda g: ~g["space_change"]
    rec_single = recommend_pipeline(scan, cache, stab_cache,
                                    subset=lambda g: (g["n_techniques"] <= 1) & same(g))
    rec_combo = recommend_pipeline(scan, cache, stab_cache,
                                   subset=lambda g: (g["n_techniques"] >= 2) & same(g))
    cvs = rec_single.merge(rec_combo, on=["flow", "representation"], suffixes=("_single", "_combo"))
    cvs["d_sil"] = (cvs["silhouette_combo"] - cvs["silhouette_single"]).round(3)
    cvs["d_stab"] = (cvs["stability_ari_combo"] - cvs["stability_ari_single"]).round(3)
    cvs.to_csv(os.path.join(_OUT_CSV, "preprocessing_pipeline_combo_vs_single.csv"), index=False)
    recommend_pipeline(scan, cache, stab_cache).to_csv(
        os.path.join(_OUT_CSV, "preprocessing_pipeline_recommended_allpool.csv"), index=False)
    print(f"  same-space combo beats best single on silhouette: "
          f"{int((cvs['d_sil'] > 0).sum())}/{len(cvs)} "
          f"(mean d_sil {cvs['d_sil'].mean():+.3f}, mean d_stab {cvs['d_stab'].mean():+.3f})\n")

    cmp_tex = os.path.join(_DIR, "preprocessing_ablation_comparison.tex")
    preprocessing_comparison_tables(scan[scan["n_techniques"] <= 1].rename(
        columns={"pipeline": "preprocessing"}), cmp_tex)
    print(f"  wrote all-preprocessings comparison tables -> {cmp_tex}\n")

    _to_latex(sm, os.path.join(_DIR, "preprocessing_ablation_smoothing.tex"),
              "Smoothing ablation for the level and trend representations. "
              "\\texttt{ari\\_vs\\_baseline} compares each smoothed partition to the "
              "unsmoothed (\\texttt{none}) one for the same flow and representation; "
              "\\texttt{d\\_pop\\_coherence\\_vs\\_baseline} is the corresponding change "
              "in population coherence.",
              "tab:prep-smoothing")
    _to_latex(pc, os.path.join(_DIR, "preprocessing_ablation_pca.tex"),
              "PCA dimension-reduction ablation. \\texttt{pca90} clusters the leading "
              "principal components retaining $\\geq 90\\%$ variance; "
              "\\texttt{ari\\_vs\\_baseline} compares it to the full representation, and "
              "\\texttt{d\\_pop\\_coherence\\_vs\\_baseline} reports the coherence change.",
              "tab:prep-pca")
    _to_latex(tr, os.path.join(_DIR, "preprocessing_ablation_transform.tex"),
              "Scaling/transform ablation. Baseline \\texttt{robust} (winsorise + median/MAD) "
              "vs heavy-tail \\texttt{asinh}, distribution-free \\texttt{rank}, size-partialling "
              "\\texttt{size\\_regress}, empirical-Bayes \\texttt{shrink} and compositional "
              "\\texttt{clr}. \\texttt{pop\\_coherence} is the fraction of log-population variance "
              "the partition explains (lower = less of a size proxy); "
              "\\texttt{d\\_pop\\_coherence\\_vs\\_baseline} is measured against "
              "\\texttt{robust}.",
              "tab:prep-transform")
    _to_latex(rec, os.path.join(_DIR, "preprocessing_ablation_recommended.tex"),
              f"Recommended preprocessing per (flow, representation): same-space pipeline "
              f"selection -- a composition of series (none/ma3/sg5p2/shrink), scaling "
              f"(robust/asinh/rank/size\\_regress) and no dimensionality change -- giving the "
              f"highest silhouette among admissible partitions whose bootstrap stability is at "
              f"least {STAB_FLOOR} (``favour optimal silhouette unless stability dramatically "
              f"drops''). An alternative is adopted only if it genuinely improves silhouette over "
              f"the robust baseline ($\\Delta$ sil. $\\geq 0.01$) and is stable; if a preprocessing "
              f"adds no value the original (robust) is retained. clr and PCA are excluded here: they "
              f"change the feature space, so their silhouette is not comparable (judged "
              f"separately in the ablation tables).",
              "tab:prep-recommended")

    print(f"Wrote {sm_csv}\n      {pc_csv}\n      {tr_csv}\n      {grid_csv}\n      {rec_csv}\n"
          f"      preprocessing_ablation_{{smoothing,pca,transform,recommended}}.tex")


if __name__ == "__main__":
    main()
