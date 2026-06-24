"""Trend-descriptive clustering: KMeans vs GMM on per-feature slope vectors.

This is the deliverable for the stated goal -- *describe similar behaviours / trends*
across the 285 Flemish municipalities. We established elsewhere (see
ts-clustering-verdict) that the temporal signal lives in the per-feature trend, not in
the trajectory shape (DTW fails) nor the cross-sectional level (trend-agnostic). So the
representation here is the **slope vector**: one least-squares slope per feature channel,
robust-scaled. Trends are a continuum, so k=3 is a *discretization of a gradient* into
representative behavioural profiles, not a claim of crisp natural types.

We compare two clustering algorithms on that fixed representation:

  KMeans  -- hard, spherical, equal-volume assignment (our existing k-means++ baseline).
  GMM     -- soft, full-covariance Gaussian mixture (EM). Lets clusters have different
             shapes/orientations and yields posterior probabilities, so a municipality
             on the boundary of two behavioural profiles is represented as such -- a
             better fit for a gradient than hard KMeans.

Both are validated the same way:

  stability  -- mean adjusted Rand index between the full-sample labelling and labellings
                refit on 90% subsamples (n_boot resamples). This is the selection metric,
                not silhouette: it answers "would I get the same groups on a slightly
                different sample of municipalities?". Generalized here to take any
                clustering function so KMeans and GMM are judged on equal footing.
  silhouette -- geometric separation (low here by construction -- it's a continuum).
  coherence  -- fraction of total slope variance that falls *between* groups rather than
                within (multivariate eta^2 / R^2). The real question for a trend typology:
                how much of the spread in trends does the grouping actually explain?

Self-contained: numpy + pandas only (no sklearn/scipy), reusing the baseline module.
"""

import importlib.util
import os

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "b", os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_traditional.py"))
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)

K = 3


# ----------------------------------------------------------------- representation
def trend_vectors(X):
    """Per-feature least-squares slope -> (n_samples, n_features), robust-scaled.

    One slope per channel summarises that channel's direction/rate of change over the
    13 years. Robust (winsorize + median/MAD) scaling so a few big-city outliers can't
    hijack the partition.
    """
    t = np.arange(X.shape[1])
    slopes = b._linear_slope(t, X.transpose(0, 2, 1))   # (n_samples, n_features)
    return b._robust_scale(b._winsorize(slopes))


# ------------------------------------------------------------------------- GMM (EM)
def _log_mvn(X, mean, cov):
    """Log N(x | mean, cov) for each row of X, via Cholesky. cov is (d, d)."""
    d = X.shape[1]
    L = np.linalg.cholesky(cov)
    diff = X - mean
    sol = np.linalg.solve(L, diff.T).T              # (n, d)
    quad = (sol ** 2).sum(1)
    log_det = 2.0 * np.log(np.diag(L)).sum()
    return -0.5 * (d * np.log(2 * np.pi) + log_det + quad)


def _gmm_once(X, k, rng, max_iter, reg):
    n, d = X.shape
    # init from a k-means++ assignment: stable means/covs to start EM from.
    C = b._kpp_init(X, k, rng)
    lab = (((X[:, None, :] - C[None, :, :]) ** 2).sum(2)).argmin(1)
    means = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
    covs = np.array([np.cov(X[lab == j].T) + reg * np.eye(d)
                     if (lab == j).sum() > 1 else np.eye(d) for j in range(k)])
    weights = np.array([max((lab == j).sum(), 1) for j in range(k)], float)
    weights /= weights.sum()

    prev_ll = -np.inf
    for _ in range(max_iter):
        # E-step: log responsibilities (log-sum-exp normalised).
        log_p = np.stack([np.log(weights[j]) + _log_mvn(X, means[j], covs[j])
                          for j in range(k)], axis=1)          # (n, k)
        m = log_p.max(1, keepdims=True)
        log_norm = m[:, 0] + np.log(np.exp(log_p - m).sum(1))
        resp = np.exp(log_p - log_norm[:, None])               # (n, k)
        ll = log_norm.sum()
        # M-step.
        Nk = resp.sum(0) + 1e-9
        weights = Nk / n
        means = (resp.T @ X) / Nk[:, None]
        for j in range(k):
            diff = X - means[j]
            covs[j] = (resp[:, j, None] * diff).T @ diff / Nk[j] + reg * np.eye(d)
        if ll - prev_ll < 1e-6 * abs(prev_ll):
            break
        prev_ll = ll
    return resp.argmax(1), ll


def gmm(X, k, n_init=10, max_iter=200, reg=1e-3, seed=0):
    """Full-covariance Gaussian mixture via EM; returns hard labels (argmax posterior).

    n_init restarts from different k-means++ seeds, keeping the highest log-likelihood
    fit (EM is non-convex). reg is a diagonal load on each covariance to stay invertible
    when a component grabs few points -- the analogue of the degenerate-cluster guard.
    """
    best_lab, best_ll = None, -np.inf
    for s in range(n_init):
        rng = np.random.default_rng(seed * 1000 + s)
        lab, ll = _gmm_once(X, k, rng, max_iter, reg)
        if ll > best_ll:
            best_lab, best_ll = lab, ll
    return best_lab


# ------------------------------------------------------------------------- metrics
def trend_coherence(S, labels):
    """Fraction of total slope variance that lies between groups (multivariate eta^2).

    1 - within_SS/total_SS on the slope matrix S. 0 = grouping explains no trend spread;
    1 = trends are constant within each group. The ceiling here is ~0.3 -- trends are a
    gradient, so even the best k=3 partition leaves most spread within groups.
    """
    total = ((S - S.mean(0)) ** 2).sum()
    within = 0.0
    for l in np.unique(labels):
        G = S[labels == l]
        within += ((G - G.mean(0)) ** 2).sum()
    return float(1.0 - within / total) if total > 0 else 0.0


def stability(M, k, fit_fn, n_boot=20, frac=0.9, seed=0):
    """Mean ARI between the full-sample labelling and 90%-subsample refits.

    Generalized over the clustering algorithm: ``fit_fn(data, k, seed)`` -> labels, so
    KMeans and GMM are validated identically. Higher = the groups reappear under
    resampling (the property we actually want from a usable typology).
    """
    rng = np.random.default_rng(seed)
    ref = fit_fn(M, k, seed=0)
    n = M.shape[0]
    aris = []
    for it in range(n_boot):
        idx = rng.choice(n, size=int(frac * n), replace=False)
        lab = fit_fn(M[idx], k, seed=it + 1)
        aris.append(b.adjusted_rand_index(ref[idx], lab))
    return float(np.mean(aris)), float(np.std(aris))


# --------------------------------------------------------------------------- driver
ALGOS = {
    "KMeans": lambda M, k, seed=0: b.kmeans(M, k, seed=seed),
    "GMM":    lambda M, k, seed=0: gmm(M, k, seed=seed),
}


def describe_groups(X, labels, k):
    """Per group: size and the mean per-channel slope signature (what actually differs).

    The trend discrimination lives per feature channel, not in the overall level, so we
    report each group's mean raw slope per channel (x1000 for readability) and flag the
    channels where the groups most disagree -- the behavioural signature of the group.
    """
    t = np.arange(X.shape[1])
    raw_slopes = b._linear_slope(t, X.transpose(0, 2, 1)) * 1000.0   # (n, F)
    spread = raw_slopes.std(0)                                       # per-channel spread
    top = np.argsort(spread)[::-1][:5]                               # most discriminating
    lines = [f"      most-discriminating channels (by slope spread): "
             f"{[int(c) for c in top]}"]
    for l in range(k):
        mask = labels == l
        if not mask.any():
            lines.append(f"      group {l}: (empty)")
            continue
        sig = raw_slopes[mask].mean(0)
        net = sig.mean()
        arrow = "rising " if net > 1e-2 else ("falling" if net < -1e-2 else "flat   ")
        sig_str = " ".join(f"c{c}:{sig[c]:+5.2f}" for c in top)
        lines.append(f"      group {l}: n={mask.sum():3d}  {arrow} (mean slope x1e3 "
                     f"{net:+.2f})  signature[{sig_str}]")
    return "\n".join(lines)


def run_feature_set(name, filename):
    X = b.load_series(filename)
    S = trend_vectors(X)
    print(f"== {name}  X={X.shape}  ->  trend vectors {S.shape} ==")
    labels_by_algo = {}
    for algo, fit in ALGOS.items():
        lab = fit(S, K, seed=0)
        sil = b.silhouette(S, lab)
        coh = trend_coherence(S, lab)
        stab_mean, stab_std = stability(S, K, fit)
        sizes = np.bincount(lab, minlength=K).tolist()
        labels_by_algo[algo] = lab
        print(f"  [{algo:6s}] k={K}  sizes={sizes}  sil={sil:+.3f}  "
              f"coherence={coh:.3f}  stability={stab_mean:.3f}±{stab_std:.3f}")
        print(describe_groups(X, lab, K))
    agree = b.adjusted_rand_index(labels_by_algo["KMeans"], labels_by_algo["GMM"])
    print(f"  KMeans vs GMM agreement (ARI): {agree:+.3f}\n")


def main():
    print("Trend-descriptive clustering -- KMeans vs GMM on per-feature slope vectors\n")
    for name, filename in b.FEATURE_SETS.items():
        run_feature_set(name, filename)


if __name__ == "__main__":
    main()
