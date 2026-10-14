"""Trend-descriptive clustering: KMeans vs GMM on per-feature slope vectors.

This is the deliverable for the stated goal -- *describe similar behaviours / trends*
across the 285 Flemish municipalities. We established elsewhere (see
ts-clustering-verdict) that the temporal signal lives in the per-feature trend, not in
the trajectory shape (DTW fails) nor the cross-sectional level (trend-agnostic). So the
representation here is the **slope vector**: one least-squares slope per feature channel,
robust-scaled. Trends are a continuum, so k=3 is a *discretization of a gradient* into
representative behavioural profiles, not a claim of crisp natural types.

We compare a *family* of clustering algorithms on that fixed representation, each
resting on a different notion of what a "cluster" is, so agreement between them is
evidence of real structure rather than an artefact of one algorithm's bias:

  KMeans   -- hard, spherical, equal-volume assignment (our existing k-means++ baseline).
  GMM      -- soft, full-covariance Gaussian mixture (EM). Lets clusters have different
              shapes/orientations and yields posterior probabilities, so a municipality
              on the boundary of two behavioural profiles is represented as such -- a
              better fit for a gradient than hard KMeans.
  Ward     -- agglomerative hierarchical clustering with Ward linkage (Lance-Williams).
              Bottom-up merging that minimises the within-cluster variance increase; makes
              no centroid assumption and is deterministic, a structural cross-check on the
              partitional methods.
  Spectral -- normalised-cut spectral clustering: an RBF affinity graph (median-heuristic
              bandwidth), the symmetric normalised Laplacian, and KMeans on its k leading
              eigenvectors (Ng-Jordan-Weiss). Captures non-convex / manifold structure
              that Euclidean KMeans cannot.

Adding an algorithm is a one-line entry in ``ALGOS``; every downstream comparison,
stability check and export iterates that registry, so the whole pipeline extends
automatically.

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


# ------------------------------------------------------- Ward agglomerative (Lance-Williams)
def agglomerative_ward(X, k, seed=0):
    """Ward-linkage agglomerative clustering, numpy-only. ``seed`` unused (deterministic).

    Start from singletons and repeatedly merge the pair whose union increases the total
    within-cluster sum of squares the least, updating the distance matrix with the
    Lance-Williams recurrence for Ward. Distances are squared Euclidean, as Ward requires.
    O(n^2) memory / O(n^2) merges -- fine for the 285 municipalities here. Deterministic,
    so it is a bias-independent cross-check on the partitional methods.
    """
    n = X.shape[0]
    if k >= n:
        return np.arange(n)
    D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(2).astype(float)  # squared euclidean
    np.fill_diagonal(D, np.inf)
    size = np.ones(n)
    active = np.ones(n, bool)
    members = [[i] for i in range(n)]

    n_clusters = n
    while n_clusters > k:
        masked = np.where(active[:, None] & active[None, :], D, np.inf)
        i, j = divmod(int(np.argmin(masked)), n)
        if i > j:
            i, j = j, i
        si, sj, sij = size[i], size[j], D[i, j]
        for m in np.where(active)[0]:
            if m == i or m == j:
                continue
            sm = size[m]
            D[i, m] = D[m, i] = (
                (si + sm) * D[i, m] + (sj + sm) * D[j, m] - sm * sij
            ) / (si + sj + sm)
        size[i] = si + sj
        members[i].extend(members[j])
        active[j] = False
        D[j, :] = D[:, j] = np.inf
        n_clusters -= 1

    labels = np.empty(n, int)
    for lab, i in enumerate(np.where(active)[0]):
        labels[members[i]] = lab
    return labels


# --------------------------------------------------------------- spectral (normalised cut)
def spectral(X, k, seed=0, gamma=None):
    """Normalised-cut spectral clustering (Ng-Jordan-Weiss), numpy-only.

    Build a dense RBF affinity A_ij = exp(-gamma * ||x_i - x_j||^2) with gamma set from the
    median pairwise distance (a parameter-free bandwidth heuristic), form the symmetric
    normalised Laplacian L = I - D^-1/2 A D^-1/2, embed each point in its k leading (smallest
    eigenvalue) eigenvectors, row-normalise, and KMeans that embedding. Captures non-convex
    structure a Euclidean KMeans on the raw slopes would miss. ``seed`` drives the final
    KMeans only; the embedding is deterministic.
    """
    n = X.shape[0]
    D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(2)
    if gamma is None:
        med = np.median(D2[~np.eye(n, dtype=bool)])
        gamma = 1.0 / med if med > 0 else 1.0
    A = np.exp(-gamma * D2)
    np.fill_diagonal(A, 0.0)
    deg = A.sum(1)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    L = np.eye(n) - (A * inv_sqrt[:, None]) * inv_sqrt[None, :]
    L = (L + L.T) / 2.0                                   # enforce symmetry for eigh
    _, vecs = np.linalg.eigh(L)
    U = vecs[:, :k]                                       # k smallest eigenvalues
    norms = np.sqrt((U ** 2).sum(1, keepdims=True))
    norms[norms == 0] = 1.0
    return b.kmeans(U / norms, k, seed=seed)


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
    "KMeans":   lambda M, k, seed=0: b.kmeans(M, k, seed=seed),
    "GMM":      lambda M, k, seed=0: gmm(M, k, seed=seed),
    "Ward":     lambda M, k, seed=0: agglomerative_ward(M, k, seed=seed),
    "Spectral": lambda M, k, seed=0: spectral(M, k, seed=seed),
}


def pairwise_ari(labels_by_algo):
    """Symmetric algorithm x algorithm adjusted-Rand matrix (1.0 on the diagonal).

    Returns (names, M). M[i, j] is how similarly algorithms i and j partition the same
    representation -- high off-diagonal values mean the structure is algorithm-independent.
    """
    names = list(labels_by_algo)
    n = len(names)
    M = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = b.adjusted_rand_index(
                labels_by_algo[names[i]], labels_by_algo[names[j]])
    return names, M


def format_pairwise(names, M, indent="  "):
    """Render a pairwise-ARI matrix as an aligned text table."""
    width = max(6, max(len(nm) for nm in names))
    header = indent + " " * (width + 1) + " ".join(f"{nm:>{width}s}" for nm in names)
    rows = [header]
    for i, nm in enumerate(names):
        cells = " ".join(f"{M[i, j]:>+{width}.2f}" for j in range(len(names)))
        rows.append(f"{indent}{nm:>{width}s} {cells}")
    return "\n".join(rows)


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
        print(f"  [{algo:8s}] k={K}  sizes={sizes}  sil={sil:+.3f}  "
              f"coherence={coh:.3f}  stability={stab_mean:.3f}±{stab_std:.3f}")
        print(describe_groups(X, lab, K))
    names, M = pairwise_ari(labels_by_algo)
    print("  cross-algorithm agreement (ARI):")
    print(format_pairwise(names, M, indent="    "), "\n")


def main():
    print("Trend-descriptive clustering -- KMeans / GMM / Ward / Spectral on slope vectors\n")
    for name, filename in b.FEATURE_SETS.items():
        run_feature_set(name, filename)


if __name__ == "__main__":
    main()
