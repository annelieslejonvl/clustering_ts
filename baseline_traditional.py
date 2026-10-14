"""Traditional, crisis-aware clustering baseline for short demographic time series.

Self-contained: depends only on numpy + pandas (no scipy/sklearn/tslearn), so it runs
anywhere and gives a reproducible reference point before any DTW / autoencoder / GNN model.

Data: 285 Flemish municipalities x 13 years (2010-2022) x F age/category features, for
five feature sets -- births, deaths, internal immigration, internal emigration, external
immigration. The window
contains two synchronized shocks (2015 migration crisis, 2020-21 COVID), so a naive
flatten+KMeans clusters on crisis magnitude. We therefore report two complementary views:

  structural : subtract the cross-sectional mean trajectory (the shared shock), flatten,
               z-score, KMeans with Euclidean (lock-step) distance. -> clusters by
               deviation from the 'average municipality', robust to the crisis.
  response   : encode each series as crisis-segmented descriptors (pre-crisis level &
               slope, per-crisis impact, recovery, volatility), z-score, KMeans.
               -> a typology of how municipalities responded to the crises.

For each view: model-select k by mean silhouette, report cluster sizes, and assess
robustness by sub-sample stability (mean ARI under 90% resampling). Finally compare the
two views against each other (ARI) to see whether structural type and crisis response
carve the municipalities the same way.
"""

import os
from math import comb

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data", "input_clustering")

N_TIMEPOINTS = 13
BASE_YEAR = 2010
CRISIS_WINDOWS = ((2015, 2015), (2020, 2021))
MIN_K = 3                      # a usable typology needs >= 3 groups; k=2 is just cities-vs-rest
K_RANGE = range(MIN_K, 7)

FEATURE_SETS = {
    "births":              "ts_matrix_birth_normed.csv",
    "deaths":              "ts_matrix_overlijden_normed.csv",
    "internal_immigration": "ts_matrix_interneimm_normed.csv",
    "internal_emigration":  "ts_matrix_interneem_normed.csv",
    "external_immigration": "ts_matrix_immigr_normed.csv",
}


# --------------------------------------------------------------------------- data
def load_series(filename):
    """Load a flattened matrix and reshape to (n_samples, n_timepoints, n_features)."""
    X = pd.read_csv(os.path.join(DATA_DIR, filename), header=None).values.astype(float)
    X = X.reshape(X.shape[0], N_TIMEPOINTS, -1)
    X[np.isnan(X)] = 0.0
    return X


# ------------------------------------------------------------------- representations
def common_mode_removed(X):
    """Structural view: subtract the cross-sectional mean trajectory, flatten, robust-scale."""
    resid = X - X.mean(axis=0, keepdims=True)
    flat = resid.reshape(resid.shape[0], -1)
    return _robust_scale(_winsorize(flat))


def _linear_slope(t, Y):
    t = np.asarray(t, float)
    if t.shape[0] < 2:
        return np.zeros(Y.shape[:-1])
    tc = t - t.mean()
    Yc = Y - Y.mean(axis=-1, keepdims=True)
    return np.tensordot(Yc, tc, axes=([-1], [0])) / np.sum(tc * tc)


def crisis_features(X):
    """Response view: crisis-segmented descriptors per feature, z-scored."""
    n_samples, T, n_features = X.shape
    windows = []
    for s, e in CRISIS_WINDOWS:
        s = max(0, s - BASE_YEAR); e = min(T - 1, e - BASE_YEAR)
        if s <= e:
            windows.append((s, e))
    windows.sort()
    first_start, last_end = windows[0][0], windows[-1][1]
    pre = np.arange(0, first_start)
    t = np.arange(T)

    desc = []
    baseline = X[:, pre, :].mean(1) if pre.size else X.mean(1)
    desc.append(baseline)                                                # level
    desc.append(_linear_slope(t[pre], X[:, pre, :].transpose(0, 2, 1))   # pre-trend
                if pre.size >= 2 else np.zeros((n_samples, n_features)))
    for s, e in windows:                                                 # per-crisis impact
        desc.append(X[:, np.arange(s, e + 1), :].mean(1) - baseline)
    desc.append(X[:, -1, :] - X[:, last_end, :])                         # recovery
    desc.append(np.diff(X, axis=1).std(1))                               # volatility
    # Crisis descriptors are heavy-tailed (a few big cities dominate); winsorize then
    # scale by the median/MAD so single outliers cannot hijack the partition.
    return _robust_scale(_winsorize(np.concatenate(desc, axis=1)))


def _winsorize(M, lo=0.01, hi=0.99):
    q_lo = np.quantile(M, lo, axis=0)
    q_hi = np.quantile(M, hi, axis=0)
    return np.clip(M, q_lo, q_hi)


def _robust_scale(M):
    med = np.median(M, axis=0)
    mad = np.median(np.abs(M - med), axis=0) * 1.4826
    mad[mad == 0] = 1.0
    return (M - med) / mad


# --------------------------------------------------------------------------- kmeans
def _kpp_init(X, k, rng):
    n = X.shape[0]
    centers = [X[rng.integers(n)]]
    d2 = ((X - centers[0]) ** 2).sum(1)
    for _ in range(1, k):
        idx = rng.choice(n, p=d2 / d2.sum())
        centers.append(X[idx])
        d2 = np.minimum(d2, ((X - X[idx]) ** 2).sum(1))
    return np.array(centers)


def kmeans(X, k, n_init=10, max_iter=300, seed=0):
    best_lab, best_inertia = None, np.inf
    for s in range(n_init):
        rng = np.random.default_rng(seed * 1000 + s)
        C = _kpp_init(X, k, rng)
        lab = np.zeros(X.shape[0], int)
        for _ in range(max_iter):
            D = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2)
            new = D.argmin(1)
            newC = np.array([X[new == j].mean(0) if np.any(new == j) else C[j]
                             for j in range(k)])
            if np.array_equal(new, lab):
                C = newC; break
            lab, C = new, newC
        inertia = ((X - C[lab]) ** 2).sum()
        if inertia < best_inertia:
            best_lab, best_inertia = lab, inertia
    return best_lab


# ------------------------------------------------------------------------- metrics
def silhouette(X, labels):
    D = np.sqrt(np.maximum(((X[:, None, :] - X[None, :, :]) ** 2).sum(2), 0))
    labs = np.unique(labels)
    if len(labs) < 2:
        return -1.0
    sil = np.zeros(len(X))
    for i in range(len(X)):
        same = labels == labels[i]; same[i] = False
        if same.sum() == 0:
            sil[i] = 0.0; continue
        a = D[i, same].mean()
        b = min(D[i, labels == l].mean() for l in labs if l != labels[i])
        sil[i] = (b - a) / max(a, b)
    return float(sil.mean())


def adjusted_rand_index(a, b):
    a = np.unique(a, return_inverse=True)[1]
    b = np.unique(b, return_inverse=True)[1]
    cont = np.zeros((a.max() + 1, b.max() + 1), int)
    for i in range(len(a)):
        cont[a[i], b[i]] += 1
    sum_c = sum(comb(v, 2) for v in cont.flatten())
    a_c = sum(comb(v, 2) for v in cont.sum(1))
    b_c = sum(comb(v, 2) for v in cont.sum(0))
    total = comb(len(a), 2)
    exp = a_c * b_c / total
    maxi = (a_c + b_c) / 2
    return 1.0 if maxi == exp else (sum_c - exp) / (maxi - exp)


# ----------------------------------------------------------------- selection / stability
def select_k(M, k_range=K_RANGE, min_size_frac=0.03):
    """Pick k (>= MIN_K) by mean silhouette, disqualifying partitions that contain a
    degenerate cluster (smallest cluster below ``min_size_frac`` of n) so silhouette
    can't be gamed by isolating a handful of outlier municipalities. If no k yields a
    fully clean partition, fall back to the most *balanced* one (largest minimum
    cluster) rather than the silhouette-max, which would be the degenerate split."""
    min_size = max(3, int(min_size_frac * M.shape[0]))
    scores, valid, min_clu = {}, {}, {}
    for k in k_range:
        lab = kmeans(M, k, seed=0)
        scores[k] = silhouette(M, lab)
        min_clu[k] = int(np.bincount(lab).min())
        valid[k] = min_clu[k] >= min_size
    eligible = [k for k in k_range if valid[k]]
    if eligible:
        best_k = max(eligible, key=lambda k: scores[k])
    else:
        best_k = max(k_range, key=lambda k: min_clu[k])   # least-degenerate fallback
    return best_k, scores, valid


def stability(M, k, n_boot=20, frac=0.9, seed=0):
    rng = np.random.default_rng(seed)
    ref = kmeans(M, k, seed=0)
    aris = []
    n = M.shape[0]
    for b in range(n_boot):
        idx = rng.choice(n, size=int(frac * n), replace=False)
        lab = kmeans(M[idx], k, n_init=5, seed=b + 1)
        aris.append(adjusted_rand_index(ref[idx], lab))
    return float(np.mean(aris)), float(np.std(aris))


# --------------------------------------------------------------------------- driver
def run_view(name, M):
    k, scores, valid = select_k(M)
    labels = kmeans(M, k, seed=0)
    sizes = np.bincount(labels).tolist()
    stab_mean, stab_std = stability(M, k)
    sil_line = "  ".join(f"k={kk}:{sv:+.3f}{'' if valid[kk] else '*'}" for kk, sv in scores.items())
    print(f"  [{name}] dims={M.shape[1]:3d}  best_k={k}  "
          f"silhouette={scores[k]:+.3f}  stability(ARI)={stab_mean:.3f}±{stab_std:.3f}")
    print(f"        sizes={sizes}")
    print(f"        silhouette by k ('*'=degenerate, excluded): {sil_line}")
    return labels


def main():
    print(f"Crisis-aware traditional baseline  (data: {DATA_DIR})")
    print(f"crisis windows (years): {CRISIS_WINDOWS}\n")
    for fname, filename in FEATURE_SETS.items():
        X = load_series(filename)
        print(f"== {fname}  X={X.shape} (n_samples, n_timepoints, n_features) ==")
        struct = run_view("structural", common_mode_removed(X))
        resp = run_view("response", crisis_features(X))
        agree = adjusted_rand_index(struct, resp)
        print(f"  structural vs response agreement (ARI): {agree:+.3f}\n")


if __name__ == "__main__":
    main()
