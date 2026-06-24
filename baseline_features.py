"""Feature-extraction clustering baseline (tsfresh-style, but compact and auditable).

Instead of clustering the raw series, extract a handful of descriptive features per
channel -- the same families tsfresh computes -- and cluster those. tsfresh itself emits
~700 features per channel, which on 285 municipalities is far more dimensions than samples
(clustering there is dominated by noise unless aggressively selected). This compact set
keeps the families but stays interpretable, and crucially lets us split features by whether
they depend on time order:

  ORDER-INVARIANT (location / dispersion)  -- mean, median, std, IQR, range
       == essentially the static cross-sectional profile; survives any time permutation.
  ORDER-DEPENDENT (trend / autocorrelation / complexity / crisis)
       -- slope, lag-1 autocorr, mean|Δ|, sign-changes, net change, COVID impact.

We cluster the full set, the order-invariant subset, and the order-dependent subset, and
compare each to the static time-mean profile clustering. This shows directly whether
feature extraction adds anything the static profile didn't already give.
"""

import importlib.util
import numpy as np

_spec = importlib.util.spec_from_file_location("b", __file__.replace("baseline_features.py", "baseline_traditional.py"))
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)

COVID_START, COVID_END = 2020 - b.BASE_YEAR, 2021 - b.BASE_YEAR   # indices 10..11


def extract(X):
    """Return (features (n, n_feat), names, order_dependent_mask)."""
    n, T, F = X.shape
    t = np.arange(T)
    feats, names, order_dep = [], [], []

    def add(arr, label, dependent):
        feats.append(arr); names.append(label); order_dep.append(dependent)

    pre = np.arange(0, COVID_START)
    for c in range(F):
        Y = X[:, :, c]                                  # (n, T)
        # order-invariant (location / dispersion) == static profile
        add(Y.mean(1),  f"f{c}_mean",   False)
        add(np.median(Y, 1), f"f{c}_median", False)
        add(Y.std(1),   f"f{c}_std",    False)
        add(np.quantile(Y, .75, 1) - np.quantile(Y, .25, 1), f"f{c}_iqr", False)
        add(Y.max(1) - Y.min(1), f"f{c}_range", False)
        # order-dependent (trend / autocorrelation / complexity / crisis)
        add(b._linear_slope(t, Y), f"f{c}_slope", True)
        add(_lag1_autocorr(Y),     f"f{c}_acf1",  True)
        add(np.abs(np.diff(Y, 1)).mean(1), f"f{c}_mad", True)
        add((np.diff(np.sign(np.diff(Y, 1)), 1) != 0).sum(1), f"f{c}_nsign", True)
        add(Y[:, -1] - Y[:, 0],    f"f{c}_netchg", True)
        add(Y[:, COVID_START:COVID_END + 1].mean(1) - Y[:, pre].mean(1), f"f{c}_covid", True)

    return np.column_stack(feats), names, np.array(order_dep, bool)


def _lag1_autocorr(Y):
    a, b_ = Y[:, :-1], Y[:, 1:]
    am, bm = a.mean(1, keepdims=True), b_.mean(1, keepdims=True)
    num = ((a - am) * (b_ - bm)).sum(1)
    den = np.sqrt(((a - am) ** 2).sum(1) * ((b_ - bm) ** 2).sum(1))
    den[den == 0] = 1.0
    return num / den


def _prep(M):
    return b._robust_scale(b._winsorize(M))


def run(name, M, ref_static, k=3):
    lab = b.kmeans(M, k, seed=0)
    sil = b.silhouette(M, lab)
    stab, _ = b.stability(M, k)
    ari = b.adjusted_rand_index(lab, ref_static)
    print(f"    {name:24s} dims={M.shape[1]:3d}  sil={sil:+.3f}  "
          f"stability={stab:.3f}  ARI(vs static profile)={ari:+.3f}")


def main():
    print("Feature-extraction clustering (tsfresh-style families), k=3\n")
    for name, fn in b.FEATURE_SETS.items():
        X = b.load_series(fn)
        feats, names, order_dep = extract(X)
        ref_static = b.kmeans(_prep(X.mean(1)), 3, seed=0)     # static time-mean profile
        print(f"== {name}  X={X.shape}  ->  {feats.shape[1]} extracted features ==")
        run("all extracted features", _prep(feats), ref_static)
        run("order-invariant only",   _prep(feats[:, ~order_dep]), ref_static)
        run("order-dependent only",   _prep(feats[:,  order_dep]), ref_static)
        print()


if __name__ == "__main__":
    main()
