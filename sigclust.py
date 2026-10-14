"""SigClust: Monte-Carlo significance of clustering (Liu, Hayes, Nobel & Marron, JASA 2008).

SigClust tests one sharp null hypothesis: **the data are a single Gaussian blob**. If a
2-means split of the real data is tighter than a 2-means split of data simulated from that
single Gaussian, the blob is not really one cluster -> significant clustering.

Test statistic -- the *cluster index* (CI): for a 2-means partition,
    CI = (WSS_1 + WSS_2) / TSS         (within-cluster SS over total SS)
Lower CI = tighter, better-separated two clusters. Under the single-Gaussian null CI is
relatively high; an observed CI in the lower tail rejects the null.

Null model -- a mean-zero Gaussian whose covariance eigenvalues match the data's, with the
noise floor estimated robustly (background variance sigma^2_b from the MAD of the centred
entries) and the eigenvalues **hard-thresholded** at that floor (the classic icovest option):
    lambda*_i = max(lambda_i, sigma^2_b).
2-means is rotation-invariant, so we simulate N(0, diag(lambda*)) directly.

Two questions, both pure SigClust:
  1. STRUCTURE  -- run SigClust on the whole (feature_set x lens) matrix: is there >= 2
     clusters at all? Small p => real structure.
  2. CLUSTER REALITY -- run SigClust on the members of each cluster of the k-partition: is
     that cluster itself a single Gaussian? LARGE p => homogeneous/real; small p => it still
     hides a splittable sub-structure.

The p-value orientation is kept identical to the permutation figure: ``z`` is
(null_mean - CI_obs)/null_std, so **positive z = more significant**, and the reported
``p``/``p_holm`` are small when significant.

numpy + pandas only; reuses baseline_traditional / multiview_clustering / export_profiles.
Output: data/cluster_labels/sigclust.csv (+ sigclust_clusters.csv) and a printed report.
"""

import argparse
import importlib.util
import os

import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))


def _load(mod, fname):
    spec = importlib.util.spec_from_file_location(mod, os.path.join(_DIR, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


b = _load("b", "baseline_traditional.py")
mv = _load("mv", "multiview_clustering.py")
ep = _load("ep", "export_profiles.py")
bh = _load("bh", "behavioral_clustering.py")
tc = _load("tc", "trend_clustering.py")
pa = _load("pa", "preprocessing_ablation.py")

_REC_CSV = os.path.join(_DIR, "data", "cluster_labels", "preprocessing_ablation_recommended.csv")


def recommended_map():
    """{(feature_set, lens): (preprocessing, algorithm)} from the production recommendation."""
    rec = pd.read_csv(_REC_CSV)
    return {(r.flow, r.representation): (r.choice, r.algorithm) for r in rec.itertuples()}


# level/trend/volatility (mv.views) plus the crisis-response perspectives, each tested as its
# own axis with the same crisis2015/crisis2020/recovery definition as the score table.
CRISIS_LENSES = ("crisis2015", "crisis2020", "recovery")
LENSES = tuple(ep.LENSES) + CRISIS_LENSES


def views(X):
    """mv.views plus each crisis-response family as its own robust-scaled axis."""
    V = dict(mv.views(X))
    fam = bh.feature_families(X)
    for lens in CRISIS_LENSES:
        V[lens] = bh.scaled(fam[lens])
    return V


# ------------------------------------------------------------------ cluster index / null
def cluster_index(X, seed=0, n_init=10):
    """CI = within-cluster SS / total SS for the best 2-means split of X."""
    if X.shape[0] < 2:
        return 1.0
    lab = b.kmeans(X, 2, n_init=n_init, seed=seed)
    tss = ((X - X.mean(0)) ** 2).sum()
    if tss == 0:
        return 1.0
    wss = 0.0
    for c in np.unique(lab):
        Xi = X[lab == c]
        wss += ((Xi - Xi.mean(0)) ** 2).sum()
    return wss / tss


def null_eigenvalues(X):
    """Hard-thresholded covariance eigenvalues + robust background variance (SigClust)."""
    n, d = X.shape
    Xc = X - X.mean(0)
    s = np.linalg.svd(Xc, compute_uv=False)
    eig = np.zeros(d)
    eig[: len(s)] = s ** 2 / max(n - 1, 1)
    mad = np.median(np.abs(Xc - np.median(Xc))) * 1.4826       # background noise sd
    sig2b = mad ** 2
    return np.maximum(eig, sig2b), sig2b


def sigclust(X, nsim, seed):
    """SigClust p-value that X is a single Gaussian (small p => real clustering)."""
    n, d = X.shape
    ci_obs = cluster_index(X)
    eig, _ = null_eigenvalues(X)
    sd = np.sqrt(eig)
    rng = np.random.default_rng(seed)
    null = np.empty(nsim)
    for i in range(nsim):
        Z = rng.standard_normal((n, d)) * sd
        null[i] = cluster_index(Z, seed=i + 1, n_init=3)
    p = (1.0 + np.sum(null <= ci_obs)) / (nsim + 1.0)          # lower tail
    mu, sdv = null.mean(), null.std()
    z = (mu - ci_obs) / sdv if sdv > 0 else 0.0               # +ve = significant
    return dict(ci=ci_obs, null_mean=mu, z=z, p=p)


# --------------------------------------------------------------------------- Holm
def _holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(running, 1.0)
    return adj


# --------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsim", type=int, default=999, help="Monte-Carlo simulations per test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-size", type=int, default=8,
                    help="skip cluster-reality SigClust below this cluster size")
    ap.add_argument("--selection", choices=["recommended", "robust"], default="recommended",
                    help="recommended = each cell's recommended preprocessing+algorithm at k=3 "
                         "(matches the tables/figures); robust = robust-scaled views at select_k")
    args = ap.parse_args()

    print(f"SigClust -- single-Gaussian null, cluster-index statistic (nsim={args.nsim}, "
          f"selection={args.selection})\n")
    recmap = recommended_map() if args.selection == "recommended" else None
    struct_rows, cluster_rows = [], []
    for fs_name, filename in b.FEATURE_SETS.items():
        X = b.load_series(filename)
        V = views(X) if args.selection == "robust" else None
        print(f"== {fs_name}  (n={X.shape[0]}) ==")
        for lens in LENSES:
            if args.selection == "recommended":
                choice, algo = recmap[(fs_name, lens)]
                S = pa.build_representation(X, lens, choice)
                fit = tc.ALGOS[algo]
                k = bh.K
                labels = fit(S, k, seed=0)
                stab = tc.stability(S, k, fit)[0]
            else:
                S, choice, algo = V[lens], "robust", "KMeans"
                k, labels, stab = ep.select_k(S, lens)
            st = sigclust(S, args.nsim, args.seed)
            struct_rows.append(dict(feature_set=fs_name, lens=lens, preprocessing=choice,
                                    algorithm=algo, k=k, stability=round(stab, 3), **st))
            print(f"  [{lens:11s}] k={k}  CI={st['ci']:.3f}  null={st['null_mean']:.3f}  "
                  f"z={st['z']:+.1f}  p={st['p']:.4f}")
            for c in np.unique(labels):
                Xi = S[labels == c]
                if Xi.shape[0] < args.min_size:
                    cluster_rows.append(dict(feature_set=fs_name, lens=lens, cluster=int(c),
                                             n=int(Xi.shape[0]), ci=np.nan, p=np.nan,
                                             verdict="too small to test"))
                    continue
                cr = sigclust(Xi, args.nsim, args.seed + int(c) + 1)
                verdict = "homogeneous (real)" if cr["p"] > 0.05 else "splittable"
                cluster_rows.append(dict(feature_set=fs_name, lens=lens, cluster=int(c),
                                         n=int(Xi.shape[0]), ci=cr["ci"], p=cr["p"],
                                         verdict=verdict))
                print(f"        cluster {int(c)} (n={Xi.shape[0]:3d}): CI={cr['ci']:.3f}  "
                      f"p={cr['p']:.4f}  -> {verdict}")
        print()

    struct = pd.DataFrame(struct_rows)
    struct["p_holm"] = _holm(struct["p"].values)
    struct["significant_0.05"] = struct["p_holm"] < 0.05

    out_dir = os.path.join(_DIR, "data", "cluster_labels")
    os.makedirs(out_dir, exist_ok=True)
    struct.to_csv(os.path.join(out_dir, "sigclust.csv"), index=False)
    pd.DataFrame(cluster_rows).to_csv(
        os.path.join(out_dir, "sigclust_clusters.csv"), index=False)

    n_sig = int(struct["significant_0.05"].sum())
    print("Structure SigClust summary (Holm-Bonferroni across all axes):")
    show = struct[["feature_set", "lens", "k", "ci", "p", "p_holm", "significant_0.05"]].copy()
    show[["ci", "p", "p_holm"]] = show[["ci", "p", "p_holm"]].round(4)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(show.to_string(index=False))
    print(f"\n{n_sig}/{len(struct)} axes significant at Holm-adjusted 0.05.")
    print("Wrote sigclust.csv and sigclust_clusters.csv to data/cluster_labels/.")


if __name__ == "__main__":
    main()
