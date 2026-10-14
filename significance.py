"""Statistical significance of the multi-view behavioural clustering.

Two questions, both against the SAME null model -- **independent features**: permute each
feature column separately across municipalities. That preserves every feature's marginal
distribution but destroys the inter-feature covariance, so the null is "these variables carry
no *joint* structure". Clusterability that survives this permutation is real multivariate
structure, not an artefact of marginal spread or of k-means always carving *something*.

  1. STRUCTURE TEST (does any clustering structure exist?)
     Per (feature_set x lens): cluster at the deliverable's own k, take the mean silhouette as
     the test statistic, and compare it to the silhouette of B independent-feature permutations
     reclustered at the same k. p = (1 + #{null >= obs}) / (B + 1). Small p => the real joint
     structure clusters better than unstructured data => the partition is significant.

  2. CLUSTER-REALITY TEST (is each individual cluster a single blob, or still splittable?)
     SigClust in spirit, but with the independent-feature null the user chose instead of a
     Gaussian. For each cluster we attempt a 2-means split of its members and take the split's
     silhouette as the statistic; the null permutes features *within that cluster's members* and
     re-splits. Here a LARGE p is the "good" outcome: the observed sub-split is no sharper than
     unstructured data, i.e. the cluster is homogeneous / indivisible ("real"). A SMALL p flags a
     cluster that still contains separable sub-structure and arguably should be split further.

Multiple (feature_set x lens) axes are tested, so we also report a Holm-Bonferroni adjusted
verdict for the structure test.

numpy + pandas only; reuses baseline_traditional / multiview_clustering / export_profiles.
Output: data/cluster_labels/significance.csv  (+ a printed report).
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


# The three validated near-orthogonal axes, plus the crisis-response perspectives tested here
# as their own axes. mv.views only carries them bundled as one "crisis_resp"; the .tex score
# table (behavioral_clustering.representations) evaluates each separately, so we mirror that and
# subject crisis2015 / crisis2020 / recovery to the same significance test.
CRISIS_LENSES = ("crisis2015", "crisis2020", "recovery")
LENSES = tuple(ep.LENSES) + CRISIS_LENSES  # ("level", "trend", "volatility", + crisis axes)


def views(X):
    """mv.views (level/trend/volatility) plus each crisis-response family as its own axis.

    The crisis axes are built exactly as behavioral_clustering does (robust-scaled family
    matrix), so they match the representations in the scores_by_rep_feature_algo table."""
    V = dict(mv.views(X))
    fam = bh.feature_families(X)
    for lens in CRISIS_LENSES:
        V[lens] = bh.scaled(fam[lens])
    return V


# --------------------------------------------------------------------------- null model
def permute_features(S, rng):
    """Independent-feature null: shuffle each column separately, breaking joint structure."""
    P = np.empty_like(S)
    n = S.shape[0]
    for j in range(S.shape[1]):
        P[:, j] = S[rng.permutation(n), j]
    return P


def _p_value(obs, null):
    """One-sided (upper) permutation p-value with the +1 correction (never reports p=0)."""
    null = np.asarray(null, float)
    return (1.0 + np.sum(null >= obs)) / (len(null) + 1.0)


def _holm(pvals):
    """Holm-Bonferroni adjusted p-values, preserving input order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    return adj


# --------------------------------------------------------------------- structure test
def structure_test(S, k, n_boot, seed, fit=None):
    """Is there any cluster structure? Silhouette vs independent-feature null, clustered with
    ``fit`` (the recommended algorithm; defaults to KMeans for the robust path)."""
    if fit is None:
        fit = lambda M, kk, seed=0: b.kmeans(M, kk, seed=seed)
    obs = b.silhouette(S, fit(S, k, seed=0))
    rng = np.random.default_rng(seed)
    null = np.empty(n_boot)
    for i in range(n_boot):
        P = permute_features(S, rng)
        null[i] = b.silhouette(P, fit(P, k, seed=i + 1))
    mu, sd = null.mean(), null.std()
    z = (obs - mu) / sd if sd > 0 else np.inf
    return dict(obs=obs, null_mean=mu, null_p95=np.quantile(null, 0.95),
                z=z, p=_p_value(obs, null))


# ---------------------------------------------------------------- cluster-reality test
def _split_silhouette(M, seed=0):
    """Sharpness of the best 2-means split of M (silhouette; higher = more separable)."""
    lab = b.kmeans(M, 2, seed=seed)
    if len(np.unique(lab)) < 2:
        return -1.0
    return b.silhouette(M, lab)


def cluster_reality_test(S, labels, n_boot, seed, min_size=8):
    """Per cluster: is it a single blob (large p) or still splittable (small p)?"""
    rng = np.random.default_rng(seed + 777)
    rows = []
    for c in np.unique(labels):
        M = S[labels == c]
        n_c = M.shape[0]
        if n_c < min_size:
            rows.append(dict(cluster=int(c), n=n_c, split_sil=np.nan, p=np.nan,
                             verdict="too small to test"))
            continue
        obs = _split_silhouette(M)
        null = np.empty(n_boot)
        for i in range(n_boot):
            null[i] = _split_silhouette(permute_features(M, rng), seed=i + 1)
        p = _p_value(obs, null)
        verdict = "homogeneous (real)" if p > 0.05 else "splittable"
        rows.append(dict(cluster=int(c), n=n_c, split_sil=obs, p=p, verdict=verdict))
    return rows


# --------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=999, help="permutations per test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selection", choices=["recommended", "robust"], default="recommended",
                    help="recommended = each cell's recommended preprocessing+algorithm at k=3 "
                         "(matches the tables/figures); robust = robust-scaled views at select_k")
    args = ap.parse_args()

    print(f"Clustering significance -- independent-feature permutation null "
          f"(B={args.n_boot}, selection={args.selection})\n")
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
                S, choice, algo, fit = V[lens], "robust", "KMeans", None
                k, labels, stab = ep.select_k(S, lens)
            st = structure_test(S, k, args.n_boot, args.seed, fit=fit)
            struct_rows.append(dict(feature_set=fs_name, lens=lens, preprocessing=choice,
                                    algorithm=algo, k=k, stability=round(stab, 3), **st))
            print(f"  [{lens:11s}] {choice:>20s}/{algo:8s} k={k}  silhouette={st['obs']:+.3f}  "
                  f"null={st['null_mean']:+.3f} (p95={st['null_p95']:+.3f})  "
                  f"z={st['z']:+.1f}  p={st['p']:.4f}")
            for cr in cluster_reality_test(S, labels, args.n_boot, args.seed):
                cluster_rows.append(dict(feature_set=fs_name, lens=lens, **cr))
                if not np.isnan(cr["p"]):
                    print(f"        cluster {cr['cluster']} (n={cr['n']:3d}): "
                          f"split_sil={cr['split_sil']:+.3f}  p={cr['p']:.4f}  "
                          f"-> {cr['verdict']}")
        print()

    struct = pd.DataFrame(struct_rows)
    struct["p_holm"] = _holm(struct["p"].values)
    struct["significant_0.05"] = struct["p_holm"] < 0.05

    out_dir = os.path.join(_DIR, "data", "cluster_labels")
    os.makedirs(out_dir, exist_ok=True)
    struct.to_csv(os.path.join(out_dir, "significance.csv"), index=False)
    pd.DataFrame(cluster_rows).to_csv(
        os.path.join(out_dir, "significance_clusters.csv"), index=False)

    n_sig = int(struct["significant_0.05"].sum())
    print("Structure test summary (Holm-Bonferroni across all axes):")
    show = struct[["feature_set", "lens", "k", "obs", "p", "p_holm",
                   "significant_0.05"]].copy()
    show = show.rename(columns={"obs": "silhouette"})
    show[["silhouette", "p", "p_holm"]] = show[["silhouette", "p", "p_holm"]].round(4)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(show.to_string(index=False))
    print(f"\n{n_sig}/{len(struct)} axes show significant structure at Holm-adjusted 0.05.")
    print("Wrote significance.csv and significance_clusters.csv to data/cluster_labels/.")


if __name__ == "__main__":
    main()
