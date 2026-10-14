"""Behavioural clustering: cluster municipalities on multiple characteristic features.

Trend (slope) is only one axis of behaviour. Municipalities also differ in how
*fluctuating* they are and how hard the crises hit them. This script builds a richer,
named feature representation and -- importantly -- measures whether each family actually
adds *stable* structure or merely dilutes the signal (order-dependent descriptors are
often noisy on only 13 timepoints, so we don't assume richer == better; we test it).

Feature families (each per channel, then robust-scaled):
  level       -- pre-crisis mean level per channel (the cross-sectional magnitude /
                 "how big" the municipality is, before any shock). Deliberately kept as a
                 separate axis: it is the size signal the structural/trend views strip out,
                 so decomposing a partition's coherence onto it reveals whether an algorithm
                 is secretly clustering on size rather than on behaviour.
  trend       -- least-squares slope over the 13 years (direction/rate of change).
  volatility  -- std of year-on-year first differences (how fluctuating the series is).
  crisis2015  -- mean over the 2015 window minus the pre-2015 baseline (migration shock).
  crisis2020  -- mean over the 2020-21 window minus baseline (COVID shock).
  recovery    -- final value minus value at the end of the last crisis (bounce-back).

Two analyses:
  1. ABLATION -- cluster on each family alone and on the combined set (KMeans, k=3),
     reporting size balance, silhouette, stability (subsample ARI) and the family's own
     coherence (variance explained). Shows which behavioural axes carry reproducible
     structure and whether combining helps or hurts.
  2. COMBINED typology -- KMeans vs GMM on the full behavioural representation, with the
     partition's coherence *decomposed per family* and a behavioural signature per group,
     so each cluster reads as e.g. "flat but volatile, strong 2020 hit, weak recovery".

numpy + pandas only; reuses baseline_traditional and trend_clustering.
"""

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
tc = _load("tc", "trend_clustering.py")

K = 3
REPRESENTATION_NAME = "all_combined"


# ----------------------------------------------------------------- representation
def _window(idx_range, T):
    s = max(0, idx_range[0] - b.BASE_YEAR)
    e = min(T - 1, idx_range[1] - b.BASE_YEAR)
    return s, e


def feature_families(X):
    """Return an ordered dict {family_name: (n, F) raw descriptor matrix}."""
    n, T, F = X.shape
    t = np.arange(T)
    (c15_s, c15_e), (c20_s, c20_e) = (_window(w, T) for w in b.CRISIS_WINDOWS)
    pre = np.arange(0, c15_s) if c15_s > 0 else np.arange(0, 1)
    baseline = X[:, pre, :].mean(1)

    fam = {}
    fam["level"] = baseline
    fam["trend"] = b._linear_slope(t, X.transpose(0, 2, 1))
    fam["volatility"] = np.diff(X, axis=1).std(1)
    fam["crisis2015"] = X[:, c15_s:c15_e + 1, :].mean(1) - baseline
    fam["crisis2020"] = X[:, c20_s:c20_e + 1, :].mean(1) - baseline
    fam["recovery"] = X[:, -1, :] - X[:, c20_e, :]
    return fam


def scaled(M):
    return b._robust_scale(b._winsorize(M))


def combined(fam):
    """Concatenate all families column-wise, each robust-scaled, into one matrix."""
    return np.column_stack([scaled(M) for M in fam.values()])


def representations(fam):
    """All behavioural representations evaluated by this script."""
    reps = {fn: scaled(M) for fn, M in fam.items()}
    reps[REPRESENTATION_NAME] = combined(fam)
    return reps


# ------------------------------------------------------------------------- metrics
def coherence(S, labels):
    """Fraction of total variance of S that lies between groups (multivariate eta^2)."""
    total = ((S - S.mean(0)) ** 2).sum()
    if total <= 0:
        return 0.0
    within = sum(((S[labels == l] - S[labels == l].mean(0)) ** 2).sum()
                 for l in np.unique(labels))
    return float(1.0 - within / total)


# --------------------------------------------------------------------------- driver
def ablation(name, fam):
    print(f"== {name}  ablation (KMeans, k={K}) -- does each family add stable structure? ==")
    print(f"  {'family':12s} dims  sizes              sil     coherence  stability")
    for fn, S in representations(fam).items():
        lab = b.kmeans(S, K, seed=0)
        sil = b.silhouette(S, lab)
        coh = coherence(S, lab)
        stab, _ = tc.stability(S, K, tc.ALGOS["KMeans"])
        sizes = np.bincount(lab, minlength=K).tolist()
        print(f"  {fn:12s} {S.shape[1]:4d}  {str(sizes):18s} {sil:+.3f}  "
              f"{coh:6.3f}     {stab:.3f}")
    print()


def behavioural_signature(fam, labels, k):
    """Per group: mean of each family aggregated over channels (the behavioural profile)."""
    lines = []
    fam_means = {fn: scaled(M) for fn, M in fam.items()}   # scaled -> comparable across families
    for l in range(k):
        mask = labels == l
        if not mask.any():
            lines.append(f"      group {l}: (empty)"); continue
        prof = {fn: float(S[mask].mean()) for fn, S in fam_means.items()}
        tag = " ".join(f"{fn}:{v:+.2f}" for fn, v in prof.items())
        lines.append(f"      group {l}: n={mask.sum():3d}  [{tag}]")
    return "\n".join(lines)


def combined_typology(name, fam):
    S = representations(fam)[REPRESENTATION_NAME]
    print(f"== {name}  combined behavioural typology  (rep dims={S.shape[1]}) ==")
    labels_by_algo = {}
    for algo, fit in tc.ALGOS.items():
        lab = fit(S, K, seed=0)
        sil = b.silhouette(S, lab)
        stab, std = tc.stability(S, K, fit)
        sizes = np.bincount(lab, minlength=K).tolist()
        labels_by_algo[algo] = lab
        # coherence decomposed per family: which behavioural axes the partition explains.
        per_fam = {fn: coherence(scaled(M), lab) for fn, M in fam.items()}
        coh_str = " ".join(f"{fn}:{c:.2f}" for fn, c in per_fam.items())
        print(f"  [{algo:8s}] sizes={sizes}  sil={sil:+.3f}  stability={stab:.3f}±{std:.3f}")
        print(f"        coherence by family: {coh_str}")
        print(behavioural_signature(fam, lab, K))
    names, M = tc.pairwise_ari(labels_by_algo)
    print("  cross-algorithm agreement (ARI):")
    print(tc.format_pairwise(names, M, indent="    "), "\n")


def export_label_combinations(out_dir=None):
    """Write labels for every feature-set / representation / algorithm combination."""
    if out_dir is None:
        out_dir = os.path.join(_DIR, "data", "cluster_labels")
    os.makedirs(out_dir, exist_ok=True)

    profiles = None
    summary_rows = []

    for fs_name, filename in b.FEATURE_SETS.items():
        X = b.load_series(filename)
        fam = feature_families(X)
        cols = {}

        for rep_name, S in representations(fam).items():
            for algo, fit in tc.ALGOS.items():
                labels = fit(S, K, seed=0)
                col = f"{fs_name}__{rep_name}__{algo}"
                cols[col] = labels
                stab, stab_std = tc.stability(S, K, fit)
                summary_rows.append({
                    "feature_set": fs_name,
                    "representation": rep_name,
                    "algorithm": algo,
                    "k": K,
                    "n_features": S.shape[1],
                    "silhouette": b.silhouette(S, labels),
                    "coherence": coherence(S, labels),
                    "stability_ari": stab,
                    "stability_sd": stab_std,
                    "sizes": np.bincount(labels, minlength=K).astype(int).tolist(),
                })

        df = pd.DataFrame(cols)
        profiles = df if profiles is None else pd.concat([profiles, df], axis=1)

    profiles.insert(0, "muni_index", np.arange(len(profiles)))
    summary = pd.DataFrame(summary_rows)

    profiles_path = os.path.join(out_dir, "behavioral_cluster_labels.csv")
    summary_path = os.path.join(out_dir, "behavioral_cluster_summary.csv")
    profiles.to_csv(profiles_path, index=False)
    summary.to_csv(summary_path, index=False)
    return profiles_path, summary_path, profiles, summary


def main():
    print("Behavioural clustering -- trend + volatility + crisis impact + recovery\n")
    for name, filename in b.FEATURE_SETS.items():
        X = b.load_series(filename)
        fam = feature_families(X)
        ablation(name, fam)
        combined_typology(name, fam)
    profiles_path, summary_path, profiles, _ = export_label_combinations()
    print(f"Wrote {profiles.shape[1] - 1} behavioural label combinations -> {profiles_path}")
    print(f"Wrote behavioural clustering summary -> {summary_path}")


if __name__ == "__main__":
    main()
