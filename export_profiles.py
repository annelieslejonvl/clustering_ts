"""Export the multi-view behavioural profile for every municipality.

Turns the multi-view finding into the usable artifact. For each feature set (births,
internal immigration, external immigration) and each orthogonal lens (level, trend,
volatility), we:

  1. let the lens choose its OWN k by stability -- different dynamics support different
     numbers of groups (volatility is more separable than trend), so k is not forced to 3
     everywhere; it is selected in [MIN_K..MAX_K] by max subsample-ARI stability, with a
     degenerate-cluster guard (no group below ~3% of n);
  2. order the groups by intensity and give them readable band labels
     (low/mid/high, falling/flat/rising, steady/moderate/spiky);
  3. write one row per municipality with its band on every (feature_set, lens) axis.

The lenses are near-orthogonal, so a municipality's row is a genuine multi-axis profile
(e.g. "small composition, flat trend, spiky volatility"), not a single cluster label.

Municipality identity: the NIS-code files in the repo are null-corrupted, so rows are
keyed by positional index (0..n-1) matching the order of the ts_matrix CSVs. Drop a clean
NIS list in the same order to join on ``muni_index``.

numpy + pandas only. Output: data/cluster_labels/behavioural_profiles.csv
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
bh = _load("bh", "behavioral_clustering.py")
mv = _load("mv", "multiview_clustering.py")

MIN_K, MAX_K = 3, 6

# Lenses to export (the three validated, near-orthogonal axes). crisis_resp is excluded:
# too noisy to stand alone (stability 0.44-0.85, degenerate on external).
LENSES = ("level", "trend", "volatility")

BANDS = {
    "level":      ["low", "mid", "high"],
    "trend":      ["falling", "flat", "rising"],
    "volatility": ["steady", "moderate", "spiky"],
}


def select_k(S, lens):
    """Pick k in [MIN_K..MAX_K] maximising stability, disqualifying degenerate partitions.

    Returns (k, labels, stability). Falls back to the most balanced partition (largest
    minimum cluster) if no k yields a non-degenerate split."""
    n = S.shape[0]
    min_size = max(3, int(0.03 * n))
    cand = {}
    for k in range(MIN_K, MAX_K + 1):
        lab = b.kmeans(S, k, seed=0)
        if np.bincount(lab, minlength=k).min() == 0:
            continue
        stab, _ = tc.stability(S, k, tc.ALGOS["KMeans"])
        cand[k] = (lab, stab, int(np.bincount(lab, minlength=k).min()))
    clean = {k: v for k, v in cand.items() if v[2] >= min_size}
    pool = clean or cand
    best_k = max(pool, key=lambda k: pool[k][1] if clean else pool[k][2])
    lab, stab, _ = pool[best_k]
    return best_k, lab, stab


def banded(S, labels, k, lens):
    """Map cluster ids to ordinal band labels ordered by mean intensity on this lens."""
    order = sorted(range(k), key=lambda l: S[labels == l].mean() if (labels == l).any() else 0)
    vocab = BANDS[lens] if k == len(BANDS[lens]) else [f"{lens[:3]}_q{i+1}" for i in range(k)]
    rank = {cid: vocab[i] for i, cid in enumerate(order)}
    return np.array([rank[c] for c in labels], dtype=object)


def main():
    out = None
    summary = []
    for fs_name, filename in b.FEATURE_SETS.items():
        X = b.load_series(filename)
        V = mv.views(X)
        n = X.shape[0]
        cols = {}
        for lens in LENSES:
            S = V[lens]
            k, lab, stab = select_k(S, lens)
            bands = banded(S, lab, k, lens)
            cols[f"{fs_name}__{lens}"] = bands
            dist = pd.Series(bands).value_counts().to_dict()
            summary.append((fs_name, lens, k, round(stab, 3), dist))
        df = pd.DataFrame(cols)
        out = df if out is None else pd.concat([out, df], axis=1)

    out.insert(0, "muni_index", np.arange(len(out)))
    out_dir = os.path.join(_DIR, "data", "cluster_labels")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "behavioural_profiles.csv")
    out.to_csv(path, index=False)

    print("Per-lens k selection (own k by stability, degenerate-guarded):\n")
    print(f"  {'feature_set':22s} {'lens':11s} k  stability  band distribution")
    for fs_name, lens, k, stab, dist in summary:
        print(f"  {fs_name:22s} {lens:11s} {k}  {stab:.3f}     {dist}")
    print(f"\nWrote {len(out)} municipality profiles x {out.shape[1]-1} axes -> {path}")
    print("\nExample profiles (first 8 municipalities):")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(out.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
