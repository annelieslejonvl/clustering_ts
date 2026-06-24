"""Multi-view clustering: several complementary lenses, each revealing a different dynamic.

We established that combining all behavioural features into one representation dilutes the
signal, and that different feature families partition the municipalities *differently*
(low cross-family ARI). The right conclusion is not "find the single true clustering" --
there isn't one, the data is a gradient on most axes -- but to maintain a small set of
**views**, each capturing one coherent dynamic, validate each, and quantify how
differently they carve the 285 municipalities.

Views (each robust-scaled, clustered independently at k):
  level        -- cross-sectional mean profile (composition / size). Sharp, stable, but
                  trend-agnostic: tells you *what kind* of municipality, not how it moves.
  trend        -- per-feature slope. Direction of change; a gradient, soft groups.
  volatility   -- std of first differences. How fluctuating; the most separable dynamic.
  crisis_resp  -- crisis-2015 + crisis-2020 + recovery descriptors. How it responded to
                  the synchronized shocks.

For each view: size balance (with a degenerate-cluster flag), silhouette, stability
(subsample ARI), and self-coherence. Then a cross-view ARI matrix: low off-diagonal
values mean the views genuinely reveal different structure -- a municipality can be
"high-volatility" yet "mid-trend" yet "small-composition". That multiplicity *is* the
finding: report a profile across views, not one cluster label.

numpy + pandas only; reuses baseline_traditional, trend_clustering, behavioral_clustering.
"""

import importlib.util
import os

import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))


def _load(mod, fname):
    spec = importlib.util.spec_from_file_location(mod, os.path.join(_DIR, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


b = _load("b", "baseline_traditional.py")
tc = _load("tc", "trend_clustering.py")
bh = _load("bh", "behavioral_clustering.py")

K = 3


def views(X):
    """Return an ordered dict {view_name: (n, d) robust-scaled representation}."""
    fam = bh.feature_families(X)
    return {
        "level":       bh.scaled(X.mean(1)),
        "trend":       bh.scaled(fam["trend"]),
        "volatility":  bh.scaled(fam["volatility"]),
        "crisis_resp": np.column_stack([bh.scaled(fam[k])
                                        for k in ("crisis2015", "crisis2020", "recovery")]),
    }


def _intensity_order(S, labels, k):
    """Per group: n and mean scaled intensity on this view (one axis), low->high."""
    rows = []
    for l in range(k):
        mask = labels == l
        rows.append((l, int(mask.sum()), float(S[mask].mean()) if mask.any() else 0.0))
    rows.sort(key=lambda r: r[2])
    band = ["low ", "mid ", "high"]
    return "  ".join(f"{band[i]}(g{l},n={n}):{v:+.2f}" for i, (l, n, v) in enumerate(rows))


def run(name, X):
    n = X.shape[0]
    min_size = max(3, int(0.03 * n))
    V = views(X)
    print(f"== {name}  X={X.shape}  (degenerate flag '*' if a cluster < {min_size}) ==")
    labels = {}
    for vn, S in V.items():
        lab = b.kmeans(S, K, seed=0)
        labels[vn] = lab
        sizes = np.bincount(lab, minlength=K)
        degen = "*" if sizes.min() < min_size else " "
        sil = b.silhouette(S, lab)
        coh = bh.coherence(S, lab)
        stab, std = tc.stability(S, K, tc.ALGOS["KMeans"])
        print(f"  [{vn:11s}] dims={S.shape[1]:3d} sizes={str(sizes.tolist()):17s}{degen} "
              f"sil={sil:+.3f} coherence={coh:.3f} stability={stab:.3f}±{std:.3f}")
        print(f"        {_intensity_order(S, lab, K)}")

    # cross-view agreement: how differently the views carve the municipalities.
    vn_list = list(V)
    print("  cross-view agreement (ARI):")
    print("        " + "".join(f"{v[:6]:>8s}" for v in vn_list))
    for a in vn_list:
        cells = "".join(f"{b.adjusted_rand_index(labels[a], labels[c]):+8.2f}" for c in vn_list)
        print(f"        {a[:6]:>6s}{cells}")
    print()


def main():
    print("Multi-view clustering -- complementary lenses on distinct dynamics\n")
    for name, filename in b.FEATURE_SETS.items():
        run(name, b.load_series(filename))


if __name__ == "__main__":
    main()
