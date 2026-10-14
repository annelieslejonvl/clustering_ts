"""Rebuild ``scores_by_rep_feature_algo.csv`` across every representation x feature set.

``compare_algorithms.py`` evaluates one representation per run; the by-representation
scores table (consumed by ``nb_behavioral.ipynb``) is the concatenation of all seven
representations x every feature set x every algorithm. This driver reproduces that
concatenation in one pass, so adding a feature set (e.g. deaths) regenerates the whole
table consistently instead of stitching per-representation runs by hand.
"""

import os

import pandas as pd

import compare_algorithms as ca

b, bc = ca.b, ca.bc

OUT = os.path.join(ca._DIR, "data", "cluster_labels", "scores_by_rep_feature_algo.csv")
ABLATION_RECOMMENDED = os.path.join(
    ca._DIR, "data", "cluster_labels", "preprocessing_ablation_recommended.csv")


def add_ablation_recommendations(df):
    """Attach the recommended preprocessing ablation result to each score row.

    The core scores are still one row per (feature set, representation, algorithm).
    The ablation recommendation is defined per (feature set, representation), so its
    columns are repeated across the four algorithm rows. Keeping them in this table
    makes the downstream LaTeX score tables self-contained.
    """
    if not os.path.exists(ABLATION_RECOMMENDED):
        return df

    rec = pd.read_csv(ABLATION_RECOMMENDED).rename(columns={
        "flow": "feature_set",
        "choice": "ablation_choice",
        "algorithm": "ablation_algorithm",
        "silhouette": "ablation_silhouette",
        "stability_ari": "ablation_stability_ari",
        "pop_coherence": "ablation_pop_coherence",
        "d_sil_vs_robust": "ablation_d_sil_vs_robust",
        "d_stab_vs_robust": "ablation_d_stab_vs_robust",
        "basis": "ablation_basis",
    })
    cols = [
        "feature_set", "representation", "ablation_choice", "ablation_algorithm",
        "ablation_silhouette", "ablation_stability_ari", "ablation_pop_coherence",
        "ablation_d_sil_vs_robust", "ablation_d_stab_vs_robust", "ablation_basis",
    ]
    return df.merge(
        rec[cols],
        on=["feature_set", "representation"],
        how="left",
        validate="many_to_one",
    )


def build():
    rows = []
    for feature, filename in b.FEATURE_SETS.items():
        fam = bc.feature_families(b.load_series(filename))
        for rep_name, S in bc.representations(fam).items():
            _, metric_rows = ca.run_all_algos(S, fam)
            for r in metric_rows:
                rows.append({
                    "representation": rep_name,
                    "feature_set": feature,
                    "algorithm": r["algorithm"],
                    "silhouette": r["silhouette"],
                    "coherence": r["coherence"],
                    "stability_ari": r["stability_ari"],
                    "sizes": r["sizes"],
                })
    return add_ablation_recommendations(pd.DataFrame(rows))


if __name__ == "__main__":
    df = build()
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df)} rows -> {OUT}")
    print(df["feature_set"].value_counts())
