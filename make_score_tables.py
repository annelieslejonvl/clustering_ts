"""Regenerate the ``scores_by_rep_feature_algo_<featureset>.tex`` performance tables.

Every table cell is a (representation x algorithm) clustering result. A result is only
*admissible* if its partition has at least ``MIN_CLUSTERS`` non-empty clusters and every
cluster holds at least ``MIN_CLUSTER_SIZE`` municipalities -- the same rule the figures use
to pick the optimal algorithm (optimal_algorithm.optimal_map). A high silhouette carried by
a 2-3 municipality cluster is not a usable typology, so such results must not win the
best-per-metric marking or drive any downstream numbers.

Rendering:
    * best admissible value per (representation, metric)  -> ``\\textbf{...}``
    * inadmissible value (cluster < MIN_CLUSTER_SIZE, or < MIN_CLUSTERS clusters)
                                                          -> ``...$^\\dagger$`` (never bold)
    * missing value                                       -> ``--``

The dagger marker needs no LaTeX package; a caption note explains it.
"""
import ast
import os

import pandas as pd

from optimal_algorithm import MIN_CLUSTER_SIZE

_DIR = os.path.dirname(os.path.abspath(__file__))
SCORES_CSV = os.path.join(_DIR, "data", "cluster_labels", "scores_by_rep_feature_algo.csv")
ABLATION_RECOMMENDED = os.path.join(
    _DIR, "data", "cluster_labels", "preprocessing_ablation_recommended.csv")
# Output next to the report sources (repo root), where the existing .tex files live.
OUT_DIR = os.path.dirname(_DIR)

MIN_CLUSTERS = 3

algos = ["KMeans", "GMM", "Ward", "Spectral"]
reps = ["level", "trend", "volatility", "crisis2015",
        "crisis2020", "recovery", "all_combined"]
rep_labels = {
    "level": "niveau",
    "trend": "trend",
    "volatility": "volatiliteit",
    "crisis2015": "crisis 2015",
    "crisis2020": "crisis 2020",
    "recovery": "herstel",
    "all_combined": "alles",
}
feature_labels = {
    "births": "fertiliteit",
    "deaths": "mortaliteit",
    "internal_immigration": "interne immigratie",
    "internal_emigration": "interne emigratie",
    "external_immigration": "externe immigratie",
}
metrics = ["silhouette", "coherence", "stability_ari"]
metric_labels = {
    "silhouette": "sil.",
    "coherence": "coh.",
    "stability_ari": "stab.",
}
ablation_cols = [
    "ablation_choice",
    "ablation_algorithm",
    "ablation_silhouette",
    "ablation_pop_coherence",
    "ablation_stability_ari",
    "ablation_d_sil_vs_robust",
    "ablation_d_pop_coherence_vs_robust",
]


def _esc(s):
    """Escape LaTeX-unsafe underscores in a display label."""
    return str(s).replace("_", r"\_")


def _signed_2(v):
    if pd.isna(v):
        return "--"
    rounded = round(float(v), 2)
    if rounded == 0:
        rounded = 0.0
    return f"{rounded:+.2f}"


def add_ablation_recommendations(df):
    """Ensure the score table contains recommended preprocessing columns."""
    if set(ablation_cols).issubset(df.columns):
        return df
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
        "d_pop_coherence_vs_robust": "ablation_d_pop_coherence_vs_robust",
        "d_stab_vs_robust": "ablation_d_stab_vs_robust",
        "basis": "ablation_basis",
    })
    if ("ablation_d_pop_coherence_vs_robust" not in rec.columns
            and "ablation_pop_coherence" in rec.columns):
        transform_csv = os.path.join(
            _DIR, "data", "cluster_labels", "preprocessing_ablation_transform.csv")
        if os.path.exists(transform_csv):
            robust = (pd.read_csv(transform_csv)
                      .query("preprocessing == 'robust'")
                      [["flow", "representation", "pop_coherence"]]
                      .rename(columns={
                          "flow": "feature_set",
                          "pop_coherence": "robust_pop_coherence",
                      }))
            rec = rec.merge(
                robust, on=["feature_set", "representation"], how="left",
                validate="one_to_one")
            rec["ablation_d_pop_coherence_vs_robust"] = (
                rec["ablation_pop_coherence"] - rec["robust_pop_coherence"]).round(3)
            rec = rec.drop(columns=["robust_pop_coherence"])

    cols = [
        "feature_set", "representation", "ablation_choice", "ablation_algorithm",
        "ablation_silhouette", "ablation_stability_ari", "ablation_pop_coherence",
        "ablation_d_sil_vs_robust", "ablation_d_pop_coherence_vs_robust",
        "ablation_d_stab_vs_robust", "ablation_basis",
    ]
    df = df.drop(columns=[c for c in df.columns if c.startswith("ablation_")],
                 errors="ignore")
    return df.merge(
        rec[cols],
        on=["feature_set", "representation"],
        how="left",
        validate="many_to_one",
    )


def _admissible(sizes_cell):
    """A partition is admissible iff it has >= MIN_CLUSTERS non-empty clusters and its
    smallest non-empty cluster has >= MIN_CLUSTER_SIZE members."""
    sizes = ast.literal_eval(sizes_cell) if isinstance(sizes_cell, str) else sizes_cell
    nonzero = [s for s in sizes if s > 0]
    return len(nonzero) >= MIN_CLUSTERS and min(nonzero) >= MIN_CLUSTER_SIZE


def convert_to_latex(res_df, featureset):
    sub = res_df[res_df.feature_set == featureset]
    has_ablation = set(ablation_cols).issubset(sub.columns)

    wide = (sub.pivot(index="representation", columns="algorithm", values=metrics)
            .reindex(index=reps,
                     columns=pd.MultiIndex.from_product([metrics, algos])))
    # Admissibility per (representation, algorithm), aligned to the wide layout.
    adm = (sub.assign(adm=sub["sizes"].map(_admissible))
           .pivot(index="representation", columns="algorithm", values="adm")
           .reindex(index=reps, columns=algos))

    rows = []
    for m in metrics:
        for a in algos:
            row = {"maat": metric_labels[m], "algoritme": _esc(a)}
            for rep in reps:
                # Best is chosen ONLY among admissible results for this (rep, metric); an
                # inadmissible partition can never be marked best, even with a higher score.
                cand = {aa: wide.loc[rep, (m, aa)] for aa in algos
                        if bool(adm.loc[rep, aa]) and pd.notna(wide.loc[rep, (m, aa)])}
                best = max(cand, key=cand.get) if cand else None
                v = wide.loc[rep, (m, a)]
                if pd.isna(v):
                    row[rep_labels[rep]] = "--"
                    continue
                s = f"{v:.2f}"
                if not bool(adm.loc[rep, a]):
                    s = rf"{s}$^\dagger$"          # excluded: too few / too small clusters
                elif a == best:
                    s = rf"\textbf{{{s}}}"
                row[rep_labels[rep]] = s
            rows.append(row)

    if has_ablation:
        ab = (sub[["representation"] + ablation_cols]
              .drop_duplicates("representation")
              .set_index("representation")
              .reindex(reps))
        ab_rows = [
            ("voorb.", "ablation_choice", lambda v: "--" if pd.isna(v) else _esc(v)),
            ("alg.", "ablation_algorithm", lambda v: "--" if pd.isna(v) else _esc(v)),
            ("sil.", "ablation_silhouette", lambda v: "--" if pd.isna(v) else f"{v:.2f}"),
            ("coh.", "ablation_pop_coherence", lambda v: "--" if pd.isna(v) else f"{v:.2f}"),
            ("stab.", "ablation_stability_ari", lambda v: "--" if pd.isna(v) else f"{v:.2f}"),
            (r"$\Delta$ sil.", "ablation_d_sil_vs_robust", _signed_2),
            (r"$\Delta$ coh.", "ablation_d_pop_coherence_vs_robust", _signed_2),
        ]
        for label, col, fmt in ab_rows:
            row = {"maat": "ablatie", "algoritme": label}
            for rep in reps:
                row[rep_labels[rep]] = fmt(ab.loc[rep, col])
            rows.append(row)

    disp = pd.DataFrame(rows)
    disp = disp[["maat", "algoritme"] + [rep_labels[rep] for rep in reps]]

    caption = (f"Clusteringperformantie per representatie en algoritme "
               f"({feature_labels.get(featureset, _esc(featureset))}). "
               rf"Vet = beste toegelaten waarde per maat; $^\dagger$ = uitgesloten "
               rf"(cluster $<$ {MIN_CLUSTER_SIZE} gemeenten, of minder dan {MIN_CLUSTERS} "
               r"clusters), nooit kandidaat als beste waarde. Rijen zijn getransponeerd: "
               r"elke representatie is een kolom. Het ablatieblok rapporteert de "
               r"aanbevolen voorbewerking, het geselecteerde algoritme, sil., coh., "
               r"stab., $\Delta$ sil. en $\Delta$ coh. tegenover robuuste voorbewerking. "
               r"Een voorbewerking wordt enkel gekozen als ze de silhouette met minstens "
               r"0,01 verbetert; anders blijft de robuuste basislijn behouden. "
               r"$\Delta$-rijen tonen `--' wanneer de robuuste basislijn zelf behouden is "
               r"(geen verschil) of niet toelaatbaar is (geen geldige basislijn).")
    latex = disp.to_latex(
        index=False,
        escape=False,
        caption=caption,
        label=f"tab:{featureset}_clustering",
    )

    lines = latex.splitlines()
    begin_table = next(i for i, ln in enumerate(lines) if ln.startswith(r"\begin{table}"))
    lines.insert(begin_table + 1, r"\small")
    if has_ablation:
        # Visually separate the ordinary algorithm rows from the preprocessing rows.
        ab_row = next(i for i, ln in enumerate(lines) if ln.startswith(r"ablatie &"))
        lines.insert(ab_row, r"\midrule")
    latex = "\n".join(lines) + "\n"

    out = os.path.join(OUT_DIR, f"scores_by_rep_feature_algo_{featureset}.tex")
    with open(out, "w") as f:
        f.write(latex)
    return out


def main():
    res_df = add_ablation_recommendations(pd.read_csv(SCORES_CSV))
    for featureset in res_df["feature_set"].drop_duplicates():
        out = convert_to_latex(res_df, featureset)
        n_excl = int((~res_df[res_df.feature_set == featureset]["sizes"]
                      .map(_admissible)).sum())
        print(f"{featureset:22s} -> {out}  ({n_excl} excluded cells)")


if __name__ == "__main__":
    main()
