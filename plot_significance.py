"""Report figure for the clustering significance test.

Renders a feature_set x lens heatmap: colour = significance strength (-log10 of the
Holm-adjusted p), each cell annotated with the observed test statistic and the z-score against
the null. Cells that survive Holm at 0.05 are outlined; non-significant cells are muted, so the
"which axes carry real structure" story reads at a glance.

Works for either test (same schema), selected with ``--test``:
  permutation -> significance.csv (statistic = silhouette, independent-feature null)
  sigclust    -> sigclust.csv     (statistic = cluster index, single-Gaussian Monte-Carlo null)

matplotlib only. Output: figs/significance_heatmap.png or figs/sigclust_heatmap.png
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

# per-test config: (csv, output, statistic column, cell label, subtitle)
TESTS = {
    "permutation": dict(
        csv="significance.csv", out="significance_heatmap.png", stat="obs", stat_label="sil",
        title="Significantie van clusterstructuur\n"
              "permutatie-nulmodel met onafhankelijke features (B=999)\n"
              "olijf omkadering = significant (Holm 0.05)"),
    "sigclust": dict(
        csv="sigclust.csv", out="sigclust_heatmap.png", stat="ci", stat_label="CI",
        title="Significantie van clusterstructuur (SigClust)\n"
              "enkelvoudig-Gaussiaans Monte-Carlo-nulmodel (nsim=999)\n"
              "olijf omkadering = significant (Holm 0.05)"),
}

# --- report colour theme ---------------------------------------------------------------
MAINCOL1 = "#4B6C7A"   # dark blue-grey (high significance)
MAINCOL2 = "#71A3B8"
MAINCOL3 = "#8ED2EE"   # light blue
GRAY1 = "#EDEDED"      # muted (non-significant / p~1)
ACCENT = "#C1BB67"     # pal3col3 / primcol -- significant outline + p=.05 marker
TEXTCOL = "#34444A"
THEME_CMAP = LinearSegmentedColormap.from_list(
    "report_seq", [GRAY1, MAINCOL3, MAINCOL2, MAINCOL1])

_DIR = os.path.dirname(os.path.abspath(__file__))

LENSES = ["level", "trend", "volatility", "crisis2015", "crisis2020", "recovery"]
LENS_LABEL = {"level": "Niveau", "trend": "Trend", "volatility": "Volatiliteit",
              "crisis2015": "Crisis\n2015", "crisis2020": "Crisis\n2020",
              "recovery": "Herstel"}
# fixed flow order, Dutch labels
FLOWS = ["births", "deaths", "internal_immigration", "internal_emigration",
         "external_immigration"]
FLOW_LABEL = {
    "births": "geboortes", "deaths": "sterftes",
    "internal_immigration": "interne\nimmigratie",
    "internal_emigration": "interne\nemigratie",
    "external_immigration": "externe\nimmigratie",
}
PCAP = 3.0  # -log10(p) cap: p=0.001 (the B=999 floor) -> 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", choices=list(TESTS), default="permutation",
                    help="which significance test's CSV to plot")
    args = ap.parse_args()
    cfg = TESTS[args.test]
    csv = os.path.join(_DIR, "data", "cluster_labels", cfg["csv"])
    out = os.path.join(_DIR, "figs", cfg["out"])
    stat, stat_label = cfg["stat"], cfg["stat_label"]

    df = pd.read_csv(csv)
    flows = [f for f in FLOWS if f in set(df.feature_set)]
    idx = {(r["feature_set"], r["lens"]): r for r in df.to_dict("records")}

    nlp = np.full((len(flows), len(LENSES)), np.nan)   # colour: -log10(p_holm)
    for i, f in enumerate(flows):
        for j, l in enumerate(LENSES):
            r = idx.get((f, l))
            if r is not None:
                nlp[i, j] = min(-np.log10(max(r["p_holm"], 1e-4)), PCAP)

    fig, ax = plt.subplots(figsize=(1.35 * len(LENSES) + 1.4, 6.0))
    im = ax.imshow(nlp, vmin=0, vmax=PCAP, cmap=THEME_CMAP, aspect="auto")

    thr = -np.log10(0.05)  # significance threshold on the colour scale
    for i, f in enumerate(flows):
        for j, l in enumerate(LENSES):
            r = idx.get((f, l))
            if r is None:
                continue
            sig = bool(r["significant_0.05"])
            txt = f"{stat_label} {r[stat]:+.2f}\nz {r['z']:+.0f}\np {r['p_holm']:.3f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if nlp[i, j] > PCAP * 0.5 else TEXTCOL,
                    fontweight="bold" if sig else "normal")
            if sig:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor=ACCENT, linewidth=3.0))

    ax.set_xticks(range(len(LENSES)), [LENS_LABEL[l] for l in LENSES], fontsize=11,
                  color=TEXTCOL)
    ax.set_yticks(range(len(flows)), [FLOW_LABEL[f] for f in flows], fontsize=10,
                  color=TEXTCOL)
    ax.set_xlabel("lens (dynamiek)", fontsize=11, color=TEXTCOL)
    ax.tick_params(length=0, colors=TEXTCOL)
    for s in ax.spines.values():
        s.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(r"significantie  $-\log_{10}(p_{\mathrm{Holm}})$", fontsize=10,
                   labelpad=22, color=TEXTCOL)
    cbar.ax.tick_params(colors=TEXTCOL)
    cbar.outline.set_edgecolor(TEXTCOL)
    cbar.ax.axhline(thr, color=ACCENT, linewidth=2.0)
    cbar.ax.text(0.5, thr + 0.05, "p=.05", color=TEXTCOL, ha="center",
                 va="bottom", fontsize=8, fontweight="bold")

    ax.set_title(cfg["title"], fontsize=12, color=TEXTCOL)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
