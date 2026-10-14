"""Population per municipality-year, aligned to ``muni_index`` (sorted refnis), 2010-2022.

Needed by the size-artifact preprocessing ablations (empirical-Bayes shrinkage and
log-population regression) and by the "does the transform break the size artifact?"
diagnostic. The subtlety is a NIS-vintage mismatch: the ts-matrices / ``normed_demography``
use the post-2025-fusion refnis codes (285 municipalities), but every population source in
this project predates the 1-Jan-2025 Flemish fusions. So 12 of the 285 codes are new fused
municipalities with no direct population row.

We resolve those 12 by *spatial containment* rather than a hand-typed crosswalk: each new
2025 polygon (``gemeenten_refnis_2025.geojson``) is matched to the pre-fusion polygons whose
representative point falls inside it (``belgium_municipalities_shape.shp``, the 589-commune
vintage whose CODE_INS matches the population file), and the constituents' populations are
summed. This reproduces the official 2025 fusions exactly, including the two that cross an
arrondissement boundary (Zwijndrecht -> 46030, Kortessem -> 71072).

geopandas is used only here, once, to build ``data/input_clustering/population_by_muni.csv``
(285 x 13). Everything downstream reads that cache, so the ablation stays numpy/pandas-only.
"""
import os

import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_DIR)
CACHE = os.path.join(_DIR, "data", "input_clustering", "population_by_muni.csv")

_INWONERS = os.path.join(_ROOT, "bevolkingsstats", "inwoners_leeftijd_geslacht.xlsx")
_OLD_SHP = os.path.join(_ROOT, "belgium_municipalities_shape", "belgium_municipalities_shape.shp")
_NEW_GEOJSON = os.path.join(_ROOT, "belgium_municipalities_shape", "gemeenten_refnis_2025.geojson")
_PROFILES = os.path.join(_DIR, "data", "cluster_labels", "behavioural_profiles_named.csv")

YEARS = list(range(2010, 2023))          # matches N_TIMEPOINTS = 13 (2010-2022)


def _muni_index_refnis():
    """refnis per muni_index (row order of the ts-matrices), ascending by muni_index."""
    prof = pd.read_csv(_PROFILES).sort_values("muni_index")
    return prof["refnis"].astype(int).to_numpy()


def _pop_by_old_nis():
    """{(old_nis, year): inhabitants} summed over age x sex from the detailed source."""
    inw = pd.read_excel(_INWONERS, names=["Jaar", "levensfase", "geslacht", "nis", "Inwoners"],
                        skipfooter=3)
    inw = inw[inw["Jaar"].isin(YEARS)]
    tot = inw.groupby(["nis", "Jaar"])["Inwoners"].sum()
    return tot.unstack("Jaar").reindex(columns=YEARS)      # index = old nis, cols = years


def _fusion_crosswalk(new_codes):
    """{new_refnis: [old_nis, ...]} for post-2025 fused codes, by spatial containment."""
    import geopandas as gpd                                # local import: cache-build only
    old = gpd.read_file(_OLD_SHP).to_crs(31370)
    new = gpd.read_file(_NEW_GEOJSON).to_crs(31370)
    old["CODE_INS"] = old["CODE_INS"].astype(int)
    new["CODE_INS"] = new["CODE_INS"].astype(int)
    old_pt = old.copy()
    old_pt["geometry"] = old.representative_point()
    xwalk = {}
    for nc in new_codes:
        poly = new.loc[new["CODE_INS"] == nc, "geometry"].iloc[0]
        xwalk[nc] = old_pt.loc[old_pt.within(poly), "CODE_INS"].tolist()
    return xwalk


def build(verbose=True):
    """Build the (285, 13) population matrix aligned to muni_index and cache it."""
    refnis = _muni_index_refnis()
    pop_old = _pop_by_old_nis()
    have = set(pop_old.index)

    direct = [r for r in refnis if r in have]
    fused = [int(r) for r in refnis if r not in have]
    xwalk = _fusion_crosswalk(fused) if fused else {}

    rows = []
    for r in refnis:
        if r in have:
            vals = pop_old.loc[r].to_numpy(float)
        else:
            parts = xwalk[int(r)]
            missing = [p for p in parts if p not in have]
            if missing:
                raise ValueError(f"fused {r}: constituent(s) absent from population source: {missing}")
            vals = pop_old.loc[parts].sum(0).to_numpy(float)
        rows.append(vals)
    P = np.vstack(rows)
    if np.isnan(P).any():
        bad = refnis[np.isnan(P).any(1)]
        raise ValueError(f"NaN population for refnis {bad.tolist()}")

    df = pd.DataFrame(P, columns=[str(y) for y in YEARS])
    df.insert(0, "refnis", refnis)
    df.insert(0, "muni_index", np.arange(len(refnis)))
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    df.to_csv(CACHE, index=False)
    if verbose:
        print(f"Population matrix {P.shape}: {len(direct)} direct, {len(fused)} fused via spatial crosswalk")
        for nc, parts in xwalk.items():
            print(f"  {nc} <- {parts}")
        print(f"Wrote {CACHE}")
    return df


def load():
    """(285, 13) population array aligned to muni_index; builds the cache on first use."""
    if not os.path.exists(CACHE):
        build(verbose=False)
    df = pd.read_csv(CACHE)
    return df[[str(y) for y in YEARS]].to_numpy(float)


def load_mean():
    """Per-municipality mean population over 2010-2022 (285,), aligned to muni_index."""
    return load().mean(1)


if __name__ == "__main__":
    build()
