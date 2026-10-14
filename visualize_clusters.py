"""Visualize cluster labels on a map and as per-cluster time series.

Usage:
    python clustering_ts/visualize_clusters.py --feature births
    python clustering_ts/visualize_clusters.py --feature all --labels clustering_ts/data/cluster_labels/labels_3clusters_multi.txt

Produces two compact small-multiples figures per label file (matching the grid style
of ``compare_algorithms.py``): a ``*__maps_grid.png`` choropleth grid and a
``*__timeseries_grid.png`` of per-cluster median+IQR trajectories -- instead of one PNG
per subplot. A behavioural-profile CSV (``feature__lens`` columns) is laid out as
rows=feature sets x cols=lenses with ordinal band colouring and a shared low->high
colourbar; a plain integer label file renders one map plus a per-feature time-series row
with a categorical group legend.
"""
import argparse
import importlib.util
import os
import re
import sys

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_DIR)


def _load(mod, fname):
    spec = importlib.util.spec_from_file_location(mod, os.path.join(_DIR, fname))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sort_labels(labels):
    unique = pd.Series(labels).dropna().unique().tolist()
    return sorted(unique, key=lambda value: (str(type(value)), str(value)))


def _feature_keys(raw_feature, feature_sets):
    if raw_feature.lower() == "all":
        return list(feature_sets.keys())

    features = [feature.strip() for feature in raw_feature.split(",") if feature.strip()]
    unknown = [feature for feature in features if feature not in feature_sets]
    if unknown:
        available = ", ".join(feature_sets.keys())
        raise ValueError(f"Unknown feature set(s): {', '.join(unknown)}. Available: {available}, all")
    return features


def _label_paths(path):
    if not os.path.exists(path):
        alt_path = None
        if "behavioral" in path:
            alt_path = path.replace("behavioral", "behavioural")
        elif "behavioural" in path:
            alt_path = path.replace("behavioural", "behavioral")
        if alt_path and os.path.exists(alt_path):
            print(f"Labels path '{path}' not found; using '{alt_path}' instead.")
            path = alt_path

    if os.path.isdir(path):
        paths = [
            os.path.join(path, fname)
            for fname in sorted(os.listdir(path))
            if fname.lower().endswith((".txt", ".csv"))
        ]
    elif os.path.isfile(path):
        paths = [path]
    else:
        raise FileNotFoundError(f"Labels path '{path}' not found")

    if not paths:
        raise FileNotFoundError(f"No label files found in '{path}'")
    return paths


def _read_simple_labels(path):
    try:
        labels = np.loadtxt(path)
    except Exception:
        labels = pd.read_csv(path, header=None).iloc[:, 0].values
    labels = np.asarray(labels)
    try:
        return labels.astype(int)
    except Exception:
        return np.round(labels.astype(float)).astype(int)


def _is_label_column(series):
    if series.name == "muni_index" or str(series.name).endswith("_uncertainty"):
        return False
    if pd.api.types.is_numeric_dtype(series):
        values = series.dropna().to_numpy()
        if len(values) == 0:
            return False
        return np.allclose(values, np.round(values))
    return 1 < series.nunique(dropna=True) <= 12


def _read_label_sets(path, label_column=None, n_expected=None, feature_filter=None):
    """Return [(method_name, labels)] for txt labels or csv profile columns."""
    stem = os.path.splitext(os.path.basename(path))[0]

    if not path.lower().endswith(".csv"):
        return [(stem, _read_simple_labels(path), None)]

    df = pd.read_csv(path)
    if n_expected is not None and len(df) != n_expected:
        raise ValueError(f"CSV label file has {len(df)} rows, expected {n_expected}.")

    if label_column:
        if label_column not in df.columns:
            raise ValueError(f"Column '{label_column}' not found in {path}")
        return [(f"{stem}_{label_column}", df[label_column].to_numpy(), label_column)]

    candidate_cols = [col for col in df.columns if _is_label_column(df[col])]
    if feature_filter:
        prefixes = tuple(f"{feature}__" for feature in feature_filter)
        scoped_cols = [col for col in candidate_cols if col.startswith(prefixes)]
        if scoped_cols:
            candidate_cols = scoped_cols
    if not candidate_cols:
        raise ValueError("no label-like columns found")

    return [
        (f"{stem}_{col}", df[col].to_numpy(), col)
        for col in candidate_cols
    ]


def _load_nis_codes(path, n_expected):
    if not path or not os.path.exists(path):
        return None
    try:
        codes = np.loadtxt(path, dtype=float).astype(int)
    except Exception as exc:
        print(f"Could not read NIS code order '{path}': {exc}. Falling back to index alignment.")
        return None

    if len(codes) < n_expected:
        print(
            f"NIS code order '{path}' has {len(codes)} rows, expected at least {n_expected}. "
            "Falling back to index alignment."
        )
        return None
    return codes[:n_expected]


def _load_geodata(path):
    try:
        import geopandas as gpd
    except Exception as exc:
        raise RuntimeError(
            "geopandas is required for map output. Run with the project venv "
            "or install geopandas in the active environment."
        ) from exc

    gdf = gpd.read_file(path)
    if gdf.crs is not None and str(gdf.crs) != "EPSG:4326":
        gdf = gdf.to_crs("EPSG:4326")
    return gdf


def _align_geodata(gdf, labels, n_samples, nis_codes=None):
    labels = np.asarray(labels)
    n_labels = min(len(labels), n_samples)
    labels = labels[:n_labels]

    if nis_codes is not None and "CODE_INS" in gdf.columns:
        label_df = pd.DataFrame({"CODE_INS": nis_codes[:n_labels], "cluster": labels})
        map_gdf = gdf.copy()
        map_gdf["CODE_INS"] = map_gdf["CODE_INS"].astype(int)
        map_gdf = map_gdf.merge(label_df, on="CODE_INS", how="inner")
        if len(map_gdf) == 0:
            print("NIS-code join produced no geometries. Falling back to index alignment.")
        else:
            return map_gdf, labels

    if len(gdf) != n_labels:
        print(
            f"Map features ({len(gdf)}) and labels ({n_labels}) differ. "
            f"Using the first {n_labels} geometries by index."
        )
    map_gdf = gdf.iloc[:n_labels].copy()
    map_gdf["cluster"] = labels[: len(map_gdf)]
    return map_gdf, labels[: len(map_gdf)]


# --------------------------------------------------------------- compact grid style
# Reuse the small-multiples layout of compare_algorithms.py (rows x cols of small
# subplots, tight spacing, one shared legend) so every label set renders as a single
# compact figure instead of one PNG per subplot.
_BL = _load("baseline_traditional", "baseline_traditional.py")
BASE_YEAR = _BL.BASE_YEAR
CRISIS_WINDOWS = _BL.CRISIS_WINDOWS
FEATURE_ORDER = list(_BL.FEATURE_SETS)
LENS_ORDER = ["level", "trend", "volatility"]

# Dutch display labels for figure headers (keys stay English so they still match the data).
NL_LABEL = {
    "births": "geboortes",
    "deaths": "sterftes",
    "internal_immigration": "interne immigratie",
    "internal_emigration": "interne emigratie",
    "external_immigration": "externe immigratie",
    "level": "niveau",
    "trend": "trend",
    "volatility": "volatiliteit",
}


def _nl(key, wrap=False):
    """Dutch display label for a feature-set/lens key; underscores -> line breaks."""
    text = NL_LABEL.get(key, str(key))
    return text.replace(" ", "\n") if wrap else text


# Dutch labels for the ordinal band names used in the time-series legend (display only;
# the CSV keeps the English band values). q-fallback labels (lens[:3]_q#) keep their number.
BAND_NL = {
    "low": "laag", "mid": "midden", "high": "hoog",
    "falling": "dalend", "flat": "vlak", "rising": "stijgend",
    "steady": "stabiel", "moderate": "matig", "spiky": "grillig",
}
_QPREFIX_NL = {"lev": "niv", "tre": "tre", "vol": "vol"}


def _band_nl(band):
    """Dutch display label for a band value (word bands + lens_q# fallbacks)."""
    if band in BAND_NL:
        return BAND_NL[band]
    if isinstance(band, str) and "_q" in band:
        pre, q = band.split("_q", 1)
        return f"{_QPREFIX_NL.get(pre, pre)}_q{q}"
    return str(band)
_FAMILIES = [
    ["low", "mid", "high"],
    ["falling", "flat", "rising"],
    ["steady", "moderate", "spiky"],
]


def _ordinal_cmap(name="viridis", lo=0.10, hi=0.90, n=256):
    from matplotlib.colors import LinearSegmentedColormap

    base = plt.get_cmap(name)
    return LinearSegmentedColormap.from_list(f"{name}_t", base(np.linspace(lo, hi, n)))


_ORD_CMAP = _ordinal_cmap()


def _parse_feature_lens(col):
    """Return (feature, lens) if col is a ``feature__lens`` profile column, else None."""
    if not col:
        return None
    parts = str(col).split("__")
    if len(parts) == 2 and parts[0] in FEATURE_ORDER:
        return parts[0], parts[1]
    return None


def _ordinal_order(values):
    """Bands/labels ordered by intensity (numeric value, ``_qN`` suffix, or named family)."""
    vals = list(pd.Series(values).dropna().unique())
    try:
        nums = [float(v) for v in vals]
        return [v for _, v in sorted(zip(nums, vals), key=lambda p: p[0])]
    except (ValueError, TypeError):
        pass
    svals = [str(v) for v in vals]
    if all(re.search(r"_q(\d+)$", s) for s in svals):
        keyed = sorted(zip(vals, svals), key=lambda p: int(re.search(r"_q(\d+)$", p[1]).group(1)))
        return [v for v, _ in keyed]
    for fam in _FAMILIES:
        if set(svals) <= set(fam):
            return [v for v in fam if v in svals]
    return sorted(vals, key=str)


def _ordinal_palette(order):
    n = len(order)
    positions = np.linspace(0, 1, n) if n > 1 else np.array([0.5])
    return {band: _ORD_CMAP(p) for band, p in zip(order, positions)}


def _categorical_palette(order):
    cmap = plt.get_cmap("tab10", max(len(order), 1))
    return {band: ("#bdbdbd" if band == -1 else cmap(i)) for i, band in enumerate(order)}


def _add_ordinal_colorbar(fig, title, y):
    sm = plt.cm.ScalarMappable(cmap=_ORD_CMAP, norm=plt.Normalize(0, 1))
    cax = fig.add_axes([0.37, y, 0.26, 0.012])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["laag", "hoog"])
    cb.ax.tick_params(labelsize=8)
    cax.set_title(title, fontsize=8)


def _map_aspect(gdf):
    """Displayed width/height of the map as geopandas renders it (geographic CRS)."""
    minx, miny, maxx, maxy = gdf.total_bounds
    lat = np.deg2rad((miny + maxy) / 2)
    return (maxx - minx) / ((maxy - miny) / np.cos(lat))


def _plot_map_grid(gdf, nis_codes, cells, rows, cols, out_path, title, ordinal, n_samples):
    """Small-multiples choropleth: rows x cols of maps, one figure. ``cells`` maps
    (row_key, col_key) -> labels; missing cells render blank."""
    # Size each cell to the *plotted* extent's aspect so the choropleth fills it (no
    # vertical whitespace from fitting a wide, short region into a near-square cell). The
    # label rows cover only part of the shapefile (e.g. Flanders), so measure the aligned
    # subset -- not the full country -- which is much wider than it is tall.
    ref_labels = next(iter(cells.values()))
    ref_gdf, _ = _align_geodata(gdf, ref_labels, n_samples, nis_codes)
    ref_gdf = ref_gdf[ref_gdf.geometry.notna()]
    bounds = ref_gdf.total_bounds
    cell_w = 3.1
    cell_h = cell_w / _map_aspect(ref_gdf)
    top_in, bot_in = 0.5, 0.7
    fig_w, fig_h = cell_w * len(cols), cell_h * len(rows) + top_in + bot_in
    fig, axes = plt.subplots(len(rows), len(cols),
                             figsize=(fig_w, fig_h), squeeze=False)
    shared_order = None
    if not ordinal:
        all_labels = np.concatenate([np.asarray(v) for v in cells.values()])
        shared_order = _sort_labels(all_labels)
        palette = _categorical_palette(shared_order)
    for r, rk in enumerate(rows):
        for c, ck in enumerate(cols):
            ax = axes[r][c]
            labels = cells.get((rk, ck))
            if labels is None:
                ax.set_axis_off()
                continue
            order = _ordinal_order(labels) if ordinal else shared_order
            cell_palette = _ordinal_palette(order) if ordinal else palette
            map_gdf, _ = _align_geodata(gdf, labels, n_samples, nis_codes)
            map_gdf = map_gdf[map_gdf.geometry.notna()].copy()
            map_gdf["cluster_color"] = [cell_palette.get(v, "#dddddd") for v in map_gdf["cluster"]]
            map_gdf.plot(color=map_gdf["cluster_color"], linewidth=0.15,
                         edgecolor="black", ax=ax)
            ax.set_xlim(bounds[0], bounds[2])
            ax.set_ylim(bounds[1], bounds[3])
            ax.set_axis_off()
            if ordinal:
                ax.text(0.02, 0.98, f"k={len(order)}", transform=ax.transAxes,
                        va="top", ha="left", fontsize=6, color="#666666")
            if r == 0 and ck:
                ax.set_title(_nl(ck), fontsize=12)
            if c == 0:
                ax.text(-0.03, 0.5, _nl(rk, wrap=True), transform=ax.transAxes,
                        rotation=90, va="center", ha="center", fontsize=9,
                        fontweight="bold", linespacing=0.9)
    if ordinal:
        _add_ordinal_colorbar(fig, "clustervolgorde (per cel, eigen k)", y=0.42 * bot_in / fig_h)
    else:
        handles = [mpatches.Patch(color=palette[b], label=f"groep {b}") for b in shared_order]
        fig.legend(handles=handles, loc="lower center", ncol=len(shared_order),
                   fontsize=9, frameon=True)
    fig.suptitle(title, fontsize=13)
    fig.subplots_adjust(left=0.04, right=0.995,
                        bottom=bot_in / fig_h, top=1 - top_in / fig_h,
                        wspace=0.01, hspace=0.04)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_timeseries_grid(X_by_feature, cells, rows, cols, feature_of, out_path, title, ordinal, n_samples):
    """Small-multiples per-cluster median+IQR time series matching the map grid.

    ``feature_of(row_key, col_key)`` selects which feature series a cell plots; each cell
    overlays one median trajectory (mean over channels) + IQR band per group, crisis
    windows shaded."""
    top_in, bot_in = 0.6, (0.15 if ordinal else 0.55)
    fig_w, fig_h = 3.4 * len(cols), 2.9 * len(rows) + top_in + bot_in
    fig, axes = plt.subplots(len(rows), len(cols),
                             figsize=(fig_w, fig_h), squeeze=False, sharex=True)
    shared_order = None
    if not ordinal:
        all_labels = np.concatenate([np.asarray(v) for v in cells.values()])
        shared_order = _sort_labels(all_labels)
        palette = _categorical_palette(shared_order)
    for r, rk in enumerate(rows):
        for c, ck in enumerate(cols):
            ax = axes[r][c]
            labels = cells.get((rk, ck))
            feature = feature_of(rk, ck)
            if labels is None or feature not in X_by_feature:
                ax.set_axis_off()
                continue
            X = X_by_feature[feature]
            n = min(len(labels), n_samples, X.shape[0])
            labels = np.asarray(labels)[:n]
            series = X.mean(axis=2)[:n]
            years = np.arange(BASE_YEAR, BASE_YEAR + X.shape[1])
            order = _ordinal_order(labels) if ordinal else shared_order
            cell_palette = _ordinal_palette(order) if ordinal else palette
            for (cs, ce) in CRISIS_WINDOWS:
                ax.axvspan(cs - 0.4, ce + 0.4, color="#bbbbbb", alpha=0.25, linewidth=0)
            handles = []
            for band in order:
                grp = series[labels == band]
                if len(grp) == 0:
                    continue
                med = np.median(grp, axis=0)
                q25, q75 = np.percentile(grp, [25, 75], axis=0)
                color = cell_palette[band]
                ax.fill_between(years, q25, q75, color=color, alpha=0.15, linewidth=0)
                line, = ax.plot(years, med, color=color, linewidth=1.6,
                                label=f"{_band_nl(band)} (n={int((labels == band).sum())})")
                handles.append(line)
            ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5)
            ax.tick_params(labelsize=7)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if ordinal:
                ax.legend(handles=handles, fontsize=5.5, frameon=True, loc="best",
                          handlelength=1.1, borderpad=0.3, labelspacing=0.2)
            if r == 0 and ck:
                ax.set_title(_nl(ck), fontsize=12)
            if c == 0:
                ax.set_ylabel(_nl(rk), fontsize=10, fontweight="bold")
    if not ordinal:
        handles = [plt.Line2D([0], [0], color=palette[b], lw=2, label=f"groep {b}")
                   for b in shared_order]
        fig.legend(handles=handles, loc="lower center", ncol=len(shared_order),
                   fontsize=9, frameon=True)
    fig.suptitle(title, fontsize=13)
    fig.subplots_adjust(bottom=bot_in / fig_h, top=1 - top_in / fig_h,
                        wspace=0.12, hspace=0.12)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--feature",
        default="births",
        help="feature set key (births|internal_immigration|external_immigration), comma-separated list, or all",
    )
    parser.add_argument(
        "--labels",
        default=os.path.join(_DIR, "data", "cluster_labels"),
        help="labels file, profile CSV, or directory containing label files",
    )
    parser.add_argument(
        "--label-column",
        default=None,
        help="column to use when --labels points to a profile CSV",
    )
    parser.add_argument(
        "--shapefile",
        default=os.path.join(_ROOT, "belgium_municipalities_shape", "gemeenten_refnis_2025.geojson"),
        help="GeoJSON/shapefile for municipalities",
    )
    parser.add_argument(
        "--nis-codes",
        default=os.path.join(_ROOT, "notebooks", "refnis_codes_new.txt"),
        help="NIS-code order matching rows in the input time-series matrix",
    )
    parser.add_argument("--out", default=".", help="output directory")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    baseline = _load("baseline_traditional", "baseline_traditional.py")
    try:
        features = _feature_keys(args.feature, baseline.FEATURE_SETS)
    except ValueError as exc:
        print(exc)
        sys.exit(1)

    X_by_feature = {
        feature: baseline.load_series(baseline.FEATURE_SETS[feature])
        for feature in features
    }
    n_samples = next(iter(X_by_feature.values())).shape[0]
    nis_codes = _load_nis_codes(args.nis_codes, n_samples)

    try:
        gdf = _load_geodata(args.shapefile)
    except Exception as exc:
        print(exc)
        sys.exit(1)

    for label_path in _label_paths(args.labels):
        try:
            feature_filter = None if args.feature.lower() == "all" else features
            label_sets = _read_label_sets(
                label_path,
                args.label_column,
                n_expected=n_samples,
                feature_filter=feature_filter,
            )
        except ValueError as exc:
            print(f"Skipping {label_path}: {exc}")
            continue

        stem = os.path.splitext(os.path.basename(label_path))[0]
        grid_cells, feats, lenses, standalone = {}, set(), set(), []
        for method, labels, col in label_sets:
            if len(labels) != n_samples:
                verb = "shorter" if len(labels) < n_samples else "longer"
                print(f"{method}: labels {verb} ({len(labels)}) than data ({n_samples}); extra samples ignored.")
            parsed = _parse_feature_lens(col)
            if parsed:
                grid_cells[parsed] = labels
                feats.add(parsed[0])
                lenses.add(parsed[1])
            else:
                standalone.append((method, labels))

        # Profile CSV: feature x lens grid (ordinal bands, shared low->high colorbar).
        if grid_cells:
            rows = [f for f in FEATURE_ORDER if f in feats] + sorted(feats - set(FEATURE_ORDER))
            cols = [l for l in LENS_ORDER if l in lenses] + sorted(lenses - set(LENS_ORDER))
            m = _plot_map_grid(
                gdf, nis_codes, grid_cells, rows, cols,
                os.path.join(args.out, f"{stem}__maps_grid.png"),
                "Clusterkaarten  (rijen: feature-sets, kolommen: lenzen)",
                ordinal=True, n_samples=n_samples)
            print(f"Saved map grid: {m}")
            t = _plot_timeseries_grid(
                X_by_feature, grid_cells, rows, cols, lambda rk, ck: rk,
                os.path.join(args.out, f"{stem}__timeseries_grid.png"),
                "Tijdreeksen per cluster  (mediaan + IQR; crisisperiodes gearceerd)",
                ordinal=True, n_samples=n_samples)
            print(f"Saved timeseries grid: {t}")

        # Standalone partitions (e.g. integer label files): categorical shared legend.
        if standalone:
            map_cells = {(method, ""): labels for method, labels in standalone}
            ts_cells = {(method, feature): labels
                        for method, labels in standalone for feature in features}
            rows = [method for method, _ in standalone]
            m = _plot_map_grid(
                gdf, nis_codes, map_cells, rows, [""],
                os.path.join(args.out, f"{stem}__maps_grid.png"),
                "Clusterkaarten", ordinal=False, n_samples=n_samples)
            print(f"Saved map grid: {m}")
            t = _plot_timeseries_grid(
                X_by_feature, ts_cells, rows, features, lambda rk, ck: ck,
                os.path.join(args.out, f"{stem}__timeseries_grid.png"),
                "Tijdreeksen per cluster  (mediaan + IQR; crisisperiodes gearceerd)",
                ordinal=False, n_samples=n_samples)
            print(f"Saved timeseries grid: {t}")


if __name__ == "__main__":
    main()
