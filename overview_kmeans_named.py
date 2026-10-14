"""Concise, high-resolution KMeans-only cluster maps with municipality names.

For every variable x behavioural representation we render ONE large choropleth of the
KMeans (k=3) partition, with all 285 municipality names labelled. This is the readable,
report-ready counterpart of ``overview_by_variable.py`` (which packs 7 representations x 4
algorithms into one small-multiples grid): here we keep only KMeans and blow each map up so
the names are legible.

Names come from ``BELGIUM_-_Municipalities.geojson`` (CODE_INS -> Communes); the cluster
partition is joined onto ``gemeenten_refnis_2025.geojson`` by CODE_INS through the row-order
NIS list, exactly like ``visualize_clusters.py``. Report colour theme + Dutch headers reuse
``overview_by_variable.py``.

Per variable the 7 representations are tiled into ONE grid figure. Municipality names are
optional (``--names`` / ``--no-names``): the labelled grid is meant for an appendix, the clean
one for the main text. Polygon fills are rasterised and PNGs palette-quantised, so files stay
small enough to upload (e.g. to Prism); PDF keeps the names as sharp vector text.

Output: figs/by_variable/kmeans_named/<variable>__grid[_named].{pdf,png}

Usage:
    python overview_kmeans_named.py                       # named grids, all variables (appendix)
    python overview_kmeans_named.py --no-names            # clean grids for the main text
    python overview_kmeans_named.py --variable mortality --format png
    python overview_kmeans_named.py --per-map --representation level,trend
"""
import argparse
import importlib.util
import os

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_DIR)


def _load(mod, fname):
    spec = importlib.util.spec_from_file_location(mod, os.path.join(_DIR, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ov = _load("overview_by_variable", "overview_by_variable.py")
vc = _load("visualize_clusters", "visualize_clusters.py")
bc = _load("behavioral_clustering", "behavioral_clustering.py")

NAME_SOURCE = os.path.join(_ROOT, "belgium_municipalities_shape",
                           "BELGIUM_-_Municipalities.geojson")


def _name_lookup(path=NAME_SOURCE):
    """CODE_INS (int) -> municipality name (nicely cased Dutch/‘Communes’ column)."""
    import geopandas as gpd
    g = gpd.read_file(path)
    name_col = next((c for c in ("Communes", "ADMUNADU", "ADMUNAGE") if c in g.columns), None)
    if name_col is None:
        raise RuntimeError(f"No name column in {path}: {list(g.columns)}")
    codes = g["CODE_INS"].astype(int)
    return dict(zip(codes, g[name_col].astype(str)))


HALO = [pe.withStroke(linewidth=1.4, foreground="white")]


def _save(fig, base_path, dpi, formats, png_colors=256):
    """Write the figure in the requested formats.

    - ``pdf``: vector -- text stays text, so names are razor-sharp at any zoom and the file
      is tiny (few hundred KB for a 285-polygon choropleth). Best for uploading.
    - ``png``: rasterised at ``dpi`` then palette-quantised (these maps use only a handful of
      colours), which shrinks the file several-fold with no visible loss.
    """
    written = []
    for fmt in formats:
        path = f"{base_path}.{fmt}"
        if fmt == "pdf":
            # vector text + rasterised polygons; dpi sets the embedded-bitmap resolution
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
        else:
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            try:
                from PIL import Image
                im = Image.open(path).convert("RGB")
                im.quantize(colors=png_colors, method=Image.FASTOCTREE) \
                  .save(path, optimize=True)
            except Exception as exc:
                print(f"  (PNG palette-optimise skipped: {exc})")
        written.append(path)
    return written


def _draw_named_map(ax, map_gdf, names, bounds, fontsize, show_names=True):
    """Draw one KMeans choropleth onto ``ax``; optionally label every municipality.

    The polygon fills are rasterised (``set_rasterized``) so a PDF export embeds them as a
    compact bitmap instead of tens of thousands of vector vertices x 7 panels, while the
    municipality names stay vector text -- razor-sharp at any zoom, small file. With
    ``show_names=False`` you get a clean, tiny map for the main text; the labelled version is
    meant for an appendix."""
    map_gdf.plot(color=map_gdf["cluster_color"], linewidth=0.25,
                 edgecolor="#fbfbfb", ax=ax)
    for coll in ax.collections:
        coll.set_rasterized(True)
    if show_names:
        for code, pt in zip(map_gdf["CODE_INS"], map_gdf.geometry.representative_point()):
            name = names.get(int(code))
            if not name:
                continue
            ax.text(pt.x, pt.y, name, ha="center", va="center", fontsize=fontsize,
                    color=ov.TEXTCOL, path_effects=HALO, clip_on=True)
    ax.set_xlim(bounds[0], bounds[2]); ax.set_ylim(bounds[1], bounds[3])
    ax.set_axis_off()


def _prep(gdf, nis_codes, labels):
    """Align labels to geometries and attach per-municipality theme colours."""
    map_gdf, _ = vc._align_geodata(gdf, labels, len(labels), nis_codes)
    map_gdf = map_gdf[map_gdf.geometry.notna()].copy()
    map_gdf["cluster_color"] = [ov._cluster_color(v) for v in map_gdf["cluster"]]
    return map_gdf


def _legend(fig_or_ax, **kw):
    handles = [plt.matplotlib.patches.Patch(color=ov._cluster_color(i), label=f"groep {i}")
               for i in range(ov.K)]
    return fig_or_ax.legend(handles=handles, ncol=ov.K, frameon=True,
                            labelcolor=ov.TEXTCOL, **kw)


def _plot_named_map(gdf, nis_codes, labels, names, base_path, title, dpi, fontsize,
                    formats, cell_w=20.0, show_names=True):
    map_gdf = _prep(gdf, nis_codes, labels)
    aspect = vc._map_aspect(map_gdf)
    fig, ax = plt.subplots(figsize=(cell_w, cell_w / aspect + 0.8))
    _draw_named_map(ax, map_gdf, names, map_gdf.total_bounds, fontsize, show_names)
    _legend(ax, loc="lower center", fontsize=11, bbox_to_anchor=(0.5, -0.02))
    ax.set_title(title, fontsize=15, color=ov.TEXTCOL)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.02)
    out = _save(fig, base_path, dpi, formats)
    plt.close(fig)
    return out


def _plot_named_grid(gdf, nis_codes, labels_by_rep, names, base_path, variable,
                     dpi, fontsize, cols, cell_w, formats, show_names=True, algo=None):
    """One figure per variable: the 7 representations tiled in a grid, KMeans only.

    Each cell keeps the full standalone map width (``cell_w``) so the names stay as legible
    as in the single-map version -- the whole canvas just grows with the number of columns."""
    reps = list(labels_by_rep)
    prepped = {rep: _prep(gdf, nis_codes, labels_by_rep[rep]) for rep in reps}
    bounds = next(iter(prepped.values())).total_bounds
    aspect = vc._map_aspect(next(iter(prepped.values())))
    cell_h = cell_w / aspect
    n = len(reps)
    rows = -(-n // cols)                       # ceil

    top_in, bot_in = 0.9, 0.7
    fig_w = cell_w * cols
    fig_h = cell_h * rows + top_in + bot_in
    fig, axes = plt.subplots(rows, cols, figsize=(fig_w, fig_h), squeeze=False)
    for idx, rep in enumerate(reps):
        ax = axes[idx // cols][idx % cols]
        _draw_named_map(ax, prepped[rep], names, bounds, fontsize, show_names)
        ax.set_title(ov.REP_NL.get(rep, rep), fontsize=15, color=ov.TEXTCOL)
    for idx in range(n, rows * cols):          # blank the unused cells
        axes[idx // cols][idx % cols].set_axis_off()

    _legend(fig, loc="lower center", fontsize=13, bbox_to_anchor=(0.5, bot_in / fig_h * 0.15))
    fig.suptitle(f"Clusterkaarten ({algo or 'KMeans'}) -- {ov.VAR_NL.get(variable, variable)}",
                 fontsize=19, color=ov.TEXTCOL)
    fig.subplots_adjust(left=0.004, right=0.996, top=1 - top_in / fig_h,
                        bottom=bot_in / fig_h, wspace=0.01, hspace=0.06)
    out = _save(fig, base_path, dpi, formats)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variable", default="all",
                    help=f"variable key, comma list, or 'all' ({', '.join(ov.VARIABLES)})")
    ap.add_argument("--representation", default="all",
                    help="representation key, comma list, or 'all'")
    ap.add_argument("--algorithm", default="all",
                    help=f"clustering algorithm, comma list, or 'all' "
                         f"({', '.join(ov.tc.ALGOS)})")
    ap.add_argument("--out", default=os.path.join(_DIR, "figs", "by_variable", "kmeans_named"))
    ap.add_argument("--shapefile",
                    default=os.path.join(_ROOT, "belgium_municipalities_shape",
                                         "gemeenten_refnis_2025.geojson"))
    ap.add_argument("--nis-codes",
                    default=os.path.join(_ROOT, "notebooks", "refnis_codes_new.txt"))
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--fontsize", type=float, default=3.5)
    ap.add_argument("--cols", type=int, default=2,
                    help="columns in the per-variable representation grid")
    ap.add_argument("--cell-width", type=float, default=None,
                    help="width (inches) of each map cell (default: 20 with names for "
                         "legibility, 6 without -- clean maps don't need the extra size)")
    ap.add_argument("--per-map", action="store_true",
                    help="also emit one standalone figure per (variable x representation)")
    ap.add_argument("--format", default="pdf,png",
                    help="output formats, comma list of pdf/png (pdf = small vector, sharp "
                         "names; png = palette-optimised raster)")
    ap.add_argument("--names", action=argparse.BooleanOptionalAction, default=True,
                    help="label every municipality (--names, for an appendix) or leave the "
                         "maps clean and small (--no-names, for the main text)")
    args = ap.parse_args()
    formats = [f.strip().lower() for f in args.format.split(",") if f.strip()]
    suffix = "_named" if args.names else ""
    cell_width = args.cell_width if args.cell_width is not None else (20.0 if args.names else 6.0)

    variables = list(ov.VARIABLES) if args.variable == "all" else \
        [v.strip() for v in args.variable.split(",") if v.strip()]
    unknown = [v for v in variables if v not in ov.VARIABLES]
    if unknown:
        raise ValueError(f"Unknown variable(s): {unknown}. Available: {list(ov.VARIABLES)}, all")

    algos = list(ov.tc.ALGOS) if args.algorithm == "all" else \
        [a.strip() for a in args.algorithm.split(",") if a.strip()]
    unknown_algos = [a for a in algos if a not in ov.tc.ALGOS]
    if unknown_algos:
        raise ValueError(f"Unknown algorithm(s): {unknown_algos}. Available: {list(ov.tc.ALGOS)}, all")

    os.makedirs(args.out, exist_ok=True)
    gdf = vc._load_geodata(args.shapefile)
    names = _name_lookup()

    for var in variables:
        X = ov.b.load_series(ov.VARIABLES[var])
        n_samples = X.shape[0]
        nis_codes = vc._load_nis_codes(args.nis_codes, n_samples)
        grid = ov.compute_variable_grid(X)               # {rep: {algo: labels}}
        reps = list(grid) if args.representation == "all" else \
            [r.strip() for r in args.representation.split(",") if r.strip()]
        unknown_reps = [r for r in reps if r not in grid]
        if unknown_reps:
            print(f"Skipping unknown representation(s) for {var}: {unknown_reps}")
        reps = [r for r in reps if r in grid]

        for algo in algos:
            labels_by_rep = {rep: grid[rep][algo] for rep in reps}
            base = os.path.join(args.out, f"{var}__{algo}__grid{suffix}")
            for p in _plot_named_grid(gdf, nis_codes, labels_by_rep, names, base, var,
                                      args.dpi, args.fontsize, args.cols, cell_width,
                                      formats, show_names=args.names, algo=algo):
                print(f"Saved {p}  ({os.path.getsize(p) / 1e6:.1f} MB)")

            if args.per_map:
                for rep in reps:
                    title = (f"Clusterkaart ({algo}) -- {ov.VAR_NL.get(var, var)}, "
                             f"{ov.REP_NL.get(rep, rep)}")
                    b = os.path.join(args.out, f"{var}__{algo}__{rep}{suffix}")
                    for p in _plot_named_map(gdf, nis_codes, labels_by_rep[rep], names, b,
                                             title, args.dpi, args.fontsize, formats,
                                             show_names=args.names):
                        print(f"Saved {p}  ({os.path.getsize(p) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
