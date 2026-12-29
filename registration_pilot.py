#!/usr/bin/env python3
"""Small, outcome-blind HEST nucleus correspondence pilot (no gene expression).

Install: python -m pip install "shapely>=2" numpy scipy pyarrow matplotlib huggingface_hub
Login (after accepting HEST's access terms): hf auth login
Run:     python registration_pilot.py
         python registration_pilot.py --sample TENX199
         python registration_pilot.py --self-test

Both inputs are HEST *H&E-aligned nucleus* GeoParquet files, not transcript
files or Xenium whole-cell boundaries. Geometry is in full-resolution H&E
pixels. This script measures correspondence; it does not warp/register images.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import shapely
from scipy.spatial import cKDTree

REPO = "MahmoodLab/hest"
# HEST_v1_3_0.csv, pixel_size_um_estimated, rounded to six decimals.
PIXEL_SIZES = {"NCBI783": 0.273960, "TENX199": 0.274062}


@dataclass
class Nuclei:
    polygons: np.ndarray
    xy: np.ndarray
    ids: list[str]
    source_rows: np.ndarray
    total_rows: int
    excluded_rows: int


def decode_id(v):
    if isinstance(v, (bytes, bytearray, memoryview)):
        return bytes(v).decode("utf-8", errors="replace")
    return str(v)


def load_nuclei(path: Path) -> Nuclei:
    """Read only the primary WKB geometry and optional ID column."""
    pf = pq.ParquetFile(path)
    columns = pf.schema_arrow.names
    metadata = pf.schema_arrow.metadata or {}
    geo = json.loads(metadata[b"geo"]) if b"geo" in metadata else {}
    geom_col = geo.get("primary_column", "geometry")
    if geom_col not in columns:
        raise ValueError(f"No primary geometry in {path.name}; columns: {columns}")
    encoding = geo.get("columns", {}).get(geom_col, {}).get("encoding", "WKB")
    if encoding.upper() != "WKB":
        raise ValueError(f"{path.name}: unsupported geometry encoding {encoding!r}; expected WKB.")
    id_col = next((v for v in ("cell_id", "id", "__index_level_0__") if v in columns), None)
    table = pq.read_table(path, columns=[geom_col] + ([id_col] if id_col else []))
    raw = table[geom_col].to_pylist()
    geoms = shapely.from_wkb(np.asarray(raw, dtype=object), on_invalid="ignore")
    types = shapely.get_type_id(geoms)
    keep = np.isin(types, [3, 6]) & shapely.is_valid(geoms) & (shapely.area(geoms) > 0)
    rows = np.flatnonzero(keep)
    polygons = geoms[keep]
    if not len(polygons):
        raise ValueError(f"No valid Polygon/MultiPolygon nuclei in {path.name}.")
    centers = shapely.centroid(polygons)
    xy = np.column_stack((shapely.get_x(centers), shapely.get_y(centers)))
    finite = np.isfinite(xy).all(axis=1)
    rows, polygons, xy = rows[finite], polygons[finite], xy[finite]
    if not len(rows):
        raise ValueError(f"No finite nucleus centroids in {path.name}.")
    values = table[id_col].to_pylist() if id_col else None
    ids = [decode_id(values[int(i)]) if values is not None else str(i) for i in rows]
    print(f"{path.name}: {len(rows):,} valid nuclei; {len(raw)-len(rows):,} excluded invalid/nonpolygon rows")
    print(f"  Geometry: {geom_col}; centroid bounds (px): {xy.min(axis=0).round(1)} to {xy.max(axis=0).round(1)}")
    return Nuclei(polygons, xy, ids, rows, len(raw), len(raw)-len(rows))


def select_roi(cv: Nuclei, pixel_size: float, roi_um: float, seed: int):
    """Seeded random non-overlapping grid tile, selected from CellViT alone.

    This is a feasibility sample, not an unbiased estimator for the whole slide.
    Never inspect gene expression or Xenium matching quality when choosing ROI.
    """
    width = roi_um / pixel_size
    grid = np.floor(cv.xy / width).astype(np.int64)
    tiles, counts = np.unique(grid, axis=0, return_counts=True)
    pool = np.flatnonzero((counts >= 100) & (counts <= 500))
    if len(pool):
        tile_id = int(np.random.default_rng(seed).choice(pool))
        selection = "seeded random among CellViT grid tiles with 100–500 centroids"
    else:
        # Deterministic count-based fallback, not agreement-based selection.
        tile_id = int(np.argmin(np.abs(counts - 300)))
        selection = "fallback: CellViT tile closest to 300 nuclei (no 100–500 tile available)"
    x, y = tiles[tile_id] * width
    return (float(x), float(y), float(x+width), float(y+width)), selection, int(len(pool))


def inside(xy: np.ndarray, box, pad=0.0):
    x0, y0, x1, y1 = box
    return (xy[:, 0] >= x0-pad) & (xy[:, 0] < x1+pad) & (xy[:, 1] >= y0-pad) & (xy[:, 1] < y1+pad)


def match_nuclei(cv: Nuclei, xe: Nuclei, roi, pixel_size: float,
                 max_distance_um: float, min_iou: float):
    """Greedy one-to-one matching, highest IoU first; distance then row order break ties.

    Padded candidate pool permits matches that lie just across the core ROI edge.
    Counts and match fractions use core centroids only for each segmentation.
    """
    radius = max_distance_um / pixel_size
    cv_core, xe_core = inside(cv.xy, roi), inside(xe.xy, roi)
    cv_idx = np.flatnonzero(inside(cv.xy, roi, radius))
    xe_idx = np.flatnonzero(inside(xe.xy, roi, radius))
    candidates = []
    if len(cv_idx) and len(xe_idx):
        neighbors = cKDTree(xe.xy[xe_idx]).query_ball_point(cv.xy[cv_idx], r=radius)
        for i, neighbor in zip(cv_idx, neighbors):
            for local_j in neighbor:
                j = int(xe_idx[local_j]); i = int(i)
                a, b = cv.polygons[i], xe.polygons[j]
                inter = a.intersection(b).area
                union = a.area + b.area - inter
                iou = inter / union if union > 0 else 0.0
                if iou >= min_iou:
                    d = float(np.linalg.norm(cv.xy[i]-xe.xy[j])*pixel_size)
                    candidates.append((-iou, d, i, j))
    # Do not allow the same nucleus to be used more than once on either side.
    candidates.sort()
    used_cv, used_xe, matches = set(), set(), []
    for neg_iou, dist, i, j in candidates:
        if i in used_cv or j in used_xe:
            continue
        used_cv.add(i); used_xe.add(j)
        if cv_core[i] or xe_core[j]:
            matches.append((i, j, -neg_iou, dist))
    return cv_core, xe_core, matches, len(candidates)


def write_csv(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(headers); w.writerows(rows)


def summarize(cv, xe, roi, cv_core, xe_core, matches, pixel_size, max_distance, min_iou,
              sample, selection, n_tiles, n_candidates, seed, out):
    cv_matches = {i: (j, iou, dist) for i, j, iou, dist in matches}
    xe_matches = {j: (i, iou, dist) for i, j, iou, dist in matches}
    n_cv, n_xe = int(cv_core.sum()), int(xe_core.sum())
    n_cv_m = sum(bool(cv_core[i]) for i in cv_matches)
    n_xe_m = sum(bool(xe_core[j]) for j in xe_matches)
    # Use anchored CellViT-core pairs for these two descriptive statistics.
    core_pairs = [(iou, dist) for i, j, iou, dist in matches if cv_core[i]]
    data = {
        "sample": sample, "seed": seed, "roi_bounds_he_pixels": list(roi),
        "roi_selection": selection, "eligible_roi_tiles": n_tiles,
        "pixel_size_um": pixel_size, "max_centroid_distance_um": max_distance,
        "min_iou": min_iou, "matching_algorithm": "greedy descending IoU, then distance, then row index",
        "cellvit_total_file_rows": cv.total_rows, "xenium_total_file_rows": xe.total_rows,
        "cellvit_invalid_or_nonpolygon_rows": cv.excluded_rows,
        "xenium_invalid_or_nonpolygon_rows": xe.excluded_rows,
        "cellvit_nuclei_core_roi": n_cv, "xenium_nuclei_core_roi": n_xe,
        "cellvit_matched_core_roi": n_cv_m, "xenium_matched_core_roi": n_xe_m,
        "cellvit_match_fraction_core_roi": n_cv_m/n_cv if n_cv else None,
        "xenium_match_fraction_core_roi": n_xe_m/n_xe if n_xe else None,
        "candidate_pairs_padded_roi_passing_thresholds": n_candidates,
        "median_iou_matched_cellvit_core": float(np.median([p[0] for p in core_pairs])) if core_pairs else None,
        "median_centroid_distance_um_matched_cellvit_core": float(np.median([p[1] for p in core_pairs])) if core_pairs else None,
        "interpretation": "One selected ROI; agreement between two segmentations, not independent registration accuracy or whole-slide coverage. Medians are conditional on accepted matches.",
    }
    (out/"summary.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    write_csv(out/"matches.csv", ["cellvit_id", "xenium_id", "cellvit_file_row", "xenium_file_row",
              "cellvit_in_core_roi", "xenium_in_core_roi", "iou", "centroid_distance_um"],
              ([cv.ids[i], xe.ids[j], int(cv.source_rows[i]), int(xe.source_rows[j]),
                bool(cv_core[i]), bool(xe_core[j]), iou, dist] for i,j,iou,dist in matches))
    rows = []
    for label, nuclei, core, match_map, other in (("CellViT", cv, cv_core, cv_matches, xe),
                                                  ("Xenium", xe, xe_core, xe_matches, cv)):
        for i in np.flatnonzero(core):
            m = match_map.get(int(i))
            rows.append([label, nuclei.ids[i], int(nuclei.source_rows[i]), *nuclei.xy[i],
                         bool(m), other.ids[m[0]] if m else "", m[1] if m else "", m[2] if m else ""])
    write_csv(out/"nucleus_status.csv", ["segmentation", "id", "file_row", "centroid_x_he_px", "centroid_y_he_px",
              "matched", "matched_other_id", "iou", "distance_um"], rows)
    print("\nPilot results (one ROI, not whole slide):")
    print(json.dumps(data, indent=2))
    return data


def overlay(cv, xe, roi, pixel_size, seed, out, sample, summary, max_distance):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    x0, y0, x1, y1 = roi
    origin = np.array([x0, y0]); scale = pixel_size
    palette = [(cv, "#176bbb"), (xe, "#df7c16")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    core = np.flatnonzero(inside(cv.xy, roi))
    if len(core):
        # Choose zoom anchor uniformly from CellViT ROI, without seeing match quality.
        p = cv.xy[int(np.random.default_rng(seed+1).choice(core))]
    else:
        p = np.array([(x0+x1)/2, (y0+y1)/2])
    half = 25/scale
    zoom = (float(p[0]-half), float(p[1]-half), float(p[0]+half), float(p[1]+half))
    for ax, bounds, subtitle in zip(axs, (roi, zoom), ("Selected ROI", "Seeded 50 µm zoom")):
        for nuclei, color in palette:
            lines = []
            # Include nearby polygons whose outlines can cross the visible region.
            for k in np.flatnonzero(inside(nuclei.xy, bounds, pad=25/scale)):
                geom = nuclei.polygons[k]
                for poly in (geom.geoms if geom.geom_type == "MultiPolygon" else [geom]):
                    lines.append((np.asarray(poly.exterior.coords)-origin)*scale)
                    lines.extend((np.asarray(r.coords)-origin)*scale for r in poly.interiors)
            if lines:
                ax.add_collection(LineCollection(lines, colors=color, linewidths=0.75, alpha=0.8))
        a,b,c,d = bounds
        ax.set_xlim((a-x0)*scale, (c-x0)*scale)
        ax.set_ylim((d-y0)*scale, (b-y0)*scale)  # image y increases downward
        ax.set_aspect("equal"); ax.set_title(subtitle, fontsize=11)
        ax.set_xlabel("H&E x (µm, relative to ROI)")
        ax.set_ylabel("H&E y (µm, relative to ROI)")
    # Outline-only overlay; no histology image is downloaded or implied.
    fig.suptitle(f"{sample}: CellViT–Xenium nucleus correspondence pilot", fontsize=13)
    frac = summary["cellvit_match_fraction_core_roi"]
    text = "Unavailable" if frac is None else f"{frac:.1%}"
    axs[0].legend(handles=[Line2D([0],[0], color=c, label=l) for c,l in
                            (("#176bbb","CellViT (H&E)"),("#df7c16","Xenium (aligned)"))],
                  loc="upper right", fontsize=8)
    axs[1].text(.02,.02,f"Core CellViT match fraction: {text}", transform=axs[1].transAxes,
                fontsize=8, bbox=dict(facecolor="white",alpha=.85,edgecolor="none"))
    fig.savefig(out/"registration_overlay.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def download(sample, kind, local_only=False):
    from huggingface_hub import hf_hub_download
    filename = (f"cellvit_seg/{sample}_cellvit_seg.parquet" if kind == "cellvit" else
                f"xenium_seg/{sample}_xenium_nucleus_seg.parquet")
    print(f"Resolving {filename} (uses Hugging Face cache if already downloaded)")
    return Path(hf_hub_download(REPO, filename, repo_type="dataset", local_files_only=local_only))


def self_test():
    """Offline known-answer check; synthetic squares, no Hugging Face access."""
    from shapely.geometry import box
    def make(points):
        arr = np.array([box(x-2,y-2,x+2,y+2) for x,y in points], dtype=object)
        return Nuclei(arr, np.array(points, dtype=float), list(map(str, range(len(points)))),
                      np.arange(len(points)), len(points), 0)
    a = make([(10,10),(20,20),(30,30)])
    b = make([(10,10),(21,20),(50,50)])
    ca, cb, pairs, _ = match_nuclei(a,b,(0,0,40,40),1.0,4.0,.3)
    assert [(i,j) for i,j,_,_ in pairs] == [(0,0),(1,1)], pairs
    assert ca.sum()==3 and cb.sum()==2
    assert math.isclose(pairs[0][2],1.0) and math.isclose(pairs[1][2],0.6)
    assert math.isclose(pairs[1][3],1.0)
    # A core nucleus must be able to match a partner just outside the ROI.
    a, b = make([(39,20)]), make([(40.5,20)])
    ca, cb, pairs, _ = match_nuclei(a,b,(0,0,40,40),1.0,4.0,.3)
    assert len(pairs)==1 and ca.sum()==1 and cb.sum()==0
    print("Synthetic matching tests passed (including edge padding).")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", default="NCBI783", help="HEST sample ID (default NCBI783)")
    parser.add_argument("--pixel-size", type=float, help="Override H&E micrometers per pixel; required for samples other than NCBI783/TENX199")
    parser.add_argument("--cellvit-file", type=Path, help="Use local CellViT GeoParquet instead of downloading")
    parser.add_argument("--xenium-file", type=Path, help="Use local H&E-aligned Xenium nucleus GeoParquet instead of downloading")
    parser.add_argument("--local-only", action="store_true", help="Use cached/local files only; no Hugging Face network requests")
    parser.add_argument("--roi-um", type=float, default=200.0, help="Square ROI side length in micrometers (default 200)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-distance-um", type=float, default=4.0)
    parser.add_argument("--min-iou", type=float, default=0.3)
    parser.add_argument("--output", type=Path, default=Path("registration_pilot_results"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    px = args.pixel_size if args.pixel_size is not None else PIXEL_SIZES.get(args.sample)
    if px is None or px <= 0:
        parser.error("Supply --pixel-size using pixel_size_um_estimated from HEST metadata for this sample.")
    if args.roi_um <= 0 or args.max_distance_um <= 0 or not 0 < args.min_iou <= 1:
        parser.error("ROI and distance must be positive, and IoU must be in (0,1].")
    cv_path = args.cellvit_file or download(args.sample, "cellvit", args.local_only)
    xe_path = args.xenium_file or download(args.sample, "xenium", args.local_only)
    cv, xe = load_nuclei(cv_path), load_nuclei(xe_path)
    # Reject obvious coordinate-frame mismatch; overlapping bounds do not prove alignment.
    if np.any(cv.xy.max(axis=0) < xe.xy.min(axis=0)) or np.any(xe.xy.max(axis=0) < cv.xy.min(axis=0)):
        raise ValueError("Centroid bounds do not overlap. Verify both files are in H&E pixel coordinates.")
    print(f"H&E scale: {px:.6f} µm/px; centroid threshold: {args.max_distance_um/px:.2f} px")
    roi, selection, n_tiles = select_roi(cv, px, args.roi_um, args.seed)
    print(f"ROI: {selection}; {roi}")
    ca, cb, pairs, n_candidates = match_nuclei(cv, xe, roi, px, args.max_distance_um, args.min_iou)
    out = args.output / args.sample
    out.mkdir(parents=True, exist_ok=True)
    data = summarize(cv, xe, roi, ca, cb, pairs, px, args.max_distance_um, args.min_iou,
                     args.sample, selection, n_tiles, n_candidates, args.seed, out)
    overlay(cv, xe, roi, px, args.seed, out, args.sample, data, args.max_distance_um)
    print(f"\nWrote summary.json, matches.csv, nucleus_status.csv, registration_overlay.png to {out.resolve()}")


if __name__ == "__main__":
    main()
