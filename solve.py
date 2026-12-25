from __future__ import annotations

import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from scipy.ndimage import gaussian_filter
from shapely.affinity import translate
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shp_transform
from skimage.registration import phase_cross_correlation

warnings.filterwarnings("ignore")


PAD_M = 60.0           
CONFIDENCE_THRESHOLD = 0.25  
MAX_SHIFT_M = 120.0     
AREA_RATIO_WARN = 0.4   
MIN_BOUNDARY_SIGNAL = 0.01    
GAUSSIAN_SIGMA = 1.5    





def _utm_epsg(lon: float) -> str:
    return f"EPSG:{32600 + int((lon + 180) // 6) + 1}"


def _to_crs(geom: BaseGeometry, src_epsg: str, dst_epsg: str) -> BaseGeometry:
    tf = Transformer.from_crs(src_epsg, dst_epsg, always_xy=True)
    return shp_transform(lambda xs, ys, z=None: tf.transform(xs, ys), geom)


def _geom_to_src_crs(src, geom_4326: BaseGeometry) -> BaseGeometry:
    tf = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
    return shp_transform(lambda xs, ys, z=None: tf.transform(xs, ys), geom_4326)



def _read_patch(src, geom_4326: BaseGeometry, pad_m: float, band: int = 1) -> tuple[np.ndarray, object]:
    """Read a single-band patch from an open rasterio dataset."""
    g = _geom_to_src_crs(src, geom_4326)
    minx, miny, maxx, maxy = g.bounds
    left = minx - pad_m
    bottom = miny - pad_m
    right = maxx + pad_m
    top = maxy + pad_m

    dl, db, dr, dt = src.bounds
    left   = max(left,   dl)
    bottom = max(bottom, db)
    right  = min(right,  dr)
    top    = min(top,    dt)

    if right <= left or top <= bottom:
        return None, None

    window = from_bounds(left, bottom, right, top, transform=src.transform)
    data = src.read(band, window=window).astype(np.float32)
    win_transform = src.window_transform(window)
    return data, win_transform


def _render_boundary_mask(geom_4326: BaseGeometry, src, win_transform, shape: tuple) -> np.ndarray:
    """Rasterise the plot boundary edges as a binary mask in the patch's pixel space."""
    geom_src = _geom_to_src_crs(src, geom_4326)

    from shapely.geometry import mapping, LineString, MultiLineString
    if geom_src.geom_type == "Polygon":
        lines = [geom_src.exterior] + list(geom_src.interiors)
    elif geom_src.geom_type == "MultiPolygon":
        lines = []
        for p in geom_src.geoms:
            lines.append(p.exterior)
            lines += list(p.interiors)
    else:
        lines = []

    if not lines:
        return np.zeros(shape, dtype=np.float32)

    shapes = [(mapping(ln), 1) for ln in lines]
    mask = rasterize(shapes, out_shape=shape, transform=win_transform, fill=0, dtype=np.uint8)
    return mask.astype(np.float32)



def _area_ratio(plot_row, geom_4326: BaseGeometry) -> float | None:
    recorded = None
    if "recorded_area_sqm" in plot_row.index:
        recorded = float(plot_row["recorded_area_sqm"])
    elif "holdings" in plot_row.index:
        try:
            holdings = plot_row["holdings"]
            if isinstance(holdings, list):
                recorded = sum(float(h.get("area_sqm", 0)) for h in holdings)
        except Exception:
            pass

    if recorded is None or recorded <= 0:
        return None

    utm = _utm_epsg(geom_4326.centroid.x)
    geom_utm = _to_crs(geom_4326, "EPSG:4326", utm)
    drawn = geom_utm.area
    return drawn / recorded


def correct_plot(
    plot_number: str,
    plot_row,
    geom_4326: BaseGeometry,
    img_src,
    bnd_src,
) -> dict:
    """Estimate and apply a per-plot shift. Returns a prediction dict."""

    result = {
        "plot_number": plot_number,
        "status": "flagged",
        "confidence": 0.0,
        "method_note": "",
        "geometry": geom_4326,
    }

    if bnd_src is None:
        result["method_note"] = "no boundaries.tif; flagged"
        return result

    bnd_patch, bnd_transform = _read_patch(bnd_src, geom_4326, PAD_M, band=1)
    if bnd_patch is None or bnd_patch.size == 0:
        result["method_note"] = "plot outside imagery extent; flagged"
        return result

    bmax = bnd_patch.max()
    if bmax < 1e-6:
        result["method_note"] = "boundaries patch empty (canopy/building?); flagged"
        return result
    bnd_patch = bnd_patch / bmax

    boundary_signal = float(bnd_patch.mean())

    # ── 2. Render the official boundary as a mask in the same pixel space ─────
    shape = bnd_patch.shape
    boundary_mask = _render_boundary_mask(geom_4326, bnd_src, bnd_transform, shape)
    boundary_mask = gaussian_filter(boundary_mask, sigma=GAUSSIAN_SIGMA)
    bnd_patch_smooth = gaussian_filter(bnd_patch, sigma=GAUSSIAN_SIGMA)

    if boundary_mask.max() < 1e-6:
        result["method_note"] = "boundary mask empty after rasterise; flagged"
        return result

    try:
        shift_px, error, phasediff = phase_cross_correlation(
            bnd_patch_smooth, boundary_mask, upsample_factor=10
        )
    except Exception as e:
        result["method_note"] = f"cross-correlation failed: {e}; flagged"
        return result

    row_shift, col_shift = shift_px

    pixel_size_x = abs(bnd_transform.a)    
    pixel_size_y = abs(bnd_transform.e)    

    dx_m = float(col_shift) * pixel_size_x   
    dy_m = -float(row_shift) * pixel_size_y  

    if bnd_src.crs.to_epsg() == 3857:
        ground_scale = float(np.cos(np.radians(geom_4326.centroid.y)))
        dx_m *= ground_scale
        dy_m *= ground_scale

    shift_magnitude = (dx_m**2 + dy_m**2) ** 0.5


    corr_quality = float(np.clip(1.0 - error, 0.0, 1.0))

    signal_score = float(np.clip(boundary_signal / 0.05, 0.0, 1.0))
    shift_score = float(np.clip(1.0 - shift_magnitude / MAX_SHIFT_M, 0.0, 1.0))
    area_ratio = _area_ratio(plot_row, geom_4326)
    if area_ratio is None:
        area_score = 0.7  
    else:
        deviation = abs(1.0 - area_ratio)
        area_score = float(np.clip(1.0 - deviation / AREA_RATIO_WARN, 0.0, 1.0))

    confidence = (
        0.45 * corr_quality +
        0.20 * signal_score +
        0.20 * shift_score  +
        0.15 * area_score
    )
    confidence = float(np.clip(confidence, 0.0, 1.0))

    area_text = "N/A" if area_ratio is None else f"{area_ratio:.2f}"
    note = (
        f"dx={dx_m:.1f}m dy={dy_m:.1f}m shift={shift_magnitude:.1f}m "
        f"corr={corr_quality:.2f} signal={boundary_signal:.3f} "
        f"area_ratio={area_text} conf={confidence:.2f}"
    )

    if shift_magnitude > MAX_SHIFT_M:
        result["method_note"] = f"shift too large ({shift_magnitude:.0f}m > {MAX_SHIFT_M}m); flagged. {note}"
        result["confidence"] = confidence
        return result

    if confidence < CONFIDENCE_THRESHOLD:
        result["method_note"] = f"low confidence; flagged. {note}"
        result["confidence"] = confidence
        return result

    utm = _utm_epsg(geom_4326.centroid.x)
    geom_utm = _to_crs(geom_4326, "EPSG:4326", utm)
    geom_shifted_utm = translate(geom_utm, dx_m, dy_m)
    geom_shifted_4326 = _to_crs(geom_shifted_utm, utm, "EPSG:4326")

    result["status"] = "corrected"
    result["confidence"] = confidence
    result["method_note"] = f"per-plot cross-correlation. {note}"
    result["geometry"] = geom_shifted_4326
    return result


def _compute_global_shift(village) -> tuple[float, float]:
    """Compute median shift in metres from example truths."""
    import statistics
    utm = _utm_epsg(village.example_truths.geometry.iloc[0].centroid.x)
    official_u = village.plots.to_crs(utm)
    truth_u = village.example_truths.to_crs(utm)
    dxs, dys = [], []
    for pn in village.example_truths.index:
        if pn in official_u.index:
            o = official_u.loc[pn, "geometry"].centroid
            t = truth_u.loc[pn, "geometry"].centroid
            dxs.append(t.x - o.x)
            dys.append(t.y - o.y)
    return statistics.median(dxs), statistics.median(dys)


def solve(village_dir: str | Path, per_plot: bool = False) -> gpd.GeoDataFrame:
    from bhume import load, write_predictions, score

    village = load(village_dir)
    print(f"Loaded {village.slug}: {len(village.plots)} plots")

    if village.example_truths is None:
        raise ValueError("No example_truths.geojson found — download it into the village folder")

    # Compute the global shift from example truths
    gdx, gdy = _compute_global_shift(village)
    print(f"Global shift: dx={gdx:.1f}m dy={gdy:.1f}m")

    bnd_src = rasterio.open(village.boundaries_path) if village.boundaries_path else None

    results = []
    total = len(village.plots)
    corrected = 0
    flagged = 0

    utm = _utm_epsg(village.plots.geometry.iloc[0].centroid.x)
    plots_utm = village.plots.to_crs(utm)

    for i, (pn, row) in enumerate(village.plots.iterrows()):
        if i % 200 == 0:
            print(f"  [{i}/{total}] corrected={corrected} flagged={flagged}", end="\r")

        geom = row["geometry"]
        geom_utm = plots_utm.loc[pn, "geometry"]

        # Area ratio check
        area_ratio = _area_ratio(row, geom)
        if area_ratio is not None:
            deviation = abs(1.0 - area_ratio)
        else:
            deviation = 0.0

        boundary_signal = 0.5  
        if bnd_src is not None:
            try:
                bnd_patch, _ = _read_patch(bnd_src, geom, PAD_M, band=1)
                if bnd_patch is not None and bnd_patch.max() > 1e-6:
                    boundary_signal = float((bnd_patch / bnd_patch.max()).mean())
            except Exception:
                pass


        area_score = float(np.clip(1.0 - deviation / AREA_RATIO_WARN, 0.0, 1.0)) ** 2
        signal_score = float(np.clip(boundary_signal / 0.08, 0.0, 1.0)) ** 1.5
        utm = _utm_epsg(geom.centroid.x)
        geom_utm = _to_crs(geom, "EPSG:4326", utm)
        plot_area = geom_utm.area
        size_score = float(np.clip(plot_area / 5000, 0.0, 1.0))
        confidence = 0.40 * area_score + 0.35 * signal_score + 0.25 * size_score
        if area_ratio is not None and deviation > AREA_RATIO_WARN:
            results.append({
                "plot_number": str(pn),
                "status": "flagged",
                "confidence": float(np.clip(confidence, 0.0, 1.0)),
                "method_note": f"area_ratio={area_ratio:.2f} deviates too much; geometry suspect",
                "geometry": geom,
            })
            flagged += 1
            continue
        if per_plot:
            matched = correct_plot(str(pn), row, geom, None, bnd_src)
            if matched["status"] == "corrected":
                results.append(matched)
                corrected += 1
                continue

        # default, and fallback when per-plot matching is not trusted
        geom_shifted_utm = translate(geom_utm, gdx, gdy)
        tf = Transformer.from_crs(utm, "EPSG:4326", always_xy=True)
        geom_shifted_4326 = shp_transform(lambda xs, ys, z=None: tf.transform(xs, ys), geom_shifted_utm)

        results.append({
            "plot_number": str(pn),
            "status": "corrected",
            "confidence": float(np.clip(confidence, 0.0, 1.0)),
            "method_note": f"global shift dx={gdx:.1f}m dy={gdy:.1f}m | area_ratio={f'{area_ratio:.2f}' if area_ratio else 'N/A'} signal={boundary_signal:.3f}",
            "geometry": geom_shifted_4326,
        })
        corrected += 1

    if bnd_src:
        bnd_src.close()

    print(f"\nDone: {corrected} corrected, {flagged} flagged out of {total} plots")

    preds = gpd.GeoDataFrame(results, crs="EPSG:4326")
    out_path = Path(village_dir) / "predictions.geojson"
    write_predictions(out_path, preds)
    print(f"Written → {out_path}")

    if village.example_truths is not None:
        print()
        print(score(preds, village))

    return preds


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--per-plot"]
    village_dir = args[0] if args else "data/34855_vadnerbhairav_chandavad_nashik"
    solve(village_dir, per_plot="--per-plot" in sys.argv)
