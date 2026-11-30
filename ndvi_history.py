"""
ndvi_history.py

Historic Landsat NDVI from Microsoft Planetary Computer, a per-pixel
prediction of the current month built from that history, and repair of
bad pixels in the current scene using the prediction.

Ported from NASA-hackathon-2026/ndvi_gif.py (which used Sentinel-2) to
Landsat Collection 2 Level-2, so the output matches what ndvi.py produces
and what the U-Net models were trained on:

  * same collection (landsat-c2-l2), same bounding-box math as ndvi.py
  * the output grid is built from the same rioxarray ``clip_box`` call
    ndvi.py uses, so shapes and pixel positions match exactly
  * NDVI is computed from the raw digital numbers, exactly like ndvi.py
    (no reflectance scale/offset), so the values match too
  * ``to_model_ndvi`` applies ndvi.py's final cleanup (NaN/inf -> 0,
    clip to [0, 1], float64), so the result can go straight into
    simModel and the U-Net

Main entry points
-----------------
get_landsat_ndvi_history(lat, lon, half_side_meters, months, max_cloud)
    -> NdviHistory (monthly composites + the most recent scene)
predict_ndvi(history.monthly, history.times, target_month)
    -> predicted NDVI for the target month, a spread estimate, and which
       method produced each pixel
repair_ndvi(current, predicted, spread, invalid_mask, replace_outliers)
    -> current scene with bad pixels replaced by the prediction
get_repaired_landsat_ndvi(lat, lon, half_side_meters, ...)
    -> all of the above in one call; result["ndvi"] is model-ready
history_gif(history)  -> GIF bytes of the monthly composites
create_gif(LON, LAT, BUFFER)  -> same signature as ndvi_gif.create_gif
"""

import datetime as dt
import os
import tempfile
import warnings
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import odc.geo.xr  # noqa: F401  (registers the .odc accessor used for the geobox)
import odc.stac
import pandas as pd
import planetary_computer
import pystac_client
import rioxarray
from matplotlib.animation import FuncAnimation, PillowWriter

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "landsat-c2-l2"
# Landsat 7 is excluded: its failed scan-line corrector leaves striped gaps
# that would show up as fake NDVI drops in the history.
PLATFORMS = ("landsat-8", "landsat-9")
RED_BAND = "red"
NIR_BAND = "nir08"
QA_BAND = "qa_pixel"

# Landsat Collection 2 QA_PIXEL bits that make a pixel unusable for NDVI.
# bit 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 cloud shadow, 5 snow
QA_BAD_BITS = (0, 1, 2, 3, 4, 5)
QA_BAD_MASK = sum(1 << b for b in QA_BAD_BITS)

# Method codes stored in the `method` map returned by predict_ndvi.
METHOD_NONE = 0
METHOD_SEASONAL = 1    # same month last year + recent year-over-year change
METHOD_TREND = 2       # linear trend over the last few months
METHOD_SEASONAL_ONLY = 3  # same month last year, no recent change available
METHOD_LAST = 4        # most recent valid month
METHOD_SPATIAL = 5     # no history for this pixel: median of the rest of the image
METHOD_NAMES = {
    METHOD_NONE: "none",
    METHOD_SEASONAL: "seasonal + recent change",
    METHOD_TREND: "recent trend",
    METHOD_SEASONAL_ONLY: "same month last year",
    METHOD_LAST: "last valid month",
    METHOD_SPATIAL: "image median",
}


# ---------------------------------------------------------------------------
# Shared helpers (match ndvi.py)
# ---------------------------------------------------------------------------
def bbox_from_center(lat, lon, half_side_meters):
    """Bounding box [min_lon, min_lat, max_lon, max_lat], same math as ndvi.py."""
    lat_buffer = half_side_meters / 111000.0
    lon_buffer = half_side_meters / (111000.0 * np.cos(np.radians(lat)))
    return [lon - lon_buffer, lat - lat_buffer, lon + lon_buffer, lat + lat_buffer]


def ndvi_from_dn(red, nir):
    """
    NDVI from raw Landsat digital numbers, the same formula ndvi.py uses.
    Returns float64 with NaN where the ratio is undefined.
    """
    red = np.asarray(red, dtype=np.float64)
    nir = np.asarray(nir, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir - red) / (nir + red)
    ndvi[~np.isfinite(ndvi)] = np.nan
    return ndvi


def qa_bad(qa):
    """True where the QA_PIXEL value marks fill, cloud, cirrus, shadow or snow."""
    return (np.asarray(qa).astype(np.uint32) & QA_BAD_MASK) != 0


def to_model_ndvi(ndvi):
    """
    Final cleanup from ndvi.get_landsat_ndvi_matrix: NaN/inf -> 0, clip to
    [0, 1], float64. Use this on anything that goes into simModel or the U-Net.
    """
    out = np.nan_to_num(np.asarray(ndvi, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(out, 0.0, 1.0)


def _nanmedian(a, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def _month_start(d, months_back=0):
    p = pd.Period(d, freq="M") - months_back
    return p.start_time.date()


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------
@dataclass
class NdviHistory:
    """
    monthly      : (T, H, W) float64 monthly median NDVI, NaN where no clear pixel.
                   Includes the current (possibly partial) month.
    times        : (T,) datetime64 month starts
    current      : (H, W) float64 NDVI of the most recent scene, NaN where invalid
    current_invalid : (H, W) bool, QA-flagged or no-data pixels in `current`
    current_date : datetime64 of the most recent scene
    current_ids  : STAC item ids that make up the most recent scene
    scene_count  : number of STAC items used
    extent       : [xmin, xmax, ymin, ymax] in the scene CRS (for imshow)
    crs          : CRS string of the grid
    """

    monthly: np.ndarray
    times: np.ndarray
    current: np.ndarray
    current_invalid: np.ndarray
    current_date: np.datetime64
    current_ids: list = field(default_factory=list)
    scene_count: int = 0
    extent: list = field(default_factory=list)
    crs: str = ""

    @property
    def target_month(self):
        """Month of the most recent scene, as a pandas Period."""
        return pd.Period(pd.Timestamp(self.current_date), freq="M")


def _search_items(bbox, start, end, max_cloud):
    catalog = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    search = catalog.search(
        collections=[COLLECTION],
        bbox=bbox,
        datetime=f"{start.isoformat()}/{end.isoformat()}",
        query={
            "eo:cloud_cover": {"lt": max_cloud},
            "platform": {"in": list(PLATFORMS)},
        },
    )
    return list(search.items())


def _reference_geobox(item, bbox):
    """
    The exact grid ndvi.py would produce for this item: open the red band
    and clip it to the bbox with the same rioxarray call, then take its geobox.
    """
    with rioxarray.open_rasterio(item.assets[RED_BAND].href) as src:
        ref = src.rio.clip_box(
            minx=bbox[0], miny=bbox[1], maxx=bbox[2], maxy=bbox[3], crs="EPSG:4326"
        ).squeeze()
        return ref.odc.geobox


def get_landsat_ndvi_history(lat, lon, half_side_meters=500, months=24, max_cloud=40.0):
    """
    Monthly Landsat 8/9 NDVI for the square around (lat, lon).

    inputs
    lat, lon          - center point (same as ndvi.py)
    half_side_meters  - distance from the center to the edge (same as ndvi.py)
    months            - how many whole months before the current one to fetch.
                        24 or more lets predict_ndvi use last year's same month.
    max_cloud         - scene-level cloud cover limit in percent. Clouds are also
                        masked per pixel with QA_PIXEL, so this can be looser
                        than ndvi.py's 10%.

    returns
    NdviHistory (see class docstring)
    """
    bbox = bbox_from_center(lat, lon, half_side_meters)
    if bbox[0] < -180 or bbox[2] > 180 or bbox[1] < -80 or bbox[3] > 84:
        raise ValueError(
            "Choose an area between 80°S and 84°N that does not cross the date line."
        )

    end = dt.date.today()
    start = _month_start(end, months_back=months)

    print(f"searching landsat {start} to {end}")
    items = _search_items(bbox, start, end, max_cloud)
    if not items:
        raise ValueError(
            "No matching Landsat images found. Try a higher cloud limit or more months."
        )
    items = sorted(items, key=lambda it: it.properties["datetime"])
    latest = items[-1]
    print(f"{len(items)} scenes, most recent {latest.id} ({latest.properties['datetime']})")

    geobox = _reference_geobox(latest, bbox)

    print("loading red, nir and qa bands")
    ds = odc.stac.load(
        items,
        bands=[RED_BAND, NIR_BAND, QA_BAND],
        geobox=geobox,
        groupby="solar_day",
        resampling="nearest",
    )

    red = ds[RED_BAND].values
    nir = ds[NIR_BAND].values
    qa = ds[QA_BAND].values
    invalid = qa_bad(qa) | (red == 0) | (nir == 0)

    ndvi = ndvi_from_dn(red, nir)
    ndvi[invalid] = np.nan

    ndvi_da = ds[RED_BAND].copy(data=ndvi)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        monthly = ndvi_da.resample(time="MS").median(skipna=True)

    # Most recent solar day = the "current" scene. Keep it unmasked-by-QA in
    # value but report the QA mask separately so repair_ndvi can use it.
    current_raw = ndvi_from_dn(red[-1], nir[-1])
    current_invalid = invalid[-1] | ~np.isfinite(current_raw)
    current = current_raw.copy()
    current[current_invalid] = np.nan

    current_date = ds.time.values[-1]
    current_day = pd.Timestamp(current_date).date()
    current_ids = [
        it.id for it in items
        if pd.Timestamp(it.properties["datetime"]).date() == current_day
    ] or [latest.id]

    x = ds.x.values
    y = ds.y.values
    extent = [float(x.min()), float(x.max()), float(y.min()), float(y.max())]

    print(f"history complete. grid {current.shape}, {monthly.sizes['time']} months")
    return NdviHistory(
        monthly=monthly.values.astype(np.float64),
        times=monthly.time.values,
        current=current,
        current_invalid=current_invalid,
        current_date=current_date,
        current_ids=current_ids,
        scene_count=len(items),
        extent=extent,
        crs=str(geobox.crs),
    )


# ---------------------------------------------------------------------------
# Prediction of the current month
# ---------------------------------------------------------------------------
def predict_ndvi(monthly, times, target_month, recent_months=3, max_slope=0.1):
    """
    Predict NDVI for `target_month` from the months before it, pixel by pixel.

    Methods, in order of preference (first one that has data wins):
      1. seasonal: same month last year + median year-over-year change of
         the last `recent_months` months. Captures crop calendars.
      2. trend: least-squares line through the last `recent_months + 1`
         months, extrapolated one month, slope capped at `max_slope`/month.
      3. same month last year with no adjustment.
      4. most recent valid month.
      5. median of the predicted image (pixel has no history at all).

    inputs
    monthly       - (T, H, W) monthly NDVI with NaN for missing
    times         - (T,) month-start datetimes matching `monthly`
    target_month  - anything pandas.Period accepts (e.g. "2026-11" or a Period)

    returns
    predicted : (H, W) float64 NDVI, clipped to [-1, 1]
    spread    : (H, W) float64 typical month-to-month change (robust std),
                used by repair_ndvi to flag outliers
    method    : (H, W) int8 code per pixel, see METHOD_NAMES
    """
    monthly = np.asarray(monthly, dtype=np.float64)
    if monthly.ndim != 3:
        raise ValueError(f"monthly must be (T, H, W), got {monthly.shape}")
    periods = pd.DatetimeIndex(times).to_period("M")
    target = pd.Period(target_month, freq="M")

    keep = np.asarray(periods < target)
    if not keep.any():
        raise ValueError(f"No history before {target} to predict from.")
    hist = monthly[keep]
    hist_periods = periods[keep]
    index = {p: i for i, p in enumerate(hist_periods)}
    _, H, W = hist.shape
    empty = np.full((H, W), np.nan)

    def frame(p):
        i = index.get(p)
        return hist[i] if i is not None else empty

    predicted = np.full((H, W), np.nan)
    method = np.zeros((H, W), dtype=np.int8)

    def fill(values, code):
        m = np.isnan(predicted) & np.isfinite(values)
        predicted[m] = values[m]
        method[m] = code

    # 1. seasonal + recent year-over-year change
    last_year = frame(target - 12)
    yoy = np.stack(
        [frame(target - k) - frame(target - k - 12) for k in range(1, recent_months + 1)]
    )
    recent_change = _nanmedian(yoy, axis=0)
    fill(last_year + recent_change, METHOD_SEASONAL)

    # 2. damped linear trend over the last few months
    xs = np.arange(-(recent_months + 1), 0, dtype=np.float64)  # e.g. -4..-1
    ys = np.stack([frame(target + int(x)) for x in xs])
    valid = np.isfinite(ys)
    n = valid.sum(axis=0)
    xb = np.where(valid, xs[:, None, None], 0.0)
    yb = np.where(valid, ys, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_x = xb.sum(axis=0) / n
        mean_y = yb.sum(axis=0) / n
        dx = np.where(valid, xs[:, None, None] - mean_x, 0.0)
        dy = np.where(valid, ys - mean_y, 0.0)
        slope = (dx * dy).sum(axis=0) / (dx * dx).sum(axis=0)
    slope = np.clip(np.nan_to_num(slope, nan=0.0), -max_slope, max_slope)
    trend = mean_y + slope * (0.0 - mean_x)
    trend[n < 2] = np.nan
    fill(trend, METHOD_TREND)

    # 3. same month last year
    fill(last_year, METHOD_SEASONAL_ONLY)

    # 4. most recent valid month
    for i in range(hist.shape[0] - 1, -1, -1):
        fill(hist[i], METHOD_LAST)
        if not np.isnan(predicted).any():
            break

    # 5. pixels with no history at all
    if np.isnan(predicted).any():
        med = _nanmedian(predicted)
        fill(np.full((H, W), 0.0 if np.isnan(med) else med), METHOD_SPATIAL)

    predicted = np.clip(predicted, -1.0, 1.0)

    # typical month-to-month change per pixel (robust std via MAD)
    if hist.shape[0] >= 2:
        diffs = np.diff(hist, axis=0)
        center = _nanmedian(diffs, axis=0)
        spread = 1.4826 * _nanmedian(np.abs(diffs - center), axis=0)
    else:
        spread = empty.copy()
    global_spread = _nanmedian(spread)
    if np.isnan(global_spread):
        global_spread = 0.05
    spread = np.where(np.isfinite(spread), spread, global_spread)
    spread = np.maximum(spread, 0.02)

    return predicted, spread, method


def repair_ndvi(
    current,
    predicted,
    spread=None,
    invalid_mask=None,
    replace_outliers=False,
    z=3.0,
    min_abs=0.2,
):
    """
    Replace bad pixels in `current` with `predicted`.

    Bad pixels are
      * invalid: NaN/inf in `current`, or True in `invalid_mask` (QA flags)
      * outliers: valid, but |current - predicted| > max(z * spread, min_abs).
        Only replaced when replace_outliers=True. Off by default because a
        real change (harvest, flooding, disease) also looks like an outlier.

    inputs
    current, predicted - (H, W) NDVI arrays on the same grid
    spread             - (H, W) from predict_ndvi; needed for outliers
    invalid_mask       - (H, W) bool, e.g. NdviHistory.current_invalid

    returns dict
    ndvi      - repaired NDVI (raw range, NaN-free where a prediction exists)
    invalid   - bool mask of invalid pixels
    outliers  - bool mask of outlier pixels (flagged even if not replaced)
    replaced  - bool mask of pixels actually replaced
    """
    current = np.asarray(current, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if current.shape != predicted.shape:
        raise ValueError(
            f"current {current.shape} and predicted {predicted.shape} must match"
        )

    invalid = ~np.isfinite(current)
    if invalid_mask is not None:
        invalid |= np.asarray(invalid_mask, dtype=bool)

    if spread is None:
        outliers = np.zeros_like(invalid)
    else:
        limit = np.maximum(z * np.asarray(spread, dtype=np.float64), min_abs)
        with np.errstate(invalid="ignore"):
            outliers = ~invalid & (np.abs(current - predicted) > limit)

    replaced = invalid | (outliers if replace_outliers else False)
    repaired = np.where(replaced, predicted, current)
    return {"ndvi": repaired, "invalid": invalid, "outliers": outliers, "replaced": replaced}


def get_repaired_landsat_ndvi(
    lat,
    lon,
    half_side_meters=500,
    months=24,
    max_cloud=40.0,
    replace_outliers=False,
    z=3.0,
    min_abs=0.2,
):
    """
    One call: fetch history, predict the current scene's month, repair the
    current scene.

    returns dict with
    ndvi       - model-ready NDVI (same conventions as get_landsat_ndvi_matrix)
    history    - NdviHistory
    current    - raw current scene NDVI (NaN where invalid)
    predicted, spread, method - from predict_ndvi
    invalid, outliers, replaced - masks from repair_ndvi
    """
    history = get_landsat_ndvi_history(lat, lon, half_side_meters, months, max_cloud)
    predicted, spread, method = predict_ndvi(
        history.monthly, history.times, history.target_month
    )
    fixed = repair_ndvi(
        history.current,
        predicted,
        spread,
        invalid_mask=history.current_invalid,
        replace_outliers=replace_outliers,
        z=z,
        min_abs=min_abs,
    )
    return {
        "ndvi": to_model_ndvi(fixed["ndvi"]),
        "history": history,
        "current": history.current,
        "predicted": predicted,
        "spread": spread,
        "method": method,
        "invalid": fixed["invalid"],
        "outliers": fixed["outliers"],
        "replaced": fixed["replaced"],
    }


# ---------------------------------------------------------------------------
# GIF (same look as ndvi_gif.py)
# ---------------------------------------------------------------------------
def _interpolate_months(monthly):
    """Linear fill of missing months per pixel, for display only."""
    out = np.array(monthly, dtype=np.float64, copy=True)
    T = out.shape[0]
    if T < 2:
        return out
    t = np.arange(T)
    flat = out.reshape(T, -1)
    for j in range(flat.shape[1]):
        col = flat[:, j]
        ok = np.isfinite(col)
        if ok.sum() >= 2 and not ok.all():
            first, last = t[ok][0], t[ok][-1]
            inside = (~ok) & (t > first) & (t < last)
            col[inside] = np.interp(t[inside], t[ok], col[ok])
    return out


def history_gif(history, fps=1, vmin=-0.2, vmax=0.8):
    """
    Animated GIF of the monthly composites (one frame per month), styled like
    ndvi_gif.py. Gaps between months are interpolated for display; pixels
    with no data stay grey.

    inputs
    history - NdviHistory, or a (monthly, times) tuple

    returns GIF bytes
    """
    if isinstance(history, NdviHistory):
        monthly, times, extent = history.monthly, history.times, history.extent or None
    else:
        monthly, times = history
        extent = None
    frames = _interpolate_months(monthly)
    if not np.isfinite(frames).any():
        raise ValueError("No valid NDVI pixels were found in the selected area.")

    cmap = plt.get_cmap("YlGn").copy()
    cmap.set_bad(color="#d3d3d3")

    fig = plt.figure(figsize=(6, 6), dpi=120, facecolor="white")
    ax = fig.add_axes([0.025, 0.085, 0.75, 0.75])
    legend_ax = fig.add_axes([0.81, 0.26, 0.028, 0.40])
    ax.set_axis_off()
    im = ax.imshow(
        np.ma.masked_invalid(frames[0]),
        cmap=cmap, vmin=vmin, vmax=vmax,
        extent=extent, origin="upper", interpolation="nearest",
    )
    legend = fig.colorbar(im, cax=legend_ax, label="NDVI")
    legend.ax.tick_params(labelsize=9)

    def update(i):
        im.set_data(np.ma.masked_invalid(frames[i]))
        ax.set_title(f"NDVI  |  {np.datetime_as_string(np.datetime64(times[i]), unit='M')}")
        return (im,)

    ani = FuncAnimation(fig, update, frames=len(times), blit=False)

    fd, tmp_path = tempfile.mkstemp(suffix=".gif")
    os.close(fd)  # Windows: must close before ani.save reopens it
    try:
        ani.save(tmp_path, writer=PillowWriter(fps=fps))
        with open(tmp_path, "rb") as f:
            gif_bytes = f.read()
    finally:
        os.unlink(tmp_path)
        plt.close(fig)
    return gif_bytes


def create_gif(LON, LAT, BUFFER):
    """
    Drop-in replacement for ndvi_gif.create_gif (lon first, buffer in km),
    now using Landsat. Returns (gif_bytes, scene_count) like the original.
    """
    history = get_landsat_ndvi_history(
        LAT, LON, half_side_meters=BUFFER * 1000.0, months=12, max_cloud=20.0
    )
    return history_gif(history), history.scene_count
