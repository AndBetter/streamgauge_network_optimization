import contextlib
import io
from pathlib import Path
import xarray as xr
import contextily as cx
import geopandas as gpd
from joblib import Parallel, delayed
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
if not hasattr(np, "in1d"):
  np.in1d = np.isin
import pandas as pd
from pykrige.uk import UniversalKriging
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin, xy
from rasterio.warp import reproject, transform, transform_bounds
from rasterio.windows import from_bounds
from scipy.optimize import curve_fit
from shapely.geometry import box
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut
from tqdm.auto import tqdm
import numpy as np


###################################
# 1. Bounding box & paths
###################################

target_crs = "EPSG:8857"  # Equal Earth (meters)
target_res = 1000.0       # in meters


# select usecase ( NRW, meuse, elbe, mosel, neckar)
usecase = "Neckar"


# bonding box of the aoi (min_lon, min_lat, max_lon, max_lat)
BOUNDING_BOXES = {
    "NRW": (5.86, 50.32, 9.47, 52.54),
    "Meuse": (3.85, 47.90, 6.50, 51.85),
    "Elbe": (8.65, 48.55, 16.95, 54.05),
    "Moselle": (5.40, 47.85, 7.65, 50.45),
    "Neckar": (8.0, 47.95, 10.35, 49.70),
}



path_stations_overview = Path(r"/home/bettand/Desktop/SCRATCH_bettand/streamflow_correlation/data/daily_precipitation_stations_info.txt")
rainfall_data_folder   = Path(r"/home/bettand/Desktop/SCRATCH_bettand/streamflow_correlation/data/ECA_blend_rr/")
dtm_path               = Path(r"/eos/jeodpp/data/base/Elevation/GLOBAL/GEDTM30/VER1-2/Data/GeoTIFF/gedtm_rf_m_30m_s_20060101_20151231_go_epsg.4326.3855_v1.2.tif")
results_path_folder    = Path(r"/home/bettand/Desktop/SCRATCH_bettand/streamflow_correlation/results/")

# Time window for kriging
start_date = "2010-01-01"
end_date   = "2020-12-31"

# GIF time window 
gif_start = "2010-06-01"
gif_end   = "2010-06-30"


#########################################################
## END INPUT
######################################################


# Unpack the coordinates for the selected usecase
lon_min, lat_min, lon_max, lat_max = BOUNDING_BOXES[usecase]



###################################
# 2. Read & filter station metadata
###################################
with open(path_stations_overview, "r", encoding="latin1") as f:
    header_row = next(i for i, line in enumerate(f) if line.strip().startswith("STAID"))

df = pd.read_csv(
    path_stations_overview,
    skiprows=header_row,
    skipinitialspace=True,
    na_values=[-9999, -999],
    encoding="latin1",
)

df.columns = df.columns.str.strip()
df["STANAME"] = df["STANAME"].str.strip()
df["CN"] = df["CN"].str.strip()


def dms_to_dd(dms_str):
    dms_str = str(dms_str).strip()
    sign = -1 if dms_str.startswith("-") else 1
    deg, mins, secs = map(float, dms_str.lstrip("+-").split(":"))
    return sign * (deg + mins / 60.0 + secs / 3600.0)


df["lat_dd"] = df["LAT"].apply(dms_to_dd)
df["lon_dd"] = df["LON"].apply(dms_to_dd)

df_sub = df[
    df["lon_dd"].between(lon_min, lon_max) & df["lat_dd"].between(lat_min, lat_max)
].copy()
print(f"Found {len(df_sub)} stations inside bounding box.")

###################################
# 3. Plot stations & elevation histogram
###################################
bbox_gdf = gpd.GeoDataFrame(
    geometry=[box(lon_min, lat_min, lon_max, lat_max)], crs="EPSG:4326"
).to_crs(epsg=3857)

fig, ax = plt.subplots(figsize=(10, 8))
bbox_gdf.boundary.plot(ax=ax, color="red", linestyle="--", linewidth=1.5, zorder=3)

if not df_sub.empty:
    gdf = gpd.GeoDataFrame(
        df_sub,
        geometry=gpd.points_from_xy(df_sub["lon_dd"], df_sub["lat_dd"]),
        crs="EPSG:4326",
    ).to_crs(epsg=3857)
    gdf.plot(
        ax=ax,
        column="HGHT",
        cmap="viridis",
        legend=True,
        legend_kwds={"label": "Elevation (m)", "shrink": 0.6},
        markersize=25,
        edgecolor="black",
        linewidth=0.4,
        zorder=4,
    )

minx, miny, maxx, maxy = bbox_gdf.total_bounds
ax.set_xlim(minx - (maxx - minx) * 0.1, maxx + (maxx - minx) * 0.1)
ax.set_ylim(miny - (maxy - miny) * 0.1, maxy + (maxy - miny) * 0.1)
cx.add_basemap(ax, source=cx.providers.Esri.WorldGrayCanvas)
ax.set_title(f"ECA&D Stations in BBox ({len(df_sub)} found)", fontsize=14)
ax.set_axis_off()
plt.tight_layout()
plt.show()

ax = df_sub["HGHT"].plot.hist(bins=15, color="steelblue", edgecolor="white", grid=True)
ax.set(title="Station Elevation", xlabel="Elevation (m)", ylabel="Count")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

###################################
# 4. Extract daily rainfall series
###################################
records = []
for staid in df_sub["STAID"]:
    file_path = rainfall_data_folder / f"RR_STAID{staid:06d}.txt"
    if not file_path.exists():
        continue

    with open(file_path, "r", encoding="latin1") as f:
        skip = next(i for i, line in enumerate(f) if line.strip().startswith("STAID"))

    df_st = pd.read_csv(
        file_path,
        skiprows=skip,
        skipinitialspace=True,
        na_values=[-9999],
        dtype={"DATE": str},
    )
    df_st = df_st[df_st["Q_RR"] == 0].copy()
    df_st["RR_mm"] = df_st["RR"] * 0.1
    records.append(df_st[["STAID", "DATE", "RR_mm"]])

df_rr = pd.concat(records, ignore_index=True)
df_rr["DATE"] = pd.to_datetime(df_rr["DATE"], format="%Y%m%d")
rr_matrix = df_rr.pivot(index="DATE", columns="STAID", values="RR_mm")

# Plot active stations over time
ax = rr_matrix.notna().sum(axis=1).plot(
    kind="area", color="steelblue", alpha=0.8, figsize=(10, 4), fontsize=12
)
ax.xaxis.set_major_locator(mdates.YearLocator(10))
ax.set_title("Active Stations Over Time", fontsize=15)
ax.set_xlabel("Date", fontsize=13)
ax.set_ylabel("Valid Stations", fontsize=13)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

rr_sub = rr_matrix.loc[start_date:end_date].copy()
print(f"Subset shape ({start_date} to {end_date}): {rr_sub.shape}")

###################################
# 5. Prepare 1 km target grid for kriging (cut-free rectangle in target_crs)
###################################
# 1. Project WGS84 bounding box to target_crs to define a clean metric rectangle
left, bottom, right, top = transform_bounds(
    "EPSG:4326", target_crs, lon_min, lat_min, lon_max, lat_max
)
dst_width = int(np.ceil((right - left) / target_res))
dst_height = int(np.ceil((top - bottom) / target_res))
dst_transform = from_origin(left, top, target_res, target_res)

# Exact pixel-snapped right and bottom edges in target_crs
right_snap = left + dst_width * target_res
bottom_snap = top - dst_height * target_res

# 2. Back-project the target_crs rectangle to WGS84 (+ 0.05 deg buffer)
# so the source DEM fully covers all 4 corners after reprojection
src_left, src_bottom, src_right, src_top = transform_bounds(
    target_crs, "EPSG:4326", left, bottom_snap, right_snap, top
)
pad_deg = 0.05

with rasterio.open(dtm_path) as src:
  window = from_bounds(
      src_left - pad_deg,
      src_bottom - pad_deg,
      src_right + pad_deg,
      src_top + pad_deg,
      transform=src.transform,
  )
  native_dem = src.read(1, window=window)
  native_transform = src.window_transform(window)
  dem_nodata = src.nodata

dem_subset = np.empty((dst_height, dst_width), dtype=np.float32)
reproject(
    source=native_dem,
    destination=dem_subset,
    src_transform=native_transform,
    src_crs="EPSG:4326",
    dst_transform=dst_transform,
    dst_crs=target_crs,
    resampling=Resampling.min,
    src_nodata=dem_nodata,
    dst_nodata=np.nan,
)

# 3. Build 2D pixel-center coordinate arrays in target_crs
rows, cols = np.indices(dem_subset.shape)
grid_x, grid_y = xy(dst_transform, rows, cols)
grid_x = np.asarray(grid_x).reshape(dem_subset.shape)
grid_y = np.asarray(grid_y).reshape(dem_subset.shape)
grid_coords = np.column_stack([grid_x.ravel(), grid_y.ravel()])

# 4. Project stations to target_crs and filter to the exact metric rectangle (+15 km edge buffer)
xs, ys = transform(
    "EPSG:4326", target_crs, df_sub["lon_dd"].tolist(), df_sub["lat_dd"].tolist()
)
df_sub["x_proj"] = xs
df_sub["y_proj"] = ys

edge_buf_m = 15_000.0
df_sub = df_sub[
    df_sub["x_proj"].between(left - edge_buf_m, right_snap + edge_buf_m)
    & df_sub["y_proj"].between(bottom_snap - edge_buf_m, top + edge_buf_m)
].copy()

# 5. Deduplicate near-colocated stations within 100 m to prevent singular kriging matrices
station_meta = (
    df_sub.assign(
        x_round=df_sub["x_proj"].round(-2),
        y_round=df_sub["y_proj"].round(-2),
    )
    .set_index("STAID")[["x_proj", "y_proj", "x_round", "y_round"]]
    .dropna()
    .drop_duplicates(subset=["x_round", "y_round"])
    .drop(columns=["x_round", "y_round"])
)

print(
    f"Target {target_res/1000:.1f} km grid shape: {dem_subset.shape},"
    f" Unique stations: {len(station_meta)}"
)
###################################
# 6. Fit Pooled Multi-Year Detrended Variogram (Universal Kriging)
###################################
common_ids = rr_sub.columns.intersection(station_meta.index)
rr_aligned = rr_sub[common_ids]

wet_days_mask = (rr_aligned.notna().sum(axis=1) >= 5) & (rr_aligned.max(axis=1) > 0)
rr_wet = rr_aligned.loc[wet_days_mask]

coords_all = station_meta.loc[common_ids, ["x_proj", "y_proj"]].to_numpy()

# Pairwise distances (km) between all stations
dist_matrix_km = (
    np.linalg.norm(coords_all[:, None, :] - coords_all[None, :, :], axis=-1) / 1000.0
)
triu_i, triu_j = np.triu_indices(len(common_ids), k=1)
pair_dists_km = dist_matrix_km[triu_i, triu_j]

# Remove daily linear planar drift (a + b*x + c*y) on log1p scale so residuals reach a sill
log_rain = np.log1p(rr_wet.to_numpy())
residuals = np.full_like(log_rain, np.nan)

for t in range(len(log_rain)):
    valid = ~np.isnan(log_rain[t])
    if valid.sum() >= 5:
        lr = LinearRegression().fit(coords_all[valid], log_rain[t, valid])
        residuals[t, valid] = log_rain[t, valid] - lr.predict(coords_all[valid])

# Pool squared differences across all wet days for every station pair
diff_sq = 0.5 * (residuals[:, triu_i] - residuals[:, triu_j]) ** 2
pair_counts = np.sum(~np.isnan(diff_sq), axis=0)

valid_pairs = pair_counts > 30
mean_semivar = np.full(diff_sq.shape[1], np.nan)
mean_semivar[valid_pairs] = np.nanmean(diff_sq[:, valid_pairs], axis=0)

# Dynamic lag binning across 80% of max station separation
max_active_dist_km = float(np.max(pair_dists_km[valid_pairs]))
plot_max_km = 0.80 * max_active_dist_km
bins = np.linspace(0, plot_max_km, 25)

bin_centers, binned_gamma = [], []
for b0, b1 in zip(bins[:-1], bins[1:]):
    in_bin = valid_pairs & (pair_dists_km >= b0) & (pair_dists_km < b1)
    if np.any(in_bin):
        bin_centers.append(
            np.average(pair_dists_km[in_bin], weights=pair_counts[in_bin])
        )
        binned_gamma.append(
            np.average(mean_semivar[in_bin], weights=pair_counts[in_bin])
        )

bin_centers = np.array(bin_centers)
binned_gamma = np.array(binned_gamma)


def exponential_model(h, sill, rng, nugget):
    return nugget + sill * (1.0 - np.exp(-3.0 * h / rng))


popt, _ = curve_fit(
    exponential_model,
    bin_centers,
    binned_gamma,
    p0=[np.ptp(binned_gamma), 0.5 * plot_max_km, np.min(binned_gamma)],
    bounds=(0, [np.inf, plot_max_km * 2.0, np.inf]),
)
sill_pool, range_km_pool, nugget_pool = popt

# PyKrige expects a 3-element list [sill, range_m, nugget]
pooled_vario_params = [
    float(sill_pool),
    float(range_km_pool * 1000.0),
    float(max(nugget_pool, 1e-4)),
]
print(f"Domain max span: {max_active_dist_km:.1f} km | Plotting lags up to {plot_max_km:.1f} km")
print(f"Pooled Detrended Variogram -> Effective Range: {range_km_pool:.1f} km, Sill: {sill_pool:.4f}, Nugget: {nugget_pool:.4f}")


# Plot Pooled Detrended Variogram
fig, ax = plt.subplots(figsize=(8, 5))
within_lag = valid_pairs & (pair_dists_km <= plot_max_km)
ax.scatter(
    pair_dists_km[within_lag],
    mean_semivar[within_lag],
    alpha=0.25,
    s=14,
    color="gray",
    label="Station Pairs (2010â2020)",
)
ax.scatter(
    bin_centers,
    binned_gamma,
    color="black",
    s=50,
    zorder=4,
    label="Binned Empirical Variogram",
)
h_plot = np.linspace(0, plot_max_km, 200)
ax.plot(
    h_plot,
    exponential_model(h_plot, *popt),
    color="darkorange",
    lw=2.5,
    label=(
        f"Pooled Exponential Fit (Range={range_km_pool:.1f} km, "
        f"Sill={sill_pool:.3f}, Nugget={nugget_pool:.3f})"
    ),
)
ax.set(
    title="Pooled Detrended Variogram for Universal Kriging (2010â2020)",
    xlabel="Lag Distance (km)",
    ylabel="Residual Semivariance [log1p(mm)]Â²",
    ylim=(0, np.nanpercentile(mean_semivar[within_lag], 98)),
    xlim=(0, plot_max_km)
    
)
ax.legend()
ax.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()

###################################
# 7. Run Daily Universal Kriging (Regional Linear Drift, Parallel)
###################################
valid_mask = ~np.isnan(dem_subset)
valid_flat = valid_mask.ravel()
grid_coords_valid = grid_coords[valid_flat]

rr_filtered = rr_aligned.to_numpy()
all_x = station_meta.loc[common_ids, ["x_proj", "y_proj"]].to_numpy()
grid_shape = dem_subset.shape


def krige_day(day_vals):
    obs_mask = ~np.isnan(day_vals)
    y_raw = day_vals[obs_mask]

    out_grid = np.full(grid_shape, np.nan, dtype=np.float32)

    if len(y_raw) < 5 or y_raw.max() == 0:
        out_grid[valid_mask] = 0.0
        return out_grid

    x_train = all_x[obs_mask]
    y_train = np.log1p(y_raw)

    try:
        uk = UniversalKriging(
            x_train[:, 0],
            x_train[:, 1],
            y_train,
            variogram_model="exponential",
            variogram_parameters=pooled_vario_params,
            drift_terms=["regional_linear"],
            verbose=False,
            enable_plotting=False,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            z_valid, _ = uk.execute(
                "points",
                grid_coords_valid[:, 0],
                grid_coords_valid[:, 1],
            )
    except np.linalg.LinAlgError:
        z_valid = np.full(len(grid_coords_valid), np.mean(y_train))

    out_grid[valid_mask] = np.clip(np.expm1(z_valid), 0, None)
    return out_grid


kriged_stack = Parallel(n_jobs=30, prefer="processes")(
    delayed(krige_day)(row)
    for row in tqdm(rr_filtered, total=len(rr_filtered), desc="Universal Kriging")
)
kriged_3d = np.stack(kriged_stack, axis=0)

###################################
# 8. Plot Mean Daily Precipitation (Contrast-Stretched)
###################################
mean_map = np.nanmean(kriged_3d, axis=0)


vmin, vmax = 0, np.nanpercentile(mean_map, 98)
#vmin, vmax = np.nanpercentile(mean_map, [2, 98])
#vmin, vmax = 0 , 20


active_in_period = (rr_aligned.notna().sum(axis=0) > 0).to_numpy()
active_x = all_x[active_in_period]
active_obs_means = rr_aligned.loc[:, active_in_period].mean(axis=0).to_numpy()

fig, ax = plt.subplots(figsize=(9, 6))
im = ax.pcolormesh(
    grid_x,
    grid_y,
    mean_map,
    shading="auto",
    cmap="YlGnBu",
    vmin=vmin,
    vmax=vmax,
)
ax.scatter(
    active_x[:, 0],
    active_x[:, 1],
    c=active_obs_means,
    cmap="YlGnBu",
    vmin=vmin,
    vmax=vmax,
    edgecolors="black",
    linewidth=0.5,
    s=22,
    zorder=4,
    label="Active Stations (2010â2020)",
)
fig.colorbar(im, ax=ax, extend="both", label="Mean Daily Precipitation (mm/day)")
ax.set(
    title=f"Universal Kriging Mean Rainfall ({start_date} to {end_date})",
    xlabel="Easting (m, Equal Earth)",
    ylabel="Northing (m, Equal Earth)",
)
ax.legend()
plt.tight_layout()
plt.show()

###################################
# 9. Universal Kriging Diagnostics (Sample Wet Day + LOOCV)
###################################
valid_counts = rr_aligned.notna().sum(axis=1)
wet_days = rr_aligned[valid_counts >= 5]
sample_date = wet_days.mean(axis=1).idxmax()
print(
    f"Diagnostic sample date: {sample_date.strftime('%Y-%m-%d')} "
    f"({valid_counts.loc[sample_date]} active stations)"
)

valid_series = rr_aligned.loc[sample_date].dropna()
meta_day = station_meta.loc[valid_series.index]
x_day = meta_day[["x_proj", "y_proj"]].to_numpy()
y_raw_day = valid_series.to_numpy()
y_log_day = np.log1p(y_raw_day)

uk_diag = UniversalKriging(
    x_day[:, 0],
    x_day[:, 1],
    y_log_day,
    variogram_model="exponential",
    variogram_parameters=pooled_vario_params,
    drift_terms=["regional_linear"],
    verbose=False,
    enable_plotting=False,
)

# Leave-One-Out Cross-Validation (LOOCV)
loo = LeaveOneOut()
y_loocv_mm = np.zeros_like(y_raw_day)

for train_idx, test_idx in loo.split(x_day):
    try:
        uk_cv = UniversalKriging(
            x_day[train_idx, 0],
            x_day[train_idx, 1],
            y_log_day[train_idx],
            variogram_model="exponential",
            variogram_parameters=pooled_vario_params,
            drift_terms=["regional_linear"],
            verbose=False,
            enable_plotting=False,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            pred_log, _ = uk_cv.execute(
                "points",
                x_day[test_idx, 0],
                x_day[test_idx, 1],
            )
    except np.linalg.LinAlgError:
        pred_log = np.array([np.mean(y_log_day[train_idx])])

    y_loocv_mm[test_idx] = np.clip(np.expm1(pred_log), 0, None)

rmse = np.sqrt(mean_squared_error(y_raw_day, y_loocv_mm))
bias = np.mean(y_loocv_mm - y_raw_day)
r2 = r2_score(y_raw_day, y_loocv_mm)

# Kriging Standard Deviation (sigma) on valid grid
sigma_grid = np.full(dem_subset.shape, np.nan, dtype=np.float32)
try:
    _, ss_valid = uk_diag.execute(
        "points",
        grid_coords_valid[:, 0],
        grid_coords_valid[:, 1],
    )
    sigma_grid[valid_mask] = np.sqrt(np.maximum(ss_valid, 0))
except np.linalg.LinAlgError:
    print("Warning: Kriging variance matrix singular on sample date.")

# 2x2 Diagnostic Figure
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# Panel 1: Station Rainfall Distribution on Sample Date
ax = axes[0, 0]
ax.hist(y_raw_day, bins=12, color="steelblue", edgecolor="white")
ax.axvline(
    np.mean(y_raw_day),
    color="crimson",
    lw=2,
    linestyle="--",
    label=f"Mean = {np.mean(y_raw_day):.1f} mm",
)
ax.set(
    title=f"1. Gauge Rainfall Distribution ({sample_date.strftime('%Y-%m-%d')})",
    xlabel="Observed Rainfall (mm)",
    ylabel="Station Count",
)
ax.legend()
ax.grid(True, linestyle="--", alpha=0.4)

# Panel 2: Pooled Detrended Variogram Model
ax = axes[0, 1]
ax.scatter(bin_centers, binned_gamma, c="black", label="Detrended Empirical Semivariance")
ax.plot(
    h_plot,
    exponential_model(h_plot, *popt),
    color="darkorange",
    lw=2,
    label="Exponential Fit",
)
ax.axhline(
    sill_pool + nugget_pool,
    color="gray",
    linestyle=":",
    label=f"Total Sill = {sill_pool + nugget_pool:.3f}",
)
ax.axvline(
    range_km_pool,
    color="teal",
    linestyle="--",
    label=f"Effective Range = {range_km_pool:.1f} km",
)
ax.set(
    title="2. Pooled Detrended Semivariogram",
    xlabel="Lag Distance (km)",
    ylabel="Residual Semivariance [log1p(mm)]Â²",
)
ax.legend()
ax.grid(True, linestyle="--", alpha=0.4)

# Panel 3: LOOCV Observed vs. Predicted
ax = axes[1, 0]
ax.scatter(y_raw_day, y_loocv_mm, c="seagreen", edgecolors="black", alpha=0.8)
max_val = max(y_raw_day.max(), y_loocv_mm.max()) * 1.05
ax.plot([0, max_val], [0, max_val], "k--", lw=1.2, label="1:1 Line")
ax.set(
    title=f"3. LOOCV Accuracy (RMSE={rmse:.2f} mm, Bias={bias:+.2f} mm, RÂ²={r2:.2f})",
    xlabel="Observed Rainfall (mm)",
    ylabel="LOOCV Predicted Rainfall (mm)",
)
ax.legend()
ax.grid(True, linestyle="--", alpha=0.4)

# Panel 4: Spatial Kriging Uncertainty
ax = axes[1, 1]
im = ax.pcolormesh(grid_x, grid_y, sigma_grid, shading="auto", cmap="magma_r", vmin=0, vmax=0.5)
ax.scatter(
    x_day[:, 0], x_day[:, 1], c="cyan", edgecolors="black", s=20, label="Active Stations"
)
fig.colorbar(im, ax=ax, label="Kriging Std Dev [log1p(mm)]")
ax.set(
    title="4. Spatial Interpolation Uncertainty (Ï)",
    xlabel="Easting (m)",
    ylabel="Northing (m)",
)
ax.legend(loc="lower right")

plt.tight_layout()
plt.show()

###################################
# 10. Save Animated GIF of Daily Kriged Rainfall
###################################
results_path_folder.mkdir(parents=True, exist_ok=True)
gif_path = results_path_folder / f"{usecase}_rainfall_{gif_start}_to_{gif_end}.gif"

date_mask = (rr_aligned.index >= gif_start) & (rr_aligned.index <= gif_end)
gif_dates = rr_aligned.index[date_mask]
gif_stack = kriged_3d[date_mask]
gif_obs = rr_aligned.loc[date_mask]

vmax = float(np.nanpercentile(gif_stack, 98))
vmax = max(vmax, 1.0)

fig, ax = plt.subplots(figsize=(9, 6))
im = ax.pcolormesh(
    grid_x,
    grid_y,
    gif_stack[0],
    shading="auto",
    cmap="YlGnBu",
    vmin=0,
    vmax=vmax,
)
cbar = fig.colorbar(im, ax=ax, extend="max", label="Daily Precipitation (mm/day)")

scat = ax.scatter(
    [], [], c="crimson", edgecolors="black", s=20, zorder=4, label="Active Stations"
)
ax.set(
    xlabel="Easting (m, Equal Earth)",
    ylabel="Northing (m, Equal Earth)",
)
title_obj = ax.set_title("")
ax.legend(loc="upper right")
plt.tight_layout()


def update(frame_idx):
    im.set_array(gif_stack[frame_idx].ravel())
    active_mask = gif_obs.iloc[frame_idx].notna().to_numpy()
    if np.any(active_mask):
        scat.set_offsets(all_x[active_mask])
    else:
        scat.set_offsets(np.empty((0, 2)))

    date_str = gif_dates[frame_idx].strftime("%Y-%m-%d")
    title_obj.set_text(f"Universal Kriging Daily Rainfall â {date_str}")
    return im, scat, title_obj


anim = FuncAnimation(
    fig,
    update,
    frames=len(gif_dates),
    interval=1000,
    blit=False,
)
anim.save(gif_path, writer=PillowWriter(fps=4))
plt.close(fig)
print(f"Saved animated GIF ({len(gif_dates)} frames) to: {gif_path.resolve()}")



###################################
# 11. Save Kriged Results to NetCDF
###################################
# Ensure output folder exists
results_path_folder.mkdir(parents=True, exist_ok=True)
nc_path = results_path_folder / f"{usecase}_kriged_rainfall.nc"

# Extract 1D coordinate vectors from the 2D target grid
x_1d = grid_x[0, :]
y_1d = grid_y[:, 0]

# Build xarray DataArray (.to_numpy() strips the 'DATE' index name)
da = xr.DataArray(
    data=kriged_3d.astype(np.float32),
    dims=["time", "y", "x"],
    coords={
        "time": rr_aligned.index.to_numpy(),
        "y": ("y", y_1d, {"standard_name": "projection_y_coordinate", "units": "m"}),
        "x": ("x", x_1d, {"standard_name": "projection_x_coordinate", "units": "m"}),
    },
    name="precipitation",
    attrs={
        "long_name": "Daily Universal Kriging Interpolated Precipitation",
        "units": "mm/day",
        "crs": target_crs,
        "variogram_model": "exponential",
        "variogram_sill": float(pooled_vario_params[0]),
        "variogram_range_m": float(pooled_vario_params[1]),
        "variogram_nugget": float(pooled_vario_params[2]),
    },
)

ds = da.to_dataset()
ds.attrs["title"] = f"Universal Kriging Daily Rainfall ({start_date} to {end_date})"
ds.attrs["source"] = "ECA&D daily station observations + GEDTM30 elevation mask"

encoding = {
    "precipitation": {
        "zlib": True,
        "complevel": 4,
        "dtype": "float32",
        "_FillValue": np.nan,
    }
}

ds.to_netcdf(nc_path, encoding=encoding)
print(f"Saved NetCDF file to: {nc_path.resolve()}")




###################################
# Save Resampled DTM as GeoTIFF
###################################


dtm_out_path = results_path_folder / f"{usecase}_dtm_resampled.tif"

with rasterio.open(
    dtm_out_path,
    "w",
    driver="GTiff",
    height= dst_height,
    width = dst_width,
    count=1,
    dtype="float32",
    crs=target_crs,
    transform=dst_transform,
    nodata=np.nan,
    compress="lzw",
) as dst:
    dst.write(dem_subset.astype(np.float32), 1)
    dst.set_band_description(1, "Elevation_m")

print(f"Saved resampled DTM GeoTIFF to: {dtm_out_path.resolve()}")






###################################
# 9. Universal Kriging Diagnostics (Top 10 Wet Days in Parallel + LOOCV)
###################################
import contextlib
import io
from joblib import Parallel, delayed
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut

# 1. Select the top 10 wettest days with at least 5 active stations
n_top_days = 10
valid_counts = rr_aligned.notna().sum(axis=1)
wet_days = rr_aligned[valid_counts >= 5]
top_dates = wet_days.mean(axis=1).nlargest(n_top_days).index

print(
    f"Running parallel UK + LOOCV diagnostics on top {len(top_dates)} wet days "
    f"({top_dates[0].strftime('%Y-%m-%d')} to {top_dates[-1].strftime('%Y-%m-%d')})..."
)


# 2. Worker function to process a single wet day
def run_uk_diagnostics_single_day(sample_date):
  valid_series = rr_aligned.loc[sample_date].dropna()
  meta_day = station_meta.loc[valid_series.index]
  x_day = meta_day[["x_proj", "y_proj"]].to_numpy()
  y_raw_day = valid_series.to_numpy()
  y_log_day = np.log1p(y_raw_day)

  # Full-station UK model for spatial uncertainty grid
  uk_diag = UniversalKriging(
      x_day[:, 0],
      x_day[:, 1],
      y_log_day,
      variogram_model="exponential",
      variogram_parameters=pooled_vario_params,
      drift_terms=["regional_linear"],
      verbose=False,
      enable_plotting=False,
  )

  # Leave-One-Out Cross-Validation (LOOCV)
  loo = LeaveOneOut()
  y_loocv_mm = np.zeros_like(y_raw_day)

  for train_idx, test_idx in loo.split(x_day):
    try:
      uk_cv = UniversalKriging(
          x_day[train_idx, 0],
          x_day[train_idx, 1],
          y_log_day[train_idx],
          variogram_model="exponential",
          variogram_parameters=pooled_vario_params,
          drift_terms=["regional_linear"],
          verbose=False,
          enable_plotting=False,
      )
      with contextlib.redirect_stdout(io.StringIO()):
        pred_log, _ = uk_cv.execute(
            "points",
            x_day[test_idx, 0],
            x_day[test_idx, 1],
        )
    except np.linalg.LinAlgError:
      pred_log = np.array([np.mean(y_log_day[train_idx])])

    y_loocv_mm[test_idx] = np.clip(np.expm1(pred_log), 0, None)

  # Spatial kriging standard deviation (sigma) on valid grid
  sigma_valid = np.full(grid_coords_valid.shape[0], np.nan, dtype=np.float32)
  try:
    with contextlib.redirect_stdout(io.StringIO()):
      _, ss_valid = uk_diag.execute(
          "points",
          grid_coords_valid[:, 0],
          grid_coords_valid[:, 1],
      )
    sigma_valid = np.sqrt(np.maximum(ss_valid, 0)).astype(np.float32)
  except np.linalg.LinAlgError:
    pass

  return {
      "date": sample_date,
      "x_day": x_day,
      "y_raw": y_raw_day,
      "y_loocv": y_loocv_mm,
      "sigma_valid": sigma_valid,
      "rmse": float(np.sqrt(mean_squared_error(y_raw_day, y_loocv_mm))),
      "bias": float(np.mean(y_loocv_mm - y_raw_day)),
      "r2": float(r2_score(y_raw_day, y_loocv_mm)),
  }


# 3. Execute all 10 days in parallel across CPU workers
diag_results = Parallel(n_jobs=min(len(top_dates), 10), prefer="processes")(
    delayed(run_uk_diagnostics_single_day)(dt) for dt in top_dates
)

# Print per-day summary table
for res in diag_results:
  print(
      f"  {res['date'].strftime('%Y-%m-%d')} | "
      f"Mean={np.mean(res['y_raw']):5.1f} mm | "
      f"RMSE={res['rmse']:5.2f} mm, Bias={res['bias']:+5.2f} mm, RÂ²={res['r2']:.2f}"
  )

# 4. Aggregate results across all 10 wet days
all_y_raw = np.concatenate([r["y_raw"] for r in diag_results])
all_y_loocv = np.concatenate([r["y_loocv"] for r in diag_results])
all_x_day = np.vstack([r["x_day"] for r in diag_results])

# Mean spatial kriging std dev across the 10 wet days
sigma_stack = np.stack([r["sigma_valid"] for r in diag_results], axis=0)
mean_sigma_valid = np.nanmean(sigma_stack, axis=0)
sigma_grid = np.full(dem_subset.shape, np.nan, dtype=np.float32)
sigma_grid[valid_mask] = mean_sigma_valid

# Overall pooled LOOCV metrics
rmse_all = float(np.sqrt(mean_squared_error(all_y_raw, all_y_loocv)))
bias_all = float(np.mean(all_y_loocv - all_y_raw))
r2_all = float(r2_score(all_y_raw, all_y_loocv))

# 5. 2x2 Diagnostic Figure (Pooled Across 10 Wet Days)
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# Panel 1: Station Rainfall Distribution across all 10 wet days
ax = axes[0, 0]
ax.hist(all_y_raw, bins=20, color="steelblue", edgecolor="white")
ax.axvline(
    np.mean(all_y_raw),
    color="crimson",
    lw=2,
    linestyle="--",
    label=f"Mean = {np.mean(all_y_raw):.1f} mm",
)
ax.set(
    title=f"1. Gauge Rainfall Distribution (Top {len(top_dates)} Wet Days)",
    xlabel="Observed Rainfall (mm)",
    ylabel="Station-Day Count",
)
ax.legend()
ax.grid(True, linestyle="--", alpha=0.4)

# Panel 2: Pooled Detrended Variogram Model
ax = axes[0, 1]
ax.scatter(bin_centers, binned_gamma, c="black", label="Detrended Empirical Semivariance")
ax.plot(
    h_plot,
    exponential_model(h_plot, *popt),
    color="darkorange",
    lw=2,
    label="Exponential Fit",
)
ax.axhline(
    sill_pool + nugget_pool,
    color="gray",
    linestyle=":",
    label=f"Total Sill = {sill_pool + nugget_pool:.3f}",
)
ax.axvline(
    range_km_pool,
    color="teal",
    linestyle="--",
    label=f"Effective Range = {range_km_pool:.1f} km",
)
ax.set(
    title="2. Pooled Detrended Semivariogram",
    xlabel="Lag Distance (km)",
    ylabel="Residual Semivariance [log1p(mm)]Â²",
)
ax.legend()
ax.grid(True, linestyle="--", alpha=0.4)

# Panel 3: LOOCV Observed vs. Predicted (All 10 Wet Days)
ax = axes[1, 0]
ax.scatter(
    all_y_raw,
    all_y_loocv,
    c="seagreen",
    edgecolors="black",
    linewidths=0.4,
    s=28,
    alpha=0.75,
)
max_val = max(all_y_raw.max(), all_y_loocv.max()) * 1.05
ax.plot([0, max_val], [0, max_val], "k--", lw=1.2, label="1:1 Line")
ax.set(
    title=(
        f"3. LOOCV Accuracy ({len(top_dates)} Days: "
        f"RMSE={rmse_all:.2f} mm, Bias={bias_all:+.2f} mm, RÂ²={r2_all:.2f})"
    ),
    xlabel="Observed Rainfall (mm)",
    ylabel="LOOCV Predicted Rainfall (mm)",
)
ax.legend()
ax.grid(True, linestyle="--", alpha=0.4)

# Panel 4: Mean Spatial Kriging Uncertainty Across the 10 Wet Days
ax = axes[1, 1]
im = ax.pcolormesh(
    grid_x, grid_y, sigma_grid, shading="auto", cmap="magma_r", vmin=0, vmax=0.5
)
unique_xy = np.unique(all_x_day, axis=0)
ax.scatter(
    unique_xy[:, 0],
    unique_xy[:, 1],
    c="cyan",
    edgecolors="black",
    s=20,
    label=f"Active Stations (n={len(unique_xy)})",
)
fig.colorbar(im, ax=ax, label="Mean Kriging Std Dev [log1p(mm)]")
ax.set(
    title=f"4. Mean Spatial Interpolation Uncertainty (Ï, {len(top_dates)} Days)",
    xlabel="Easting (m)",
    ylabel="Northing (m)",
)
ax.legend(loc="lower right")

plt.tight_layout()
plt.show()







