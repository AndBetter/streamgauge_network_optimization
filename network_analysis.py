import geopandas as gpd
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import numpy as np
if not hasattr(np, "in1d"):
  np.in1d = np.isin
from tqdm.auto import tqdm
from pysheds.grid import Grid
import numpy as np
from scipy.spatial.distance import cdist
from rasterio.features import shapes
from shapely.geometry import shape
from pathlib import Path
from rasterio.warp import  transform
import rasterio
from rasterio.transform import  xy
import xarray as xr

# select usecase ( NRW, meuse, elbe, mosel, neckar)
usecase = "Neckar"


# select catchment outlet in WGS84 
lon_outlet, lat_outlet = 8.71, 49.41


dtm_path               = Path(r"/eos/jeodpp/data/base/Elevation/GLOBAL/GEDTM30/VER1-2/Data/GeoTIFF/gedtm_rf_m_30m_s_20060101_20151231_go_epsg.4326.3855_v1.2.tif")
results_path_folder    = Path(r"/home/bettand/Desktop/SCRATCH_bettand/streamflow_correlation/results/{usecase}")

path_stations_overview = Path(r"/home/bettand/Desktop/SCRATCH_bettand/streamflow_correlation/data/daily_precipitation_stations_info.txt")

#kriged rainfall
daily_rainfall_field_path = results_path_folder/'kriged_rainfall.nc'

#emo1 rainfall
daily_rainfall_field_path = Path(rf'/home/bettand/Desktop/SCRATCH_bettand/streamflow_correlation/data/EMO1_rainfall/aligned/EMO-1arcmin-pr_2020_2024_aligned.nc')






###################################
#%% Extract Drainage Network & Target Catchment with pysheds
###################################

dtm_out_path = results_path_folder / f"{usecase}_dtm_resampled.tif"


with rasterio.open(dtm_out_path) as src:
    target_crs = src.crs
    trans = src.transform
    target_res = src.res[0]
    dem_subset = src.read(1)
    rows, cols = np.indices(dem_subset.shape)
    grid_x, grid_y = xy(trans, rows, cols)
    grid_x = np.asarray(grid_x).reshape(dem_subset.shape)
    grid_y = np.asarray(grid_y).reshape(dem_subset.shape)
    grid_coords = np.column_stack([grid_x.ravel(), grid_y.ravel()])



# 1. Initialize grid and read the 1 km Equal Earth DTM
grid = Grid.from_raster(str(dtm_out_path))
dem  = grid.read_raster(str(dtm_out_path))


# 2. Hydrological conditioning (fill pits, depressions, and flat areas)
pit_filled_dem = grid.fill_pits(dem)
flooded_dem = grid.fill_depressions(pit_filled_dem)
inflated_dem = grid.resolve_flats(flooded_dem)

# 3. Compute D8 flow direction and flow accumulation
# Standard D8 directional mapping: (N, NE, E, SE, S, SW, W, NW)
dirmap = (64, 128, 1, 2, 4, 8, 16, 32)
fdir = grid.flowdir(inflated_dem, dirmap=dirmap)
acc = grid.accumulation(fdir, dirmap=dirmap)

# 4. Extract river network vectors (cells draining >= threshold upstream cells)
stream_threshold_skm = 50
stream_threshold = round(stream_threshold_skm * 1000**2 / target_res**2)
branches = grid.extract_river_network(fdir, acc > stream_threshold, dirmap=dirmap)

streams_gdf = gpd.GeoDataFrame.from_features(branches["features"], crs=target_crs)
print(
    f"Extracted {len(streams_gdf)} river segments (threshold >="
    f" {stream_threshold_skm} kmÂ²)."
)

# 5. Delineate Catchment Upstream of Given WGS84 Outlet Coordinates
# Uses lon_outlet, lat_outlet defined in Section 1 (e.g., 8.71, 49.41 for Neckar)
xs_pt, ys_pt = transform("EPSG:4326", target_crs, [lon_outlet], [lat_outlet])
pt_x, pt_y = xs_pt[0], ys_pt[0]

fdir_arr = np.asarray(fdir)
acc_arr = np.asarray(acc, dtype=np.float32)
domain_river_mask = acc_arr > stream_threshold

# Snap WGS84 point to the nearest river pixel in grid coordinates
all_r_rows, all_r_cols = np.where(domain_river_mask)
all_r_xs = grid_x[all_r_rows, all_r_cols]
all_r_ys = grid_y[all_r_rows, all_r_cols]

nearest_idx = int(np.argmin((all_r_xs - pt_x) ** 2 + (all_r_ys - pt_y) ** 2))
outlet_row = int(all_r_rows[nearest_idx])
outlet_col = int(all_r_cols[nearest_idx])
x_snap = float(all_r_xs[nearest_idx])
y_snap = float(all_r_ys[nearest_idx])

snap_dist_km = np.hypot(x_snap - pt_x, y_snap - pt_y) / 1000.0
catchment_area_km2 = (
    float(acc_arr[outlet_row, outlet_col]) * (target_res**2) / (1000.0**2)
)

print(
    f"Input outlet (WGS84):      {lon_outlet:.4f}Â°E, {lat_outlet:.4f}Â°N ->"
    f" ({pt_x:.1f} m, {pt_y:.1f} m)"
)
print(
    f"Snapped river outlet:      ({x_snap:.1f} m, {y_snap:.1f} m)"
    f" [row={outlet_row}, col={outlet_col}, snap dist={snap_dist_km:.2f} km]"
)
print(f"Upstream catchment area:   {catchment_area_km2:,.1f} kmÂ²")

# Delineate boolean upstream catchment mask
catchment_mask = np.asarray(
    grid.catchment(
        x=x_snap,
        y=y_snap,
        fdir=fdir,
        dirmap=dirmap,
        xytype="coordinate",
    ),
    dtype=bool,
)

# Restrict binary river network mask to pixels inside the extracted catchment
river_mask = domain_river_mask & catchment_mask

# Convert catchment_mask to polygon & clip streams for plotting
catchment_polys = [
    shape(geom)
    for geom, val in shapes(
        catchment_mask.astype(np.uint8), transform=trans
    )
    if val == 1
]
catchment_gdf = gpd.GeoDataFrame(geometry=catchment_polys, crs=target_crs)
catchment_streams = gpd.clip(streams_gdf, catchment_gdf)

# 6. Plot DTM, Domain Streams, Extracted Catchment & Snapped Outlet
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(dem, extent=grid.extent, cmap="terrain", alpha=0.80)

streams_gdf.plot(ax=ax, color="steelblue", linewidth=0.6, alpha=0.35)
catchment_gdf.plot(
    ax=ax,
    facecolor="dodgerblue",
    edgecolor="crimson",
    alpha=0.25,
    linewidth=2.0,
    zorder=3,
)
catchment_gdf.boundary.plot(
    ax=ax,
    color="crimson",
    linewidth=2.0,
    zorder=4,
    label=f"Catchment Boundary ({catchment_area_km2:,.0f} kmÂ²)",
)
if not catchment_streams.empty:
  catchment_streams.plot(
      ax=ax,
      color="navy",
      linewidth=1.4,
      zorder=5,
      label=f"Catchment Streams (â¥ {stream_threshold_skm} kmÂ²)",
  )

ax.scatter(
    pt_x,
    pt_y,
    c="gold",
    edgecolor="black",
    marker="^",
    s=70,
    zorder=6,
    label="Input WGS84 Point",
)
ax.scatter(
    x_snap,
    y_snap,
    c="crimson",
    edgecolor="black",
    marker="o",
    s=95,
    zorder=7,
    label="Snapped Outlet",
)

fig.colorbar(im, ax=ax, shrink=0.7, label="Elevation (m)")
ax.set(
    title=f"Extracted Upstream Catchment ({catchment_area_km2:,.0f} kmÂ²)",
    xlabel=f"Easting (m, {target_crs})",
    ylabel=f"Northing (m, {target_crs})",
)
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()

###################################
# 1. Precompute Downstream Pointer & Upstream Cell Count
###################################
d8_offsets = {
    64: (-1, 0),
    128: (-1, 1),
    1: (0, 1),
    2: (1, 1),
    4: (1, 0),
    8: (1, -1),
    16: (0, -1),
    32: (-1, -1),
}

nrows, ncols = fdir_arr.shape
n_cells = nrows * ncols

to_idx = np.full(n_cells, -1, dtype=np.int32)
rows, cols = np.indices((nrows, ncols))
flat_r = rows.ravel()
flat_c = cols.ravel()
flat_fdir = fdir_arr.ravel()

for code, (dr, dc) in d8_offsets.items():
  m = flat_fdir == code
  nr = flat_r[m] + dr
  nc = flat_c[m] + dc
  in_bounds = (nr >= 0) & (nr < nrows) & (nc >= 0) & (nc < ncols)
  src_indices = np.where(m)[0][in_bounds]
  to_idx[src_indices] = nr[in_bounds] * ncols + nc[in_bounds]

# Topological order from headwaters down to outlets
topo_order = np.argsort(acc_arr.ravel()).astype(np.int32)

# Valid domain mask & river-only flat indices (now restricted to catchment_mask)
valid_domain = ~np.isnan(dem_subset)
river_flat = river_mask.ravel()
river_acc_flat = acc_arr.ravel()[river_flat]


###################################
# 2. Fast Daily Upstream Catchment Mean Rainfall Function
###################################
def route_day_catchment_mean(rain_2d):
  rain_clean = np.where(np.isnan(rain_2d), 0.0, rain_2d).astype(np.float64)
  cum_rain = rain_clean.ravel().copy()

  # Accumulate rainfall downstream in topological order
  for idx in topo_order:
    nxt = to_idx[idx]
    if nxt != -1:
      cum_rain[nxt] += cum_rain[idx]

  # Divide accumulated upstream rainfall by upstream cell count on river pixels
  river_mean = np.full(n_cells, np.nan, dtype=np.float32)
  river_mean[river_flat] = (cum_rain[river_flat] / river_acc_flat).astype(
      np.float32
  )
  return river_mean.reshape(nrows, ncols)


# Run across all days in parallel


# Open krieged data 
ds        = xr.open_dataset(daily_rainfall_field_path)

if 'precipitation' in ds:
    daily_rainfall_datacube = ds["precipitation"]  
else:
    daily_rainfall_datacube = ds["pr"]  


catchment_rain_stack = Parallel(n_jobs=30, prefer="processes")(
    delayed(route_day_catchment_mean)(day_grid)
    for day_grid in tqdm(daily_rainfall_datacube, desc="Routing upstream catchment rainfall")
)

# Shape: (time, y, x) â upstream catchment mean rainfall (mm/day) on catchment river pixels
catchment_rain_3d = np.stack(catchment_rain_stack, axis=0)
print("Catchment-averaged river rainfall shape:", catchment_rain_3d.shape)

# Assign threshold to minimum rainfall depth
minimum_rainfall_dept_mm = 1
catchment_rain_3d[catchment_rain_3d < minimum_rainfall_dept_mm] = 0





# compute lambdas and alphas

# 1. Extract only valid river points -> shape: (duration_days, N_river)
river_rows, river_cols = np.where(river_mask)
river_rain = catchment_rain_3d[:, river_rows, river_cols]
duration_days, n_river = river_rain.shape

# 2. Marginal wet-day frequency (lambda_t) and mean wet-day intensity (alpha_t)
# Note: Use a tiny threshold like > 0.0 (or > 0.1 mm) if numerical floating-point noise exists
wet_bool = river_rain > 0  # shape: (duration_days, N_river)
wet_counts = np.sum(wet_bool, axis=0)  # shape: (N_river,)

lambda_t = wet_counts / duration_days
alpha_t = np.divide(
    np.sum(river_rain, axis=0),
    wet_counts,
    out=np.full(n_river, np.nan, dtype=np.float32),
    where=wet_counts > 0,
)

# 3. Pairwise joint wet-day frequency (lambda_12) -> shape: (N_river, N_river)
# Matrix multiplication W^T @ W counts days where BOTH point i and point j are wet
wet_float = wet_bool.astype(np.float64)
R_wet = np.where(wet_bool, river_rain, 0.0).astype(np.float64)

joint_wet_days = wet_float.T @ wet_float  # shape: (N_river, N_river)
lambda_12 = (joint_wet_days / duration_days).astype(np.float32)

# 4. Pairwise disjoint wet-day frequencies (lambda_1, lambda_2) -> shape: (N_river, N_river)
disj_wet_days_1 = wet_counts[:, None] - joint_wet_days  # days i is wet & j is dry
disj_wet_days_2 = disj_wet_days_1.T                     # days j is wet & i is dry

lambda_1 = np.maximum(0.0, disj_wet_days_1 / duration_days).astype(np.float32)
lambda_2 = lambda_1.T

# 5. Pairwise joint mean intensities (alpha_12, alpha_21) -> shape: (N_river, N_river)
sum_joint_1 = R_wet.T @ wet_float
alpha_12 = np.divide(
    sum_joint_1,
    joint_wet_days,
    out=np.full((n_river, n_river), np.nan, dtype=np.float32),
    where=joint_wet_days > 0,
).astype(np.float32)
alpha_21 = alpha_12.T

# 6. Pairwise disjoint mean intensities (alpha_1, alpha_2) -> shape: (N_river, N_river)
total_rain_per_point = np.sum(R_wet, axis=0)[:, None]
sum_disj_1 = total_rain_per_point - sum_joint_1

alpha_1 = np.divide(
    sum_disj_1,
    disj_wet_days_1,
    out=np.zeros((n_river, n_river), dtype=np.float32),
    where=disj_wet_days_1 > 0,
).astype(np.float32)
alpha_2 = alpha_1.T



# Reconstruct 2D grids (NaN outside river network)
lambda_t_array = np.full(river_mask.shape, np.nan, dtype=np.float32)
alpha_t_array = np.full(river_mask.shape, np.nan, dtype=np.float32)

lambda_t_array[river_rows, river_cols] = lambda_t
alpha_t_array[river_rows, river_cols] = alpha_t

# Plot side-by-side
fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)

# Panel 1: Wet-day frequency (lambda_t)
im1 = axes[0].pcolormesh(
    grid_x, grid_y, lambda_t_array, shading="auto", cmap="viridis"
)
fig.colorbar(im1, ax=axes[0], shrink=0.8, label="Wet-Day Frequency Î»_t (dayâ»Â¹)")
axes[0].set(
    title="Upstream Catchment Wet-Day Frequency (Î»_t)",
    xlabel=f"Easting (m, {target_crs})",
    ylabel=f"Northing (m, {target_crs})",
)

# Panel 2: Mean wet-day intensity (alpha_t)
im2 = axes[1].pcolormesh(
    grid_x, grid_y, alpha_t_array, shading="auto", cmap="plasma"
)
fig.colorbar(
    im2, ax=axes[1], shrink=0.8, label="Mean Wet-Day Rainfall Î±_t (mm / wet day)"
)
axes[1].set(
    title="Upstream Catchment Wet-Day Intensity (Î±_t)",
    xlabel=f"Easting (m, {target_crs})",
    ylabel=f"Northing (m, {target_crs})",
)

plt.show()



###################################
#%% Pairwise Distance, Flow-Connectedness & Distance-Decay Plots
###################################
# 1. Pairwise Euclidean distance (km) between river network points
river_coords_m = np.column_stack(
    [grid_x[river_rows, river_cols], grid_y[river_rows, river_cols]]
)
dist_km = (
    np.linalg.norm(
        river_coords_m[:, None, :] - river_coords_m[None, :, :], axis=-1
    )
    / 1000.0
)

# 2. Pairwise Flow-Connectedness Matrix (True if point i drains into j or vice versa)
full_to_river = np.full(nrows * ncols, -1, dtype=np.int32)
river_flat_indices = river_rows * ncols + river_cols
full_to_river[river_flat_indices] = np.arange(n_river, dtype=np.int32)

flow_connected = np.zeros((n_river, n_river), dtype=bool)
for i, start_flat in enumerate(river_flat_indices):
  curr = start_flat
  while curr != -1:
    r_idx = full_to_river[curr]
    if r_idx != -1:
      flow_connected[i, r_idx] = True
      flow_connected[r_idx, i] = True
    curr = to_idx[curr]

# 3. Occurrence correlation (Phi / Pearson correlation of binary wet-day series I(R >= 1 mm))
denom_occ = np.sqrt(
    np.outer(lambda_t * (1.0 - lambda_t), lambda_t * (1.0 - lambda_t))
)
corr_lambda_12 = np.divide(
    lambda_12 - np.outer(lambda_t, lambda_t),
    denom_occ,
    out=np.full_like(lambda_12, np.nan),
    where=denom_occ > 0,
)

# 4. Intensity correlation (Pearson correlation of rainfall amounts on joint wet days)
wet_mask = river_rain > 0
R_wet = np.where(wet_mask, river_rain, 0.0).astype(np.float64)
W = wet_mask.astype(np.float64)

n_joint = W.T @ W
sum_x = R_wet.T @ W
sum_y = W.T @ R_wet
sum_x2 = (R_wet**2).T @ W
sum_y2 = W.T @ (R_wet**2)
sum_xy = R_wet.T @ R_wet

num_alpha = n_joint * sum_xy - sum_x * sum_y
den_alpha = np.sqrt(
    np.maximum(0.0, n_joint * sum_x2 - sum_x**2)
    * np.maximum(0.0, n_joint * sum_y2 - sum_y**2)
)
corr_alpha_12 = np.divide(
    num_alpha,
    den_alpha,
    out=np.full((n_river, n_river), np.nan, dtype=np.float32),
    where=(den_alpha > 0) & (n_joint >= 30),
).astype(np.float32)

# 5. Extract Upper-Triangle Pairs & Binned Means
triu_i, triu_j = np.triu_indices(n_river, k=1)
d_pairs = dist_km[triu_i, triu_j]
fc_pairs = flow_connected[triu_i, triu_j]

metrics = [
    (
        corr_lambda_12[triu_i, triu_j],
        "Occurrence Correlation Ï(Î»)",
        "1. Wet-Day Occurrence Correlation vs. Distance",
    ),
    (
        corr_alpha_12[triu_i, triu_j],
        "Intensity Correlation Ï(Î±)",
        "2. Wet-Day Intensity Correlation vs. Distance (Joint Wet Days)",
    ),
    (
        lambda_12[triu_i, triu_j],
        "Joint Wet-Day Frequency Î»ââ (dayâ»Â¹)",
        "3. Frequency of Joint Rainfall Events (Î»ââ) vs. Distance",
    ),
]

bins = np.linspace(0, np.percentile(d_pairs,99), 20)
bin_centers = 0.5 * (bins[:-1] + bins[1:])


def binned_mean(d, y, mask):
  means = []
  for b0, b1 in zip(bins[:-1], bins[1:]):
    in_b = mask & (d >= b0) & (d < b1) & ~np.isnan(y)
    means.append(np.mean(y[in_b]) if np.any(in_b) else np.nan)
  return np.array(means)


# 6. Plot 3-Panel Figure
fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)

rng = np.random.default_rng(42)
unconn_idx = np.where(~fc_pairs)[0]
unconn_plot = (
    rng.choice(unconn_idx, size=40000, replace=False)
    if len(unconn_idx) > 40000
    else unconn_idx
)

for ax, (vals, ylabel, title) in zip(axes, metrics):
  ax.scatter(
      d_pairs[unconn_plot],
      vals[unconn_plot],
      s=1,
      alpha=0.05,
      color="blue",
      label="Unconnected (points)",
  )
  ax.scatter(
      d_pairs[fc_pairs],
      vals[fc_pairs],
      s=1,
      alpha=0.05,
      color="red",
      label="Flow-Connected (points)",
  )
  ax.plot(
      bin_centers,
      binned_mean(d_pairs, vals, ~fc_pairs),
      color="black",
      lw=2.2,
      label="Unconnected (binned mean)",
  )
  ax.plot(
      bin_centers,
      binned_mean(d_pairs, vals, fc_pairs),
      color="black",
      lw=2.2,
      linestyle="--",
      label="Flow-Connected (binned mean)",
  )
  ax.set(
      title=title,
      xlabel="Euclidean Distance (km)",
      ylabel=ylabel,
      ylim=(0, 1)
  )
  ax.grid(True, linestyle="--", alpha=0.4)

axes[0].legend(loc="upper right", fontsize=8.5)
plt.show()




###################
## compute rho model 1 
###################


# create distance matrix between all pairs of river pixels
# Extract (x, y) coordinates in meters for all river pixels -> shape: (n_river, 2)
river_coords_m = np.column_stack(
    [grid_x[river_rows, river_cols], grid_y[river_rows, river_cols]]
)

# Compute 2D pairwise Euclidean distance matrix in km -> shape: (n_river, n_river)
distance_matix_km = cdist(river_coords_m, river_coords_m, metric="euclidean") / 1000.0





# Copies of lambda_t and alpha_t repeated across columns -> shape: (n_river, n_river)
# (Every column j holds a copy of the vector, so entry [i, j] = value of point i)
lambda_2d_cols = np.tile(lambda_t[:, None], (1, n_river))
alpha_2d_cols  = np.tile(alpha_t[:, None], (1, n_river))



rho_model =  lambda_12 / np.sqrt(lambda_2d_cols.T * lambda_2d_cols)  * 0.5 * (1+corr_alpha_12)


# Get row and column indices of the strict upper triangle (k=1 excludes the diagonal)
triu_i, triu_j = np.triu_indices_from(rho_model, k=1)

# Extract the unique pairwise values as a 1D array
rho_model_unique = rho_model[triu_i, triu_j]
distance_matix_km_unique = distance_matix_km[triu_i, triu_j]



# =============================================================================
# 
# ###################
# ## compute rho model 2
# ###################
# 
# # create distance matrix between all pairs of river pixels
# # Extract (x, y) coordinates in meters for all river pixels -> shape: (n_river, 2)
# river_coords_m = np.column_stack(
#     [grid_x[river_rows, river_cols], grid_y[river_rows, river_cols]]
# )
# 
# # Compute 2D pairwise Euclidean distance matrix in km -> shape: (n_river, n_river)
# distance_matix_km = cdist(river_coords_m, river_coords_m, metric="euclidean") / 1000.0
# 
# # Compute measured correlation between joint rainfall intensities (corr_alpha_12)
# mean_j1 = np.where(np.isnan(alpha_12), 0.0, alpha_12)
# mean_j2 = np.where(np.isnan(alpha_21), 0.0, alpha_21)
# 
# exy = (R_wet.T @ R_wet) / duration_days
# cov_joint = exy - lambda_12 * mean_j1 * mean_j2
# var_j1 = np.maximum(0.0, ((R_wet**2).T @ wet_float) / duration_days - lambda_12 * mean_j1**2)
# var_j2 = var_j1.T
# 
# denom_corr = np.sqrt(var_j1 * var_j2)
# corr_alpha_12 = np.divide(
#     cov_joint,
#     denom_corr,
#     out=np.zeros_like(cov_joint, dtype=np.float64),
#     where=denom_corr > 0,
# ).astype(np.float32)
# 
# # Compute rho_model using the second theoretical expression (frequency, intensity, and corr_alpha_12)
# num_2 = 0.5 * lambda_12 * alpha_12 * alpha_21 * (1.0 + corr_alpha_12)
# den_2 = np.sqrt(
#     (lambda_12 * alpha_12**2 + lambda_1 * alpha_1**2)
#     * (lambda_12 * alpha_21**2 + lambda_2 * alpha_2**2)
# )
# rho_model = np.divide(
#     num_2,
#     den_2,
#     out=np.full_like(num_2, np.nan, dtype=np.float32),
#     where=den_2 > 0,
# )
# 
# # Get row and column indices of the strict upper triangle (k=1 excludes the diagonal)
# triu_i, triu_j = np.triu_indices_from(rho_model, k=1)
# 
# # Extract the unique pairwise values as a 1D array
# rho_model_unique = rho_model[triu_i, triu_j]
# distance_matix_km_unique = distance_matix_km[triu_i, triu_j]
# 
# =============================================================================



# =============================================================================
# ###################
# ## compute rho model 3
# ###################
# 
# # create distance matrix between all pairs of river pixels
# # Extract (x, y) coordinates in meters for all river pixels -> shape: (n_river, 2)
# river_coords_m = np.column_stack(
#     [grid_x[river_rows, river_cols], grid_y[river_rows, river_cols]]
# )
# 
# # Compute 2D pairwise Euclidean distance matrix in km -> shape: (n_river, n_river)
# distance_matix_km = cdist(river_coords_m, river_coords_m, metric="euclidean") / 1000.0
# 
# # Compute measured correlation between joint rainfall intensities (corr_alpha_12)
# mean_j1 = np.where(np.isnan(alpha_12), 0.0, alpha_12)
# mean_j2 = np.where(np.isnan(alpha_21), 0.0, alpha_21)
# 
# exy = (R_wet.T @ R_wet) / duration_days
# cov_joint = exy - lambda_12 * mean_j1 * mean_j2
# var_j1 = np.maximum(0.0, ((R_wet**2).T @ wet_float) / duration_days - lambda_12 * mean_j1**2)
# var_j2 = var_j1.T
# 
# denom_corr = np.sqrt(var_j1 * var_j2)
# corr_alpha_12 = np.divide(
#     cov_joint,
#     denom_corr,
#     out=np.zeros_like(cov_joint, dtype=np.float64),
#     where=denom_corr > 0,
# ).astype(np.float32)
# 
# # Unconditional mean daily rainfall at point i (mu_1) and point j (mu_2)
# mu_1 = lambda_12 * mean_j1 + lambda_1 * alpha_1
# mu_2 = lambda_12 * mean_j2 + lambda_2 * alpha_2
# 
# # Compute rho_model_3 (full frequency, distinct joint/disjoint intensity, and corr_alpha_12)
# num_3 = lambda_12 * mean_j1 * mean_j2 * (1.0 + corr_alpha_12) - (mu_1 * mu_2)
# den_3 = np.sqrt(
#     (2.0 * lambda_12 * mean_j1**2 + 2.0 * lambda_1 * alpha_1**2 - mu_1**2)
#     * (2.0 * lambda_12 * mean_j2**2 + 2.0 * lambda_2 * alpha_2**2 - mu_2**2)
# )
# rho_model = np.divide(
#     num_3,
#     den_3,
#     out=np.full_like(num_3, np.nan, dtype=np.float32),
#     where=den_3 > 0,
# )
# 
# # Get row and column indices of the strict upper triangle (k=1 excludes the diagonal)
# triu_i, triu_j = np.triu_indices_from(rho_model, k=1)
# 
# # Extract the unique pairwise values as a 1D array
# rho_model_unique = rho_model[triu_i, triu_j]
# distance_matix_km_unique = distance_matix_km[triu_i, triu_j]
# 
# =============================================================================

###################
#%% plot
###################

# Distance bins (up to 99th percentile to avoid sparse tail noise)
bins = np.linspace(0, np.percentile(distance_matix_km_unique, 99), 20)
bin_centers = 0.5 * (bins[:-1] + bins[1:])


def binned_median(d, y, mask):
  medians = []
  for b0, b1 in zip(bins[:-1], bins[1:]):
    in_b = mask & (d >= b0) & (d < b1) & ~np.isnan(y)
    medians.append(np.median(y[in_b]) if np.any(in_b) else np.nan)
  return np.array(medians)


# Subsample unconnected pairs for fast scatter rendering
rng = np.random.default_rng(42)
unconn_idx = np.where(~fc_pairs)
unconn_plot = (
    rng.choice(unconn_idx, size=40000, replace=False)
    if len(unconn_idx) > 40000
    else unconn_idx
)

# Plot
fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)

ax.scatter(
    distance_matix_km_unique[unconn_plot],
    rho_model_unique[unconn_plot],
    s=1,
    alpha=0.05,
    color="blue",
    label="Unconnected (points)",
)
ax.scatter(
    distance_matix_km_unique[fc_pairs],
    rho_model_unique[fc_pairs],
    s=1,
    alpha=0.05,
    color="red",
    label="Flow-Connected (points)",
)
ax.plot(
    bin_centers,
    binned_median(distance_matix_km_unique, rho_model_unique, ~fc_pairs),
    color="black",
    lw=2.2,
    label="Unconnected (binned median)",
)
ax.plot(
    bin_centers,
    binned_median(distance_matix_km_unique, rho_model_unique, fc_pairs),
    color="black",
    lw=2.2,
    linestyle="--",
    label="Flow-Connected (binned median)",
)

ax.set(
    title=r"Modelled Correlation ($\rho_{12}$) vs. Distance",
    xlabel="Euclidean Distance (km)",
    ylabel=r"Correlation $\rho_{12}$",
    ylim=(0, 1),
    xlim=(0, None)
)
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(loc="upper right", fontsize=9)
plt.show()





###################################
# Compute & Plot Average Modelled Correlation Along the Network
###################################
# Mean modelled correlation of each river point with all other points in the network -> shape: (n_river,)
mean_rho_per_point = np.nanmean(rho_model, axis=1)

# Overall network-wide mean & median pairwise correlation
network_mean_rho = float(np.nanmean(rho_model_unique))
network_median_rho = float(np.nanmedian(rho_model_unique))
print(
    f"Network-wide pairwise Ïââ â Mean: {network_mean_rho:.3f}, Median:"
    f" {network_median_rho:.3f}"
)

# 2. Map back onto the 2D spatial grid (NaN outside the river network)
rho_mean_grid = np.full(river_mask.shape, np.nan, dtype=np.float32)
rho_mean_grid[river_rows, river_cols] = mean_rho_per_point

# 3. Plot Spatial Map of Average Network Correlation + Histogram
fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)

# Panel 1: Spatial map along the river network
im = axes[0].pcolormesh(
    grid_x,
    grid_y,
    rho_mean_grid,
    shading="auto",
    cmap="magma",
    vmin=np.nanpercentile(mean_rho_per_point, 2),
    vmax=np.nanpercentile(mean_rho_per_point, 98),
)
fig.colorbar(
    im,
    ax=axes[0],
    shrink=0.8,
    label=r"Mean Pairwise Correlation $\overline{\rho}_{12}$",
)
axes[0].set(
    title="Average Modelled Correlation Along River Network",
    xlabel=f"Easting (m, {target_crs})",
    ylabel=f"Northing (m, {target_crs})",
)

# Panel 2: Distribution across all river network points
axes[1].hist(
    mean_rho_per_point[~np.isnan(mean_rho_per_point)],
    bins=25,
    color="steelblue",
    edgecolor="white",
)
axes[1].axvline(
    network_mean_rho,
    color="crimson",
    lw=2,
    linestyle="--",
    label=f"Network Mean = {network_mean_rho:.3f}",
)
axes[1].set(
    title=r"Distribution of Point-Averaged $\overline{\rho}_{12}$",
    xlabel=r"Mean Correlation with Rest of Network ($\overline{\rho}_{12}$)",
    ylabel="River Pixel Count",
)
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.4)

plt.show()



###################################
# 4-Panel Map: Correlation of Assigned Locations with Rest of Network
###################################
# Helper to snap any WGS84 (lon, lat) point to the nearest pixel in your active river network
river_xs = grid_x[river_rows, river_cols]
river_ys = grid_y[river_rows, river_cols]
river_areas_km2 = (
    acc_arr[river_rows, river_cols] * (target_res**2) / (1000.0**2)
)


def snap_lonlat_to_river_idx(lon, lat):
  xs, ys = transform("EPSG:4326", target_crs, [lon], [lat])
  return int(np.argmin((river_xs - xs[0]) ** 2 + (river_ys - ys[0]) ** 2))


# 1. Assign your 4 locations as (Name, lon, lat) â defaults set along the Neckar basin
assigned_locations = [
    ("1. Outlet (Heidelberg)", lon_outlet, lat_outlet),
    ("2. Lower Mainstem (Heilbronn)", 9.22, 49.14),
    ("3. Mid-Basin (Stuttgart)", 9.22, 48.80),
    ("4. Upper Headwater (TÃ¼bingen)", 9.05, 48.52),
]

# 2. Plot 2x2 Spatial Correlation Maps
fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)

for ax, (name, lon_pt, lat_pt) in zip(axes.ravel(), assigned_locations):
  pt_idx = snap_lonlat_to_river_idx(lon_pt, lat_pt)

  # Map row `pt_idx` of rho_model onto the 2D river grid
  rho_pt_grid = np.full(river_mask.shape, np.nan, dtype=np.float32)
  rho_pt_grid[river_rows, river_cols] = rho_model[pt_idx, :]

  # Plot catchment boundary if available
  if "catchment_gdf" in globals():
    catchment_gdf.boundary.plot(
        ax=ax, color="dimgray", linewidth=1.2, linestyle="--", zorder=2
    )

  im = ax.pcolormesh(
      grid_x,
      grid_y,
      rho_pt_grid,
      shading="auto",
      cmap="viridis",
      vmin=0.5,
      vmax=1.0,
  )

  # Mark the snapped reference river point
  px = river_xs[pt_idx]
  py = river_ys[pt_idx]
  area_km2 = river_areas_km2[pt_idx]

  ax.scatter(
      px,
      py,
      c="crimson",
      edgecolor="white",
      linewidth=1.2,
      s=110,
      marker="o",
      zorder=5,
      label=f"Snapped Point ({area_km2:,.0f} kmÂ²)",
  )

  ax.set(
      title=f"{name} â Area: {area_km2:,.0f} kmÂ²",
      xlabel=f"Easting (m, {target_crs})",
      ylabel=f"Northing (m, {target_crs})",
  )
  ax.legend(loc="upper right", fontsize=9)

# Shared colorbar across all 4 panels
fig.colorbar(
    im,
    ax=axes,
    shrink=0.75,
    pad=0.02,
    label=r"Modelled Correlation $\rho_{12}$ with Reference Point",
)
plt.show()



###################################
#%% Optimization Greedy Station Placement ("minimax" vs. "max_gain")
###################################

# ===================================
# 1. USER INPUTS
# ===================================
method = "max_gain"  # Optimization method: "minimax" (k-center) or "max_gain" (k-medoids)

initial_lonlat = [
    (lon_outlet, lat_outlet),  # List of m initial (lon, lat) stations (can be empty [])
    (9.19,49.12)
]

n_new = 5  # Number of additional stations (n) to add


# ===================================
# 2. SETUP & HELPER FUNCTIONS
# ===================================
river_xs = grid_x[river_rows, river_cols]
river_ys = grid_y[river_rows, river_cols]
n_river = rho_model.shape[0]


def snap_lonlat_to_river_idx(lon, lat):
  xs, ys = transform("EPSG:4326", target_crs, [lon], [lat])
  return int(np.argmin((river_xs - xs[0]) ** 2 + (river_ys - ys[0]) ** 2))


def find_best_max_gain_candidate(rho_mat, current_max, excluded_indices, chunk_size=2000):
  n_pts = rho_mat.shape[1]
  gains = np.empty(n_pts, dtype=np.float64)
  cur_col = current_max[:, None]

  for start in range(0, n_pts, chunk_size):
    end = min(start + chunk_size, n_pts)
    gain_chunk = np.maximum(0.0, rho_mat[:, start:end] - cur_col)
    gains[start:end] = np.nansum(gain_chunk, axis=0)

  gains[excluded_indices] = -np.inf
  best_idx = int(np.argmax(gains))
  return best_idx, float(gains[best_idx])


# Snap initial stations to unique river pixel indices
selected_indices = list(
    dict.fromkeys(snap_lonlat_to_river_idx(lon, lat) for lon, lat in initial_lonlat)
)
m_initial = len(selected_indices)


# ===================================
# 3. GREEDY OPTIMIZATION LOOP
# ===================================
history = []

for step in range(n_new + 1):
  if len(selected_indices) == 0:
    max_corr_per_point = np.zeros(n_river, dtype=np.float64)
  else:
    rho_to_selected = rho_model[:, selected_indices]
    max_corr_per_point = np.nanmax(rho_to_selected, axis=1)

  min_val = float(np.nanmin(max_corr_per_point))
  mean_val = float(np.nanmean(max_corr_per_point))

  if method == "minimax":
    scores = -max_corr_per_point.copy()
    scores[selected_indices] = -np.inf
    next_idx = int(np.nanargmax(scores))
    next_metric = float(max_corr_per_point[next_idx])
    log_msg = f"Next worst idx={next_idx} (Min max-corr = {next_metric:.3f})"

  elif method == "max_gain":
    next_idx, total_gain = find_best_max_gain_candidate(
        rho_model, max_corr_per_point, selected_indices
    )
    next_metric = total_gain / n_river
    log_msg = f"Next max-gain idx={next_idx} (+{next_metric:.4f} mean gain)"

  else:
    raise ValueError("method must be 'minimax' or 'max_gain'")

  history.append({
      "step": step,
      "selected_indices": list(selected_indices),
      "max_corr_map": max_corr_per_point.copy(),
      "next_idx": next_idx,
      "next_metric": next_metric,
      "min_val": min_val,
      "mean_val": mean_val,
  })

  print(
      f"[{method}] Step {step} ({len(selected_indices)} stations) | "
      f"Min={min_val:.3f}, Mean={mean_val:.3f} | {log_msg}"
  )

  if step < n_new:
    selected_indices.append(next_idx)


# ===================================
# 4. PLOT EVOLUTION MAPS ACROSS STEPS
# ===================================
n_panels = len(history)
ncols_plot = min(3, n_panels)
nrows_plot = int(np.ceil(n_panels / ncols_plot))

vmin_plot = history[1]["min_val"] if len(history) > 1 else 0.0

fig, axes = plt.subplots(
    nrows_plot,
    ncols_plot,
    figsize=(5.5 * ncols_plot, 4.8 * nrows_plot),
    constrained_layout=True,
)
axes_flat = np.atleast_1d(axes).ravel()

for ax, record in zip(axes_flat, history):
  step = record["step"]
  sel = record["selected_indices"]
  next_idx = record["next_idx"]

  cov_grid = np.full(river_mask.shape, np.nan, dtype=np.float32)
  cov_grid[river_rows, river_cols] = record["max_corr_map"]

  if "catchment_gdf" in globals():
    catchment_gdf.boundary.plot(
        ax=ax, color="dimgray", linewidth=1.1, linestyle="--", zorder=2
    )

  im = ax.pcolormesh(
      grid_x,
      grid_y,
      cov_grid,
      shading="auto",
      cmap="viridis",
      #vmin=vmin_plot,
      vmin=0.5,
      vmax=1.0,
  )

  init_sel = sel[:m_initial]
  added_sel = sel[m_initial:]

  if init_sel:
    ax.scatter(
        river_xs[init_sel],
        river_ys[init_sel],
        c="white",
        edgecolor="black",
        s=85,
        zorder=5,
        label=f"Initial stations ({m_initial})",
    )
  if added_sel:
    ax.scatter(
        river_xs[added_sel],
        river_ys[added_sel],
        c="cyan",
        edgecolor="black",
        s=85,
        zorder=6,
        label="Added stations",
    )

  if step < n_new or method == "minimax":
    if method == "minimax":
      marker_cfg = dict(
          c="crimson",
          edgecolor="white",
          marker="X",
          s=130,
          label=f"Min max-Ï = {record['next_metric']:.2f}",
      )
    else:
      marker_cfg = dict(
          c="gold",
          edgecolor="black",
          marker="*",
          s=180,
          label=f"Next max-gain (+{record['next_metric']:.3f})",
      )
    ax.scatter(river_xs[next_idx], river_ys[next_idx], zorder=7, **marker_cfg)

  ax.set(
      title=(
          f"[{method}] Step {step}: {len(sel)} Station(s)\n"
          f"Min={record['min_val']:.3f}, Mean={record['mean_val']:.3f}"
      ),
      xlabel=f"Easting (m, {target_crs})",
      ylabel=f"Northing (m, {target_crs})",
  )
  ax.legend(loc="upper right", fontsize=8)

for ax in axes_flat[n_panels:]:
  ax.set_visible(False)

fig.colorbar(
    im,
    ax=axes_flat[:n_panels],
    shrink=0.75,
    pad=0.02,
    extend="min",
    label=r"Max Correlation $\max_{k \in S} \rho_{i, k}$",
)
plt.show()





###################################

#%%












###################################
#%% Histogram: Distribution of All Pairwise Correlations on the Network
###################################
valid_all = ~np.isnan(rho_model_unique)
valid_fc = valid_all & fc_pairs
valid_unconn = valid_all & ~fc_pairs

rho_all = rho_model_unique[valid_all]
rho_fc = rho_model_unique[valid_fc]
rho_unconn = rho_model_unique[valid_unconn]

bins = np.linspace(0, 1, 41)  # 40 bins of width 0.025 from 0 to 1

fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)

# Overall distribution (filled background)
ax.hist(
    rho_all,
    bins=bins,
    density=True,
    color="steelblue",
    alpha=0.45,
    edgecolor="white",
    label=f"All Pairs (n={len(rho_all):,}, mean={np.mean(rho_all):.3f})",
)

# Flow-unconnected vs. flow-connected step outlines
ax.hist(
    rho_unconn,
    bins=bins,
    density=True,
    histtype="step",
    linewidth=2.0,
    color="black",
    label=f"Unconnected (n={len(rho_unconn):,}, mean={np.mean(rho_unconn):.3f})",
)
ax.hist(
    rho_fc,
    bins=bins,
    density=True,
    histtype="step",
    linewidth=2.0,
    linestyle="--",
    color="crimson",
    label=(
        f"Flow-Connected (n={len(rho_fc):,}, mean={np.mean(rho_fc):.3f})"
    ),
)

# Vertical reference lines for overall mean & median
ax.axvline(
    np.mean(rho_all),
    color="navy",
    linestyle=":",
    linewidth=1.8,
    label=f"Overall Mean = {np.mean(rho_all):.3f}",
)
ax.axvline(
    np.median(rho_all),
    color="darkorange",
    linestyle="-.",
    linewidth=1.8,
    label=f"Overall Median = {np.median(rho_all):.3f}",
)

ax.set(
    title=r"Distribution of Pairwise Modelled Correlations ($\rho_{12}$) Across Network",
    xlabel=r"Pairwise Modelled Correlation $\rho_{12}$",
    ylabel="Probability Density",
    xlim=(0, 1),
)
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(loc="upper left", fontsize=9)
plt.show()

#%%


###################################
#%% Save Correlation Matrix, Distance Matrix & Spatial Metadata
###################################

# 1. Compute WGS84 (lon, lat) for every river pixel so points are portable across CRS
river_lons, river_lats = transform(
    target_crs, "EPSG:4326", river_xs.tolist(), river_ys.tolist()
)
river_lons = np.asarray(river_lons, dtype=np.float64)
river_lats = np.asarray(river_lats, dtype=np.float64)

# Ensure upstream drainage area per river pixel is available
river_areas_km2 = (
    acc_arr[river_rows, river_cols] * (target_res**2) / (1000.0**2)
).astype(np.float32)

# 2. Save all matrices, point attributes, and 2D grid reconstruction info to .npz
npz_out_path = results_path_folder / f"river_network_data.npz"

np.savez_compressed(
    npz_out_path,
    # --- Pairwise Matrices: shape (n_river, n_river) ---
    rho_model=rho_model.astype(np.float32),
    distance_matrix_km=distance_matix_km.astype(np.float32),
    flow_connected=flow_connected.astype(bool),
    corr_lambda_12=corr_lambda_12.astype(np.float32),
    corr_alpha_12=corr_alpha_12.astype(np.float32),
    lambda_12=lambda_12.astype(np.float32),
    # --- 1D River Point Attributes: shape (n_river,) ---
    river_rows=river_rows.astype(np.int32),
    river_cols=river_cols.astype(np.int32),
    river_xs=river_xs.astype(np.float64),
    river_ys=river_ys.astype(np.float64),
    river_lons=river_lons,
    river_lats=river_lats,
    river_areas_km2=river_areas_km2,
    lambda_t=lambda_t.astype(np.float32),
    alpha_t=alpha_t.astype(np.float32),
    # --- 2D Grid Reconstruction & Catchment Metadata ---
    grid_x=grid_x.astype(np.float64),
    grid_y=grid_y.astype(np.float64),
    river_mask=river_mask.astype(bool),
    catchment_mask=catchment_mask.astype(bool),
    target_crs=str(target_crs),
    target_res=float(target_res),
    usecase=str(usecase),
    lon_outlet=float(lon_outlet),
    lat_outlet=float(lat_outlet),
    stream_threshold_skm=float(stream_threshold_skm),
)

# 3. Save catchment polygon & river network vectors as GeoPackages for direct plotting
catchment_gpkg_path = results_path_folder / "catchment_boundary.gpkg"
streams_gpkg_path = results_path_folder /  "catchment_streams.gpkg"

catchment_gdf.to_file(catchment_gpkg_path, driver="GPKG")
if not catchment_streams.empty:
  catchment_streams.to_file(streams_gpkg_path, driver="GPKG")

print(f"Saved network matrices & spatial metadata -> {npz_out_path}")
print(f"Saved catchment boundary -> {catchment_gpkg_path}")

#%%
