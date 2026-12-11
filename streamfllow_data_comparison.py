from pathlib import Path
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

# ===================================
# 1. LOAD SAVED NETWORK DATA
# ===================================
usecase = "Neckar"
results_path_folder = Path(
    r"/home/bettand/Desktop/SCRATCH_bettand/streamflow_correlation/results/"
)
camels_gpkg_path = Path(
    r"/home/bettand/Desktop/SCRATCH_bettand/streamflow_correlation/data/camel_de/camels_de/CAMELS_DE_catchment_boundaries/gauging_stations/CAMELS_DE_gauging_stations.gpkg"
)
streamflow_timeseries_folder = Path(
    r"/home/bettand/Desktop/SCRATCH_bettand/streamflow_correlation/data/camel_de/camels_de/timeseries/"
)

data = np.load(
    results_path_folder / f"{usecase}_river_network_data.npz", allow_pickle=False
)

rho_model = data["rho_model"]
distance_matrix_km = data["distance_matrix_km"]
flow_connected = data["flow_connected"]
river_rows = data["river_rows"]
river_cols = data["river_cols"]
grid_x = data["grid_x"]
grid_y = data["grid_y"]
river_mask = data["river_mask"]
target_crs = str(data["target_crs"])

catchment_gdf = gpd.read_file(
    results_path_folder / f"{usecase}_catchment_boundary.gpkg"
)

# ===================================
# 2. PREPARE MAP & PAIRWISE ARRAYS
# ===================================
rho_no_diag = rho_model.copy()
np.fill_diagonal(rho_no_diag, np.nan)
mean_rho_per_point = np.nanmean(rho_no_diag, axis=1)

rho_mean_grid = np.full(river_mask.shape, np.nan, dtype=np.float32)
rho_mean_grid[river_rows, river_cols] = mean_rho_per_point

triu_i, triu_j = np.triu_indices_from(rho_model, k=1)
d_pairs = distance_matrix_km[triu_i, triu_j]
rho_pairs = rho_model[triu_i, triu_j]
fc_pairs = flow_connected[triu_i, triu_j]

bins = np.linspace(0, np.nanpercentile(d_pairs, 99), 20)
bin_centers = 0.5 * (bins[:-1] + bins[1:])


def binned_median(d, y, mask):
  medians = []
  for b0, b1 in zip(bins[:-1], bins[1:]):
    in_b = mask & (d >= b0) & (d < b1) & ~np.isnan(y)
    medians.append(np.median(y[in_b]) if np.any(in_b) else np.nan)
  return np.array(medians)


rng = np.random.default_rng(42)
unconn_idx = np.where(~fc_pairs)[0]
unconn_plot = (
    rng.choice(unconn_idx, size=40000, replace=False)
    if len(unconn_idx) > 40000
    else unconn_idx
)

#%%
###################################
# 3. EXTRACT CAMELS-DE STATIONS IN CATCHMENT & PLOT MAP
###################################
stations_gdf = gpd.read_file(camels_gpkg_path)
print("Available columns:", list(stations_gdf.columns))
print(f"Total CAMELS-DE stations: {len(stations_gdf)}")

stations_wgs84 = stations_gdf.to_crs("EPSG:4326")
stations_gdf["lon"] = stations_wgs84.geometry.x
stations_gdf["lat"] = stations_wgs84.geometry.y

stations_in_catchment = (
    gpd.sjoin(
        stations_gdf.to_crs(catchment_gdf.crs),
        catchment_gdf,
        predicate="within",
    )
    .drop(columns=["index_right"])
    .reset_index(drop=True)
)
print(f"Stations inside {usecase} catchment: {len(stations_in_catchment)}")

name_col = next(
    (c for c in ["gauge_name", "name", "station_name"] if c in stations_in_catchment.columns),
    stations_in_catchment.columns[0],
)
id_col = next(
    (c for c in ["gauge_id", "id", "provider_id"] if c in stations_in_catchment.columns),
    None,
)
cols_to_keep = [c for c in [id_col, name_col, "water_body_name", "lon", "lat"] if c and c in stations_in_catchment.columns]
stations_table = stations_in_catchment[cols_to_keep].reset_index(drop=True)
print(stations_table.head(15))

camels_initial_lonlat = list(zip(stations_table["lon"], stations_table["lat"]))

st_xs = stations_in_catchment.geometry.x.to_numpy()
st_ys = stations_in_catchment.geometry.y.to_numpy()

fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)

catchment_gdf.boundary.plot(
    ax=ax,
    color="dimgray",
    linewidth=1.3,
    linestyle="--",
    zorder=2,
    label="Catchment Boundary",
)

im = ax.pcolormesh(
    grid_x,
    grid_y,
    rho_mean_grid,
    shading="auto",
    cmap="viridis",
    vmin=np.nanmin(mean_rho_per_point),
    vmax=1.0,
    zorder=3,
)

ax.scatter(
    st_xs,
    st_ys,
    c="white",
    edgecolor="black",
    s=75,
    zorder=5,
    label=f"CAMELS-DE Stations (n={len(stations_in_catchment)})",
)

fig.colorbar(
    im,
    ax=ax,
    shrink=0.75,
    pad=0.02,
    label=r"Mean Pairwise Correlation $\overline{\rho}_{12}$",
)

ax.set(
    title=f"{usecase}: Mean Correlation & CAMELS-DE Gauging Stations",
    xlabel=f"Easting (m, {target_crs})",
    ylabel=f"Northing (m, {target_crs})",
)
ax.legend(loc="upper right", fontsize=9)
plt.show()

#%%
###################################
# 4. LOAD STREAMFLOW TIMESERIES FOR CATCHMENT STATIONS
###################################
id_col = next(
    (
        c
        for c in ["gauge_id", "id", "provider_id"]
        if c in stations_in_catchment.columns
    ),
    stations_in_catchment.columns[0],
)
gauge_ids = stations_in_catchment[id_col].astype(str).tolist()

# Streamflow column ("discharge_vol_obs" in mÂ³/s or "discharge_spec_obs" in mm/day)
q_col = "discharge_spec_obs"

series_dict = {}
missing_ids = []

for gid in gauge_ids:
  csv_path = streamflow_timeseries_folder / f"CAMELS_DE_hydromet_timeseries_{gid}.csv"
  if csv_path.exists():
    df_st = pd.read_csv(
        csv_path,
        usecols=["date", q_col],
        parse_dates=["date"],
        index_col="date",
    )
    series_dict[gid] = df_st[q_col]
  else:
    missing_ids.append(gid)

discharge_df = pd.DataFrame(series_dict).sort_index()

print(
    f"Loaded streamflow ({q_col}) for {discharge_df.shape[1]}/{len(gauge_ids)} stations"
    f" ({discharge_df.index.min().date()} to {discharge_df.index.max().date()})."
)
if missing_ids:
  print(f"Missing CSV files for {len(missing_ids)} gauge(s): {missing_ids}")

print(discharge_df.head())

#%%
###################################
# 5. COMPARE OBSERVED STREAMFLOW CORRELATIONS VS. MODELLED CORRELATIONS
###################################
river_xs = (
    data["river_xs"] if "river_xs" in data else grid_x[river_rows, river_cols]
)
river_ys = (
    data["river_ys"] if "river_ys" in data else grid_y[river_rows, river_cols]
)

valid_gids = [
    gid for gid in discharge_df.columns if discharge_df[gid].notna().sum() >= 365
]
st_sub = (
    stations_in_catchment.set_index("gauge_id").loc[valid_gids].reset_index()
)

st_xs = st_sub.geometry.x.to_numpy()
st_ys = st_sub.geometry.y.to_numpy()
snapped_river_idx = np.array([
    int(np.argmin((river_xs - x) ** 2 + (river_ys - y) ** 2))
    for x, y in zip(st_xs, st_ys)
])
st_sub["river_idx"] = snapped_river_idx
st_sub["snap_dist_km"] = (
    np.hypot(
        river_xs[snapped_river_idx] - st_xs, river_ys[snapped_river_idx] - st_ys
    )
    / 1000.0
)

ordered_gids = st_sub["gauge_id"].tolist()
n_st = len(ordered_gids)
print(f"Comparing {n_st} stations with >= 365 valid streamflow days.")

corr_obs_df = discharge_df[ordered_gids].corr(method="pearson", min_periods=365)
corr_obs_mat = corr_obs_df.to_numpy()

st_coords_m = np.column_stack([st_xs, st_ys])
dist_st_km = cdist(st_coords_m, st_coords_m, metric="euclidean") / 1000.0

corr_mod_mat = rho_model[np.ix_(snapped_river_idx, snapped_river_idx)]
fc_st_mat = flow_connected[np.ix_(snapped_river_idx, snapped_river_idx)]

triu_i, triu_j = np.triu_indices(n_st, k=1)
d_pairs_st = dist_st_km[triu_i, triu_j]
obs_pairs = corr_obs_mat[triu_i, triu_j]
mod_pairs = corr_mod_mat[triu_i, triu_j]
fc_pairs_st = fc_st_mat[triu_i, triu_j]

valid_pair_mask = ~np.isnan(obs_pairs) & ~np.isnan(mod_pairs)
d_valid = d_pairs_st[valid_pair_mask]
obs_valid = obs_pairs[valid_pair_mask]
mod_valid = mod_pairs[valid_pair_mask]
fc_valid = fc_pairs_st[valid_pair_mask]

r_val = float(np.corrcoef(obs_valid, mod_valid)[0, 1])
rmse_val = float(np.sqrt(np.mean((mod_valid - obs_valid) ** 2)))
bias_val = float(np.mean(mod_valid - obs_valid))

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), constrained_layout=True)
dot_size = 12

# --- Panel 1: Distance vs. Observed Streamflow Correlation ---
axes[0].scatter(
    d_valid[~fc_valid],
    obs_valid[~fc_valid],
    s=dot_size,
    alpha=0.4,
    color="steelblue",
    edgecolors="none",
    label=f"Unconnected (n={np.sum(~fc_valid):,})",
)
axes[0].scatter(
    d_valid[fc_valid],
    obs_valid[fc_valid],
    s=dot_size,
    alpha=0.8,
    color="crimson",
    edgecolors="none",
    label=f"Flow-Connected (n={np.sum(fc_valid):,})",
)
axes[0].set(
    title="1. Station Distance vs. Observed Correlation",
    xlabel="Euclidean Distance Between Stations (km)",
    ylabel=r"Observed Streamflow Correlation $r_{\mathrm{obs}}$",
    xlim=(0, None),
    ylim=(0, 1.02),
)
axes[0].grid(True, linestyle="--", alpha=0.4)
axes[0].legend(loc="lower left", fontsize=9, markerscale=1.8)

# --- Panel 2: Observed vs. Modelled Correlation Scatterplot ---
axes[1].scatter(
    obs_valid[~fc_valid],
    mod_valid[~fc_valid],
    s=dot_size,
    alpha=0.4,
    color="steelblue",
    edgecolors="none",
    label="Unconnected pairs",
)
axes[1].scatter(
    obs_valid[fc_valid],
    mod_valid[fc_valid],
    s=dot_size,
    alpha=0.8,
    color="crimson",
    edgecolors="none",
    label="Flow-connected pairs",
)

min_x = float(np.nanmin(obs_valid))
one_to_one = np.linspace(min_x, 1.0, 2)
axes[1].plot(
    one_to_one,
    one_to_one,
    color="black",
    linestyle="--",
    linewidth=1.6,
    label="1:1 Line",
)

metrics_text = (
    f"Pairs: {len(obs_valid):,}\n"
    f"Pearson r = {r_val:.3f}\n"
    f"RMSE = {rmse_val:.3f}\n"
    f"Bias = {bias_val:+.3f}"
)
axes[1].text(
    0.05,
    0.95,
    metrics_text,
    transform=axes[1].transAxes,
    fontsize=9.5,
    verticalalignment="top",
    bbox=dict(
        boxstyle="round,pad=0.35",
        facecolor="white",
        alpha=0.85,
        edgecolor="gray",
    ),
)

axes[1].set(
    title="2. Observed vs. Modelled Correlation",
    xlabel=r"Observed Streamflow Correlation $r_{\mathrm{obs}}$",
    ylabel=r"Modelled Correlation $\rho_{\mathrm{model}}$",
    xlim=(min_x, 1.02),
    ylim=(min_x, 1.02),
)
axes[1].grid(True, linestyle="--", alpha=0.4)
axes[1].legend(loc="lower right", fontsize=9, markerscale=1.8)

plt.show()

#%%
###################################
# 6. COMPARE OBSERVED CORRELATION (r) WITH SYMMETRIC MODIFIED KGE COMPONENTS
###################################

# Compute symmetric beta, gamma & KGE' on overlapping days
Q_mat = discharge_df[ordered_gids].to_numpy(dtype=np.float64)
n_st = Q_mat.shape[1]

beta_mat = np.full((n_st, n_st), np.nan, dtype=np.float64)
gamma_mat = np.full((n_st, n_st), np.nan, dtype=np.float64)

for i in range(n_st):
  qi = Q_mat[:, i]
  valid_i = ~np.isnan(qi)
  for j in range(i + 1, n_st):
    qj = Q_mat[:, j]
    both_valid = valid_i & ~np.isnan(qj)
    if np.sum(both_valid) < 365:
      continue

    qi_ov = qi[both_valid]
    qj_ov = qj[both_valid]

    mu_i = np.mean(qi_ov)
    mu_j = np.mean(qj_ov)
    sd_i = np.std(qi_ov, ddof=1)
    sd_j = np.std(qj_ov, ddof=1)

    if mu_i > 0 and mu_j > 0 and sd_i > 0 and sd_j > 0:
      cv_i = sd_i / mu_i
      cv_j = sd_j / mu_j

      # Ratio of smaller to larger (bounded in (0, 1])
      beta_mat[i, j] = min(mu_i, mu_j) / max(mu_i, mu_j)
      gamma_mat[i, j] = min(cv_i, cv_j) / max(cv_i, cv_j)

beta_pairs = beta_mat[triu_i, triu_j][valid_pair_mask]
gamma_pairs = gamma_mat[triu_i, triu_j][valid_pair_mask]

kge_prime_pairs = 1.0 - np.sqrt(
    (obs_valid - 1.0) ** 2
    + (beta_pairs - 1.0) ** 2
    + (gamma_pairs - 1.0) ** 2
)


def binned_stats(x, y, bin_edges, min_count=10):
  centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
  q25 = np.full_like(centers, np.nan)
  q50 = np.full_like(centers, np.nan)
  q75 = np.full_like(centers, np.nan)

  for k, (b0, b1) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
    in_b = (x >= b0) & (x < b1) & ~np.isnan(y)
    if np.sum(in_b) >= min_count:
      q25[k], q50[k], q75[k] = np.percentile(y[in_b], [25, 50, 75])
  return centers, q25, q50, q75


x_low = float(np.nanpercentile(obs_valid, 2))
bins = np.linspace(x_low-0.1, 1.1, 11)

fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.5), constrained_layout=True)
dot_size = 20

panels = [
    (
        beta_pairs,
        r"Bias Ratio $\beta = \min(\mu_i, \mu_j) / \max(\mu_i, \mu_j)$",
        r"1. Correlation ($r_{\mathrm{obs}}$) vs. Bias Ratio ($\beta$)",
    ),
    (
        gamma_pairs,
        r"Variability Ratio $\gamma = \min(\mathrm{CV}_i, \mathrm{CV}_j) / \max(\mathrm{CV}_i, \mathrm{CV}_j)$",
        r"2. Correlation ($r_{\mathrm{obs}}$) vs. Variability Ratio ($\gamma$)",
    ),
    (
        kge_prime_pairs,
        r"Symmetric Modified $\mathrm{KGE}'$",
        r"3. Correlation ($r_{\mathrm{obs}}$) vs. Modified $\mathrm{KGE}'$",
    ),
]

for ax, (y_vals, ylabel, title) in zip(axes, panels):
  ok = ~np.isnan(y_vals)
  unconn = ok & ~fc_valid
  conn = ok & fc_valid

  # Scatter points colored by Flow-Connected vs. Unconnected
  ax.scatter(
      obs_valid[unconn],
      y_vals[unconn],
      s=dot_size,
      alpha=0.6,
      color="steelblue",
      edgecolors="none",
      label="Unconnected",
  )
  ax.scatter(
      obs_valid[conn],
      y_vals[conn],
      s=dot_size,
      alpha=0.6,
      color="crimson",
      edgecolors="none",
      label="Flow-connected",
  )

  # Single combined binned median & IQR across all valid pairs
  c_all, q25_all, q50_all, q75_all = binned_stats(
      obs_valid[ok], y_vals[ok], bins
  )
  ax.fill_between(
      c_all,
      q25_all,
      q75_all,
      color="dimgray",
      alpha=0.5,
      zorder=4,
      label="IQR (25thâ75th)",
  )
  ax.plot(
      c_all,
      q50_all,
      color="black",
      lw=2.2,
      zorder=5,
      label="Binned median",
  )

  rho_spearman = pd.Series(obs_valid[ok]).corr(
      pd.Series(y_vals[ok]), method="spearman"
  )
  ax.text(
      0.05,
      0.95,
      f"Spearman Ï = {rho_spearman:.3f}",
      transform=ax.transAxes,
      fontsize=9.5,
      verticalalignment="top",
      bbox=dict(
          boxstyle="round,pad=0.3",
          facecolor="white",
          alpha=0.85,
          edgecolor="gray",
      ),
  )

  y_low = float(np.nanpercentile(y_vals[ok], 2))

  ax.set(
      title=title,
      xlabel=r"Observed Streamflow Correlation $r_{\mathrm{obs}}$",
      ylabel=ylabel,
      xlim=(x_low, 1.0),
      ylim=(y_low, 1.0),
  )
  ax.set_box_aspect(1)
  ax.grid(True, linestyle="--", alpha=0.4)
  ax.legend(loc="lower right", fontsize=8.5, markerscale=1.8)

plt.show()
