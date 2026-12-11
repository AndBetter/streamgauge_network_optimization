'''
Download EMO1 precipitation data and make animated gif over an AOI
'''

from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlretrieve

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
import rioxarray  # Enables the .rio accessor on xarray objects
import xarray as xr

# --- CONFIGURATION ---
DOWNLOAD_EMO = False
EMO_DATA_URL = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/CEMS-EFAS/meteorological_forcings/EMO-1arcmin/pr/"
YEARS        = list(range(2020, 2025))  # 2020 through 2024

EMO_DIR         = Path(r"/home/bettand/Desktop/SCRATCH_bettand/streamflow_correlation/data/EMO1_rainfall/original")
EMO_ALIGNED_DIR = Path(r"/home/bettand/Desktop/SCRATCH_bettand/streamflow_correlation/data/EMO1_rainfall/aligned")
MERGED_NC_FILE  = EMO_ALIGNED_DIR / f"EMO-1arcmin-pr_{YEARS[0]}_{YEARS[-1]}_aligned.nc"
DTM_TIFF        = Path(r"/home/bettand/Desktop/SCRATCH_bettand/streamflow_correlation/results/Neckar_dtm_resampled.tif")

# --- ANIMATED GIF CONFIGURATION ---
MAKE_GIF   = True
GIF_YEAR   = 2020
START_DATE = "2024-06-01"
END_DATE   = "2024-12-31"
OUTPUT_GIF = EMO_ALIGNED_DIR.parent / f"Neckar_rainfall_{START_DATE}-{END_DATE}.gif"
FPS        = 2  # Frames per second
# ---------------------


def download_years(years: list[int], target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)

    for year in years:
        filename = f"EMO-1arcmin-pr_{year}.nc"
        url = f"{EMO_DATA_URL}{filename}"
        dest = target_dir / filename

        if dest.exists() and dest.stat().st_size > 0:
            print(f"[SKIP] {filename} already exists.")
            continue

        print(f"[DOWNLOADING] {filename} (~340 MB)...")
        try:
            urlretrieve(url, dest)
            print(f"[DONE] Saved to {dest}")
        except (HTTPError, URLError) as e:
            print(f"[ERROR] Failed to download {filename}: {e}")
            if dest.exists():
                dest.unlink()  # Remove partial file on failure




def align_all_to_dtm(input_dir: Path, output_dir: Path, dtm_path: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load target DTM GeoTIFF once
    dtm = rioxarray.open_rasterio(dtm_path)
    minx, miny, maxx, maxy = dtm.rio.bounds()

    # Reproject DTM bounds to WGS84 with a small ~5 km (0.05 deg) buffer so edge pixels don't become NaN
    lon_min, lat_min, lon_max, lat_max = transform_bounds(
        dtm.rio.crs, "EPSG:4326", minx, miny, maxx, maxy
    )
    pad = 0.05
    lon_min, lat_min, lon_max, lat_max = (
        lon_min - pad,
        lat_min - pad,
        lon_max + pad,
        lat_max + pad,
    )

    print(f"Target DTM CRS: {dtm.rio.crs}")
    print(f"Target DTM Shape (y, x): {dtm.shape[-2:]}")
    print(f"WGS84 Clip Box (padded): LAT [{lat_min:.4f}, {lat_max:.4f}], LON [{lon_min:.4f}, {lon_max:.4f}]")

    # 2. Loop over all .nc files in EMO_DIR
    nc_files = sorted(input_dir.glob("*.nc"))
    if not nc_files:
        print(f"[WARNING] No .nc files found in {input_dir}")
        return

    for nc_file in nc_files:
        out_file = output_dir / nc_file.name
        if out_file.exists() and out_file.stat().st_size > 0:
            print(f"[SKIP] {out_file.name} already aligned.")
            continue

        print(f"[ALIGNING] {nc_file.name} -> {out_file.name}...")
        with xr.open_dataset(nc_file) as ds:
            pr = ds["pr"]

            # Assign spatial dimensions & WGS84 CRS
            pr = pr.rio.set_spatial_dims(x_dim="lon", y_dim="lat")
            if pr.rio.crs is None:
                pr = pr.rio.write_crs("EPSG:4326")

            # Crop to buffered WGS84 bounding box first for speed
            pr_clipped = pr.rio.clip_box(
                minx=lon_min,
                miny=lat_min,
                maxx=lon_max,
                maxy=lat_max,
                crs="EPSG:4326",
                allow_one_dimensional_raster=True,
            )

            # Reproject & resample onto the exact DTM grid
            pr_matched = pr_clipped.rio.reproject_match(
                dtm,
                resampling=Resampling.bilinear,
            )

            # Keep variable name 'pr' clean in output NetCDF
            pr_matched.name = "pr"
            pr_matched.to_netcdf(out_file)

        print(f"[DONE] Saved {out_file}")


def merge_aligned_files(aligned_dir: Path, merged_out: Path) -> None:
    # Match only individual yearly aligned files (exclude any existing merged file)
    yearly_files = sorted(
        f for f in aligned_dir.glob("EMO-1arcmin-pr_????.nc") if f != merged_out
    )
    if not yearly_files:
        print(f"[WARNING] No yearly aligned files found in {aligned_dir} to merge.")
        return

    print(f"[MERGING] Concatenating {len(yearly_files)} files into {merged_out.name}...")
    with xr.open_mfdataset(
        yearly_files,
        combine="by_coords",
        data_vars="minimal",
        coords="minimal",
        compat="override",
    ) as ds_merged:
        ds_merged = ds_merged.sortby("time")
        ds_merged.to_netcdf(merged_out)

    print(f"[DONE] Merged dataset saved to {merged_out}")


def create_rainfall_gif(aligned_nc: Path, output_gif: Path, start_date: str, end_date: str, fps: int) -> None:
    if not aligned_nc.exists():
        print(f"[WARNING] Cannot create GIF; {aligned_nc} not found.")
        return

    print(f"[GIF] Generating animation from {aligned_nc.name} ({start_date} to {end_date})...")
    with xr.open_dataset(aligned_nc) as ds:
        pr = ds["pr"].sel(time=slice(start_date, end_date)).load()

    fig, ax = plt.subplots(figsize=(7, 6))
    vmax = float(np.nanpercentile(pr.values, 99))

    im = pr.isel(time=0).plot(
        ax=ax,
        cmap="YlGnBu",
        vmin=0,
        vmax=vmax,
        cbar_kwargs={"label": "Precipitation (mm/day)"},
    )
    title = ax.set_title("")

    def update(frame_idx: int):
        data_slice = pr.isel(time=frame_idx)
        im.set_array(data_slice.values.ravel())
        date_str = str(data_slice.time.values)[:10]
        title.set_text(f"Neckar Daily Rainfall â {date_str}")
        return [im, title]

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=len(pr.time),
        interval=1000 // fps,
        blit=False,
    )

    anim.save(output_gif, writer="pillow", fps=fps, dpi=120)
    plt.close(fig)
    print(f"[DONE] Saved GIF to {output_gif}")


if __name__ == "__main__":
    if DOWNLOAD_EMO:
        download_years(YEARS, EMO_DIR)

    align_all_to_dtm(EMO_DIR, EMO_ALIGNED_DIR, DTM_TIFF)
    merge_aligned_files(EMO_ALIGNED_DIR, MERGED_NC_FILE)
    
    
    if MAKE_GIF:
        create_rainfall_gif(MERGED_NC_FILE, OUTPUT_GIF, START_DATE, END_DATE, FPS)

