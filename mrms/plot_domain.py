"""
Map the cropped MRMS test files (from download_mrms.py --test-time) to check the domain.

Usage (aes606 env on wopr):
    python plot_domain.py /wopr1/users/eebbert/aes606/mrms/test 20250715_2100 out.png
"""

import glob
import os
import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.patches import Rectangle

from download_mrms import BNF_LAT, BNF_LON, FIELDS, HALF_WIDTH_KM, box_bounds

# field -> (colormap, vmin, vmax, label). Values below `floor` are MRMS flags and are masked.
STYLE = {
    "cref": ("turbo", 0, 70, "Composite reflectivity (dBZ)", -90),
    "ref_m10c": ("turbo", 0, 70, "Reflectivity at -10 °C (dBZ)", -90),
    "echotop30": ("viridis", 0, 16, "30 dBZ echo top (km)", -90),
    "vii": ("magma_r", 0, 20, "VII (kg m$^{-2}$)", -90),
    "h50_above_0c": ("plasma", 0, 10, "50 dBZ height above 0 °C (km)", -90),
    "nldn_cg": ("Reds", 0, 1, "NLDN CG density, 5-min avg", -0.5),
    "precipflag": ("tab10", -0.5, 9.5, "PrecipFlag (raw codes)", -2),
    "rqi": ("Greys_r", 0, 1, "Radar quality index", -2),
}
RINGS_KM = (100, 200, 300)
ORDER = ["cref", "ref_m10c", "echotop30", "vii", "h50_above_0c", "nldn_cg", "precipflag", "rqi"]


def km_ring(lat0, lon0, r_km, n=180):
    th = np.linspace(0, 2 * np.pi, n)
    dlat = np.degrees(r_km / 6371.0) * np.cos(th)
    dlon = np.degrees(r_km / 6371.0) * np.sin(th) / np.cos(np.radians(lat0))
    return lon0 + dlon, lat0 + dlat


def decorate(ax, extent):
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.STATES.with_scale("10m"), linewidth=0.7, edgecolor="k")
    ax.add_feature(cfeature.RIVERS.with_scale("10m"), linewidth=0.4, edgecolor="tab:blue", alpha=0.5)
    for r in RINGS_KM:
        x, y = km_ring(BNF_LAT, BNF_LON, r)
        ax.plot(x, y, "k--", lw=0.6, transform=ccrs.PlateCarree())
    ax.plot(BNF_LON, BNF_LAT, marker="*", ms=12, mfc="w", mec="k", transform=ccrs.PlateCarree())


def main(test_dir, stamp, out_png):
    lat0, lat1, lon0, lon1 = box_bounds()
    fig = plt.figure(figsize=(18, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 5)
    proj = ccrs.LambertConformal(central_longitude=BNF_LON, central_latitude=BNF_LAT)

    # Locator: the box in regional context
    ax = fig.add_subplot(gs[:, 0], projection=proj)
    ax.set_extent([-95, -80, 28, 40], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.6)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.6)
    ax.add_patch(Rectangle((lon0, lat0), lon1 - lon0, lat1 - lat0, fill=False, ec="r", lw=2,
                           transform=ccrs.PlateCarree()))
    ax.plot(BNF_LON, BNF_LAT, marker="*", ms=12, mfc="w", mec="k", transform=ccrs.PlateCarree())
    ax.set_title(f"Domain: ±{HALF_WIDTH_KM:.0f} km around BNF M1")

    pad = 0.05
    extent = [lon0 - pad, lon1 + pad, lat0 - pad, lat1 + pad]
    slots = [(r, c) for r in range(2) for c in range(1, 5)]
    for (r, c), field in zip(slots, ORDER):
        files = glob.glob(os.path.join(test_dir, f"{field}_{stamp}.nc"))
        ax = fig.add_subplot(gs[r, c], projection=proj)
        decorate(ax, extent)
        if not files:
            ax.set_title(f"{field}: no file")
            continue
        ds = xr.open_dataset(files[0])
        cmap, vmin, vmax, label, floor = STYLE[field]
        v = ds[field].isel(time=0)
        v = v.where(v > floor)
        if field == "nldn_cg":
            v = v.where(v > 0)
        m = ax.pcolormesh(ds.lon, ds.lat, v, cmap=cmap, vmin=vmin, vmax=vmax,
                          transform=ccrs.PlateCarree(), shading="nearest")
        fig.colorbar(m, ax=ax, shrink=0.75, label=label)
        t = str(ds.time.values[0])[:19].replace("T", " ")
        ax.set_title(f"{field}\n{t} UTC", fontsize=10)
    fig.suptitle("MRMS test crop around ARM BNF (dashed rings: 100/200/300 km; flags masked)", fontsize=14)
    fig.savefig(out_png, dpi=110)
    print("wrote", out_png)


if __name__ == "__main__":
    main(*sys.argv[1:4])
