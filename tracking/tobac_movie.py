"""
Make an MP4 of tobac features and cells for one storm day.

Uses the same placeholder settings as notebooks/tobac_one_day.ipynb (edit SETTINGS below to match whatever
you test there). Each frame shows the field, features (dots; larger = higher threshold), segmentation
outlines, each cell's recent track, cells starting this frame (green circle = initiation, red x = split
start), BNF and the R_KM ring.

Usage (aes606 env on wopr; both arguments are optional):
    python tobac_movie.py [YYYYMMDD] [out.mp4] [--workers 16]
Defaults: day 20250820, output /wopr1/users/eebbert/aes606/movies/tobac_<FIELD>_<day>.mp4.
Running it with no arguments (e.g. VS Code's Run button) also works.
"""

import argparse
import glob
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore")

DATA = "/wopr1/users/eebbert/aes606/mrms"
SONDE_DIR = "/wopr1/users/eebbert/aes606/sonde/bnfsondewnpnM1.b1"
BNF_LAT, BNF_LON = 34.342481, -87.338177
R_EARTH = 6371.0

# Placeholder settings, same as the notebook defaults
SETTINGS = dict(
    FIELD="cref", FLAG_FILL=0.0, DXY=1000.0, DT=120.0,
    THRESHOLDS=[30, 40, 50], N_MIN=10, SIGMA=1.0, POSITION="weighted_diff", MIN_DISTANCE=0,
    V_MAX=25.0, MEMORY=1, STUBS=3, METHOD="predict", ADAPTIVE_STEP=0.95, ADAPTIVE_STOP=0.2, SUBNETWORK=100,
    MS_DISTANCE=10000.0, SEG_THRESHOLD=30, R_KM=100.0, LAUNCH_TARGET="17:30:00",
)
ZOOM_KM = 250   # map half-width around BNF
TAIL = 15       # frames of track history drawn (~30 min)


def dist_km(lat, lon):
    p1, p2 = np.radians(BNF_LAT), np.radians(lat)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.asarray(lon) - BNF_LON) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


def run_tobac(day):
    import tobac
    import tobac.merge_split
    import trackpy
    trackpy.quiet()
    logging.getLogger("trackpy").setLevel(logging.WARNING)
    S = SETTINGS
    ds = xr.open_dataset(f"{DATA}/{S['FIELD']}/{S['FIELD']}_{day}.nc")
    raw = ds[S["FIELD"]].load()
    field = raw.where(raw > -90, S["FLAG_FILL"])
    feats = tobac.feature_detection_multithreshold(
        field, dxy=S["DXY"], threshold=S["THRESHOLDS"], n_min_threshold=S["N_MIN"], target="maximum",
        position_threshold=S["POSITION"], sigma_threshold=S["SIGMA"], min_distance=S["MIN_DISTANCE"])
    tracks = tobac.linking_trackpy(
        feats, field, dt=S["DT"], dxy=S["DXY"], v_max=S["V_MAX"], memory=S["MEMORY"], stubs=S["STUBS"],
        method_linking=S["METHOD"], adaptive_step=S["ADAPTIVE_STEP"], adaptive_stop=S["ADAPTIVE_STOP"],
        subnetwork_size=S["SUBNETWORK"])
    ms = tobac.merge_split.merge_split_MEST(tracks, dxy=S["DXY"], distance=S["MS_DISTANCE"])
    split = pd.Series(ms.cell_starts_with_split.values, index=ms.cell.values)
    mask, _ = tobac.segmentation_2D(tracks, field, dxy=S["DXY"], threshold=S["SEG_THRESHOLD"])
    linked = tracks[tracks.cell > 0]
    first = linked.sort_values("frame").groupby("cell").frame.first()
    starts = pd.DataFrame({"first_frame": first, "split": split.reindex(first.index).fillna(False).astype(bool)})

    day0 = pd.Timestamp(day)
    target = day0 + pd.Timedelta(S["LAUNCH_TARGET"])
    ls = [pd.Timestamp(os.path.basename(p).split(".")[2] + os.path.basename(p).split(".")[3])
          for p in glob.glob(f"{SONDE_DIR}/bnfsondewnpnM1.b1.{day}.*")]
    ls = [t for t in ls if abs(t - target) <= pd.Timedelta(hours=1.5)]
    launch = min(ls, key=lambda t: abs(t - target)) if ls else target
    return ds, raw, tracks, linked, starts, (mask.values > 0), launch


def render(args):
    (i, outdir, lon, lat, frame_val, tracks_i, recent, new_init, new_split, segmask, t, launch, n_active,
     n_init_cum) = args
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    S = SETTINGS
    pc = ccrs.PlateCarree()
    proj = ccrs.LambertConformal(central_longitude=BNF_LON, central_latitude=BNF_LAT)
    fig = plt.figure(figsize=(10, 8.6), dpi=100)
    ax = plt.axes(projection=proj)
    d = np.degrees(ZOOM_KM / R_EARTH)
    dl = d / np.cos(np.radians(BNF_LAT))
    ax.set_extent([BNF_LON - dl, BNF_LON + dl, BNF_LAT - d, BNF_LAT + d], crs=pc)
    ax.add_feature(cfeature.STATES.with_scale("10m"), linewidth=0.7)
    th = np.linspace(0, 2 * np.pi, 180)
    r = np.degrees(S["R_KM"] / R_EARTH)
    ax.plot(BNF_LON + r * np.sin(th) / np.cos(np.radians(BNF_LAT)), BNF_LAT + r * np.cos(th), "k--", lw=1, transform=pc)
    m = ax.pcolormesh(lon, lat, frame_val, cmap="turbo", vmin=0, vmax=70, transform=pc, shading="nearest")
    ax.contour(lon, lat, segmask.astype(float), levels=[0.5], colors="k", linewidths=0.5, transform=pc)
    sizes = {v: 10 + 25 * k for k, v in enumerate(S["THRESHOLDS"])}
    ax.scatter(tracks_i.lon, tracks_i.lat, s=tracks_i.threshold_value.map(sizes), c="k", transform=pc, zorder=4)
    for _, dd in recent.groupby("cell"):
        ax.plot(dd.lon, dd.lat, "-", color="w", lw=4, transform=pc, zorder=3)
        ax.plot(dd.lon, dd.lat, "-", color="m", lw=2, transform=pc, zorder=3.5)
    if len(new_init):
        ax.scatter(new_init.lon, new_init.lat, s=180, facecolor="none", edgecolor="lime", lw=2.2, transform=pc, zorder=6)
    if len(new_split):
        ax.scatter(new_split.lon, new_split.lat, s=80, marker="x", c="r", lw=2, transform=pc, zorder=6)
    ax.plot(BNF_LON, BNF_LAT, "*", ms=14, mfc="w", mec="k", transform=pc, zorder=7)
    plt.colorbar(m, ax=ax, shrink=0.75, label=f"{S['FIELD']} (dBZ)")
    status = "before launch" if t <= launch else "after launch"
    ax.set_title(f"{S['FIELD']}  {str(t)[:16]} UTC   (sonde launch {launch:%H:%M}, {status})\n"
                 f"active cells in view: {n_active}   initiations within {S['R_KM']:.0f} km after launch so far: "
                 f"{n_init_cum}", fontsize=10)
    fig.text(0.5, 0.02, "black dots: features (bigger = higher threshold)   magenta: track over the last ~30 min   "
             "green circle: new cell   red x: new cell from a split   black outline: segmented area",
             ha="center", fontsize=8)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.05, top=0.92)
    fig.savefig(os.path.join(outdir, f"f{i:04d}.png"))
    plt.close(fig)
    return i


def main():
    p = argparse.ArgumentParser()
    p.add_argument("day", nargs="?", default="20250820")
    p.add_argument("out_mp4", nargs="?", default=None)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--fps", type=int, default=8)
    a = p.parse_args()
    S = SETTINGS
    if a.out_mp4 is None:
        a.out_mp4 = f"/wopr1/users/eebbert/aes606/movies/tobac_{S['FIELD']}_{a.day}.mp4"
    print(f"day {a.day}, field {S['FIELD']}, output {a.out_mp4}", flush=True)

    ds, raw, tracks, linked, starts, segmask, launch = run_tobac(a.day)
    print(f"{len(tracks)} features, {linked.cell.nunique()} cells, launch {launch}")

    # crop to the movie extent to keep the per-frame payload small
    d = np.degrees((ZOOM_KM + 20) / R_EARTH)
    dl = d / np.cos(np.radians(BNF_LAT))
    la = (ds.lat.values >= BNF_LAT - d) & (ds.lat.values <= BNF_LAT + d)
    lo = (ds.lon.values >= BNF_LON - dl) & (ds.lon.values <= BNF_LON + dl)
    lat, lon = ds.lat.values[la], ds.lon.values[lo]
    vals = raw.values[:, la][:, :, lo]
    vals = np.where(vals > -90, vals, np.nan)
    seg = segmask[:, la][:, :, lo]

    dv = np.degrees(ZOOM_KM / R_EARTH)
    dlv = dv / np.cos(np.radians(BNF_LAT))

    def in_view(df):
        return df[(df.lat >= BNF_LAT - dv) & (df.lat <= BNF_LAT + dv) & (df.lon >= BNF_LON - dlv) & (df.lon <= BNF_LON + dlv)]

    firsts = linked.merge(starts, left_on="cell", right_index=True)
    firsts = firsts[firsts.frame == firsts.first_frame]
    near = dist_km(firsts.lat.values, firsts.lon.values) <= S["R_KM"]
    counted = firsts[near & ~firsts.split & (firsts.time > launch)]
    jobs = []
    tmp = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(a.out_mp4)))
    times = pd.to_datetime(ds.time.values)
    for i in range(len(times)):
        now = in_view(tracks[tracks.frame == i])
        recent = in_view(linked[(linked.frame <= i) & (linked.frame > i - TAIL) & linked.cell.isin(now.cell)])
        new = in_view(firsts[firsts.frame == i])
        jobs.append((i, tmp, lon, lat, vals[i], now, recent, new[~new.split], new[new.split], seg[i], times[i],
                     launch, now[now.cell > 0].cell.nunique(), int((counted.frame <= i).sum())))
    with Pool(a.workers) as pool:
        for _ in pool.imap_unordered(render, jobs):
            pass
    os.makedirs(os.path.dirname(os.path.abspath(a.out_mp4)), exist_ok=True)
    ffmpeg = os.path.join(sys.prefix, "bin", "ffmpeg")
    ffmpeg = ffmpeg if os.path.exists(ffmpeg) else "ffmpeg"
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", os.path.join(tmp, "f%04d.png"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                    a.out_mp4], check=True)
    shutil.rmtree(tmp)
    print("wrote", a.out_mp4)


if __name__ == "__main__":
    main()
