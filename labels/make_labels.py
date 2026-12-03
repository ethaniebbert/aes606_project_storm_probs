"""
Storm and lightning labels for the AES 606 storm-probability project (analysis plan sections 1-4 in
notes/handoff.md, fixed before this was run).

    python make_labels.py          # ~10 min with 8 workers

Step 1, one pass over MRMS (per 2-min / 5-min frame, written to OUT_DIR):
  frame_ref_m10c.csv  d_obj_km = distance from BNF M1 to the nearest pixel of any STORM OBJECT:
                      a 4-connected region of Reflectivity at -10 C >= 35 dBZ with >= 7 pixels
                      (~7 km^2, a circle 3 km across). MRMS special values (-99 "missing" = no echo,
                      -999 no coverage) are all < 35, so they can never count as storm.
                      nocov_300 = number of -999 (no coverage) pixels within 300 km.
  frame_nldn.csv      d_ltg_km = distance to the nearest pixel with NLDN CG density > 0
                      (-1 = no flashes, -3 = no coverage, per the NSSL v12.2 table).

Step 2, labels per day (labels_18utc.csv), for the 297 days in predictors_18utc.csv:
  contaminated        a storm object within 25 km at any frame from launch - 60 min to launch + 40 min
                      (these days are skipped in the analysis; kept in the file with the flag)
  conv_r{R}_w{H}      1 if a storm object comes within R km at any frame in [launch, launch + H h]
  ltg_r{R}_w{H}       1 if NLDN CG density > 0 within R km at any 5-min frame in the window;
                      only defined on days with conv = 1 (NaN otherwise)
  R = 25, 50, 100, 150, 200, 300 km; H = 4, 6 (main), 9.5 h. The 9.5 h window ends at the end of the
  MRMS data (03 UTC) when the launch was after 17:30; w_end_9.5 records the actual end.
  QC columns: radar / NLDN frames in the 6 h window, missing target times in it (file attrs), and the
  largest number of no-coverage pixels within 300 km in it.
"""
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage

MRMS = "/wopr1/users/eebbert/aes606/mrms"
PRED = "/wopr1/users/eebbert/aes606/sonde/predictors_18utc.csv"
OUT_DIR = "/wopr1/users/eebbert/aes606/labels"

LAT0, LON0 = 34.342481, -87.338177       # ARM BNF M1
THRESH_DBZ = 35.0
MIN_PIXELS = 7
CONTAM_KM = 25.0
CONTAM_BEFORE = pd.Timedelta(minutes=60)
CONTAM_AFTER = pd.Timedelta(minutes=40)
RADII = [25, 50, 100, 150, 200, 300]
WINDOWS_H = [4, 6, 9.5]
MAIN_WINDOW_H = 6
FOUR_CONN = ndimage.generate_binary_structure(2, 1)


def distance_grid(lat, lon):
    """Great-circle distance (km) from BNF M1 to every grid point."""
    la, lo = np.meshgrid(np.radians(lat), np.radians(lon), indexing="ij")
    p0, l0 = np.radians(LAT0), np.radians(LON0)
    a = np.sin((la - p0) / 2) ** 2 + np.cos(p0) * np.cos(la) * np.sin((lo - l0) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def missing_times(attr):
    if attr is None or str(attr).strip().lower() in ("", "none"):
        return []
    parts = str(attr).replace(",", " ").split()
    return list(pd.to_datetime(parts, errors="coerce").dropna())


def radar_frames(day):
    path = f"{MRMS}/ref_m10c/ref_m10c_{day:%Y%m%d}.nc"
    with xr.open_dataset(path) as d:
        dist = distance_grid(d.lat.values, d.lon.values)
        within300 = dist <= 300
        miss = missing_times(d.attrs.get("missing_target_times"))
        allv = d.ref_m10c.values          # load once: per-frame reads re-decompress 83-frame chunks
        rows = []
        for k, t in enumerate(d.time.values):
            v = allv[k]
            lab, n = ndimage.label(v >= THRESH_DBZ, structure=FOUR_CONN)
            d_obj = np.inf
            if n:
                sizes = np.bincount(lab.ravel())
                keep = sizes >= MIN_PIXELS
                keep[0] = False
                if keep.any():
                    d_obj = float(dist[keep[lab]].min())
            rows.append({"day": day, "time": t, "d_obj_km": d_obj,
                         "nocov_300": int(np.count_nonzero(v[within300] == -999))})
    return pd.DataFrame(rows), miss


def nldn_frames(day):
    path = f"{MRMS}/nldn_cg/nldn_cg_{day:%Y%m%d}.nc"
    with xr.open_dataset(path) as d:
        dist = distance_grid(d.lat.values, d.lon.values)
        allv = d["nldn_cg"].values
        miss = missing_times(d.attrs.get("missing_target_times"))
        rows = []
        for k, t in enumerate(d.time.values):
            v = allv[k]
            hit = v > 0
            rows.append({"day": day, "time": t, "d_ltg_km": float(dist[hit].min()) if hit.any() else np.inf,
                         "nocov_any": int(np.count_nonzero(v == -3))})
    return pd.DataFrame(rows), miss


def one_day(item):
    day, launch = item
    rf, rmiss = radar_frames(day)
    nf, nmiss = nldn_frames(day)
    rf["t"] = pd.to_datetime(rf.time)
    nf["t"] = pd.to_datetime(nf.time)
    data_end = pd.Timestamp(day) + pd.Timedelta(hours=27)          # 03 UTC D+1

    row = {"day": day, "launch": launch}
    c = rf[(rf.t >= launch - CONTAM_BEFORE) & (rf.t <= launch + CONTAM_AFTER)]
    row["contaminated"] = int((c.d_obj_km <= CONTAM_KM).any())
    row["contam_frames"] = len(c)
    for H in WINDOWS_H:
        end = min(launch + pd.Timedelta(hours=H), data_end)
        tag = f"w{H:g}"
        if H == 9.5:
            row["w_end_9.5"] = end
        w = rf[(rf.t >= launch) & (rf.t <= end)]
        wl = nf[(nf.t >= launch) & (nf.t <= end)]
        for R in RADII:
            conv = int((w.d_obj_km <= R).any())
            row[f"conv_r{R}_{tag}"] = conv
            row[f"ltg_r{R}_{tag}"] = int((wl.d_ltg_km <= R).any()) if conv else np.nan
        if H == MAIN_WINDOW_H:
            row["radar_frames_w6"] = len(w)
            row["radar_missing_w6"] = sum(launch <= m <= end for m in rmiss)
            row["nocov300_max_w6"] = int(w.nocov_300.max()) if len(w) else -1
            row["nldn_frames_w6"] = len(wl)
            row["nldn_missing_w6"] = sum(launch <= m <= end for m in nmiss)
    return row, rf.drop(columns="t"), nf.drop(columns="t")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pred = pd.read_csv(PRED, index_col=0, parse_dates=["day", "launch"])
    items = list(zip(pred.index, pred.launch))
    with Pool(8) as pool:
        out = pool.map(one_day, items)
    labels = pd.DataFrame([o[0] for o in out]).set_index("day").sort_index()
    pd.concat([o[1] for o in out]).to_csv(f"{OUT_DIR}/frame_ref_m10c.csv", index=False)
    pd.concat([o[2] for o in out]).to_csv(f"{OUT_DIR}/frame_nldn.csv", index=False)
    labels.to_csv(f"{OUT_DIR}/labels_18utc.csv")

    kept = labels[labels.contaminated == 0]
    print(f"{len(labels)} days; contaminated (storm within {CONTAM_KM:g} km, launch -60/+40 min): "
          f"{labels.contaminated.sum()}; kept: {len(kept)}")
    print("\nConvection yes / no (kept days):")
    print(" R km | " + " | ".join(f"{H:g} h" for H in WINDOWS_H))
    for R in RADII:
        cells = []
        for H in WINDOWS_H:
            y = int(kept[f"conv_r{R}_w{H:g}"].sum())
            cells.append(f"{y:3d}/{len(kept) - y:3d}")
        print(f"{R:5d} | " + " | ".join(cells))
    print("\nCG lightning yes / no, on convection days (kept days):")
    for R in RADII:
        cells = []
        for H in WINDOWS_H:
            col = kept[f"ltg_r{R}_w{H:g}"].dropna()
            cells.append(f"{int(col.sum()):3d}/{int((col == 0).sum()):3d}")
        print(f"{R:5d} | " + " | ".join(cells))
    print("\nQC, 6 h window: radar frames min", labels.radar_frames_w6.min(),
          "| days with missing radar frames", (labels.radar_missing_w6 > 0).sum(),
          "| days with no-coverage pixels within 300 km", (labels.nocov300_max_w6 > 0).sum(),
          "| days with missing NLDN frames", (labels.nldn_missing_w6 > 0).sum(),
          labels.index[labels.nldn_missing_w6 > 0].strftime("%Y-%m-%d").tolist())
    print(f"\nwrote {OUT_DIR}/labels_18utc.csv, frame_ref_m10c.csv, frame_nldn.csv")


if __name__ == "__main__":
    main()
