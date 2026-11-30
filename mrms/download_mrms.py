"""
Download MRMS CONUS fields from the NOAA AWS bucket and crop them to a box around the
ARM Bankhead National Forest (BNF) main site.

Source: https://noaa-mrms-pds.s3.amazonaws.com/CONUS/<product>/<YYYYMMDD>/ (public, no login).
Each file is a gzipped GRIB2 CONUS grid (3500 x 7000, 0.01 deg). The script downloads a file,
decodes it in memory with ecCodes, keeps only the box, and discards the original. Nothing
is written to disk except the cropped output.

Output: one netCDF per field per "storm day" D, covering D WINDOW_START_UTC to D+1 WINDOW_END_UTC:
    <out_dir>/<field>/<field>_<YYYYMMDD>.nc   with dims (time, lat, lon)
`time` is the valid time from each file name (not the target time), so a field's times are
irregular at the seconds level. Values are stored as MRMS gives them, including MRMS flag values
(e.g. -999, -99, -3, -1). Their meanings are per product and still need checking against the
MRMS product table before use; see the `mrms_flag_values` attribute.

Usage (aes606 env on wopr):
    python download_mrms.py --test-time 2025-07-15T21:00          # one time, every field
    python download_mrms.py --start 2025-05-01 --end 2025-09-30 --workers 8
"""

import argparse
import datetime as dt
import gzip
import os
import re
import sys
import time
from multiprocessing import Pool

import eccodes
import numpy as np
import requests
import xarray as xr

BUCKET = "https://noaa-mrms-pds.s3.amazonaws.com"

# ARM BNF main site (M1), from https://arm.gov/capabilities/observatories/bnf/locations/M1
BNF_LAT = 34.342481
BNF_LON = -87.338177
HALF_WIDTH_KM = 350.0  # box is +-350 km from BNF in north-south and east-west (hand-picked).
# Wide enough to see storms that form outside a smaller analysis radius and move in.

# Storm-day window. Starts before the 18 UTC BNF sounding so storms already under way at
# launch can be found and excluded. Ends 03 UTC the next day.
WINDOW_START_UTC = 16
WINDOW_END_UTC = 3

# field short name -> (MRMS product folder, sampling interval in minutes)
# Radar products are natively every 2 min. NLDN files are every minute but each is a
# 5-min average, so every 5 min covers the window without gaps. RQI is kept at every radar
# time step so each radar frame can be screened for coverage.
FIELDS = {
    "ref_m10c": ("Reflectivity_-10C_00.50", 2),
    "cref": ("MergedReflectivityQCComposite_00.50", 2),
    "echotop30": ("EchoTop_30_00.50", 2),
    "precipflag": ("PrecipFlag_00.00", 2),
    "nldn_cg": ("NLDN_CG_005min_AvgDensity_00.00", 5),
    "vii": ("VII_00.50", 2),
    "h50_above_0c": ("H50_Above_0C_00.50", 2),
    "rqi": ("RadarQualityIndex_00.00", 2),
}

DEFAULT_OUT = "/wopr1/users/eebbert/aes606/mrms"
FNAME_RE = re.compile(r"_(\d{8})-(\d{6})\.grib2\.gz$")


def box_bounds(lat0=BNF_LAT, lon0=BNF_LON, half_km=HALF_WIDTH_KM):
    """Lat/lon bounds of a box +-half_km from (lat0, lon0) (spherical Earth, R = 6371 km)."""
    dlat = np.degrees(half_km / 6371.0)
    dlon = dlat / np.cos(np.radians(lat0))
    return lat0 - dlat, lat0 + dlat, lon0 - dlon, lon0 + dlon


def http_get(url, tries=4, **kw):
    for i in range(tries):
        try:
            r = requests.get(url, timeout=60, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def list_files(product, date):
    """All (valid_time, key) for one product and UTC date folder, sorted by time."""
    out, token = [], None
    while True:
        params = {"list-type": "2", "prefix": f"CONUS/{product}/{date:%Y%m%d}/"}
        if token:
            params["continuation-token"] = token
        x = http_get(BUCKET + "/", params=params).text
        for key in re.findall(r"<Key>([^<]+)</Key>", x):
            m = FNAME_RE.search(key)
            if m:
                out.append((dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S"), key))
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            break
        token = m.group(1)
    return sorted(out)


def pick_files(available, targets, tol_s):
    """For each target time, the nearest available file within tol_s (each file used once)."""
    if not available:
        return [], list(targets)
    times = np.array([t.timestamp() for t, _ in available])
    picked, missing, used = [], [], set()
    for tg in targets:
        i = int(np.argmin(np.abs(times - tg.timestamp())))
        if abs(times[i] - tg.timestamp()) <= tol_s and i not in used:
            used.add(i)
            picked.append(available[i])
        else:
            missing.append(tg)
    return picked, missing


def read_cropped(key, bounds):
    """Download one gzipped GRIB2 file, decode with ecCodes, return (lat, lon, data) in the box."""
    raw = gzip.decompress(http_get(f"{BUCKET}/{key}").content)
    gid = eccodes.codes_new_from_message(raw)
    try:
        ni = eccodes.codes_get(gid, "Ni")
        nj = eccodes.codes_get(gid, "Nj")
        lat1 = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
        lon1 = eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
        dlat = eccodes.codes_get(gid, "jDirectionIncrementInDegrees")
        dlon = eccodes.codes_get(gid, "iDirectionIncrementInDegrees")
        vals = eccodes.codes_get_values(gid).reshape(nj, ni)
    finally:
        eccodes.codes_release(gid)
    # MRMS grids run north to south (rows) and west to east (columns), longitudes 0-360.
    lats = lat1 - dlat * np.arange(nj)
    lons = lon1 + dlon * np.arange(ni)
    lons = np.where(lons > 180, lons - 360, lons)
    lat_min, lat_max, lon_min, lon_max = bounds
    r = np.where((lats >= lat_min) & (lats <= lat_max))[0]
    c = np.where((lons >= lon_min) & (lons <= lon_max))[0]
    # astype() makes a copy, so the full CONUS array can be freed. Returning a plain slice would be
    # a view that keeps the whole ~200 MB grid alive for every time step.
    crop = vals[r[0]:r[-1] + 1, c[0]:c[-1] + 1].astype(np.float32)
    return lats[r], lons[c], crop


def target_times(day, step_min):
    t0 = dt.datetime.combine(day, dt.time(WINDOW_START_UTC))
    t1 = dt.datetime.combine(day + dt.timedelta(days=1), dt.time(WINDOW_END_UTC))
    n = int((t1 - t0).total_seconds() // (step_min * 60)) + 1
    return [t0 + dt.timedelta(minutes=step_min * i) for i in range(n)]


def build_dataset(field, product, picked, missing, bounds, step_min):
    lat = lon = None
    data, times, keys = [], [], []
    for t, key in picked:
        try:
            la, lo, v = read_cropped(key, bounds)
        except Exception as e:  # keep going; record the failure as a missing time
            print(f"  {field}: failed {key}: {e}", file=sys.stderr)
            missing.append(t)
            continue
        if lat is None:
            lat, lon = la, lo
        data.append(v)
        times.append(t)
        keys.append(key.split("/")[-1])
    if not data:
        return None
    ds = xr.Dataset(
        {field: (("time", "lat", "lon"), np.stack(data))},
        coords={"time": np.array(times, dtype="datetime64[s]"), "lat": lat, "lon": lon},
    )
    ds["source_file"] = ("time", np.array(keys, dtype=object))
    ds[field].attrs.update(
        mrms_product=product,
        mrms_flag_values="Values stored as in MRMS, including flags (e.g. -999, -99, -3, -1). "
                         "Check the MRMS product table for their meaning before use.",
    )
    ds.attrs.update(
        source=f"{BUCKET}/CONUS/{product}/",
        box="+-%.0f km around ARM BNF M1 (%.6f, %.6f)" % (HALF_WIDTH_KM, BNF_LAT, BNF_LON),
        sampling_minutes=step_min,
        missing_target_times=", ".join(f"{m:%Y-%m-%dT%H:%M}" for m in sorted(missing)) or "none",
        created_by="download_mrms.py",
    )
    return ds


def write(ds, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    enc = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars if ds[v].dtype != object}
    ds.to_netcdf(tmp, encoding=enc)
    os.replace(tmp, path)


def do_day(args):
    field, day, out_dir = args
    product, step = FIELDS[field]
    path = os.path.join(out_dir, field, f"{field}_{day:%Y%m%d}.nc")
    if os.path.exists(path):
        return f"{field} {day} exists"
    targets = target_times(day, step)
    avail = list_files(product, day) + list_files(product, day + dt.timedelta(days=1))
    picked, missing = pick_files(avail, targets, tol_s=min(step * 30, 90))
    ds = build_dataset(field, product, picked, missing, box_bounds(), step)
    if ds is None:
        return f"{field} {day} NO DATA"
    write(ds, path)
    return f"{field} {day} {ds.sizes['time']} times, {len(missing)} missing"


def run_test(test_time, out_dir, fields):
    """One time for each field (nearest file within 2.5 min), written to <out_dir>/test/."""
    t = dt.datetime.fromisoformat(test_time)
    for field in fields:
        product, step = FIELDS[field]
        avail = list_files(product, t.date())
        picked, missing = pick_files(avail, [t], tol_s=150)
        ds = build_dataset(field, product, picked, missing, box_bounds(), step)
        if ds is None:
            print(f"{field}: no file near {t}")
            continue
        path = os.path.join(out_dir, "test", f"{field}_{t:%Y%m%d_%H%M}.nc")
        write(ds, path)
        v = ds[field].values
        print(f"{field}: {ds.source_file.values[0]} -> {path} shape {v.shape} "
              f"min {np.nanmin(v):.2f} max {np.nanmax(v):.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", help="first storm day, YYYY-MM-DD")
    p.add_argument("--end", help="last storm day, YYYY-MM-DD")
    p.add_argument("--months", default="5,6,7,8,9", help="months to keep (default May-Sep)")
    p.add_argument("--fields", default=",".join(FIELDS), help="comma-separated field short names")
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--test-time", help="download one time for each field, e.g. 2025-07-15T21:00")
    a = p.parse_args()

    fields = [f.strip() for f in a.fields.split(",")]
    unknown = set(fields) - set(FIELDS)
    if unknown:
        p.error(f"unknown fields: {unknown}")

    if a.test_time:
        run_test(a.test_time, a.out_dir, fields)
        return
    if not (a.start and a.end):
        p.error("give --start and --end, or --test-time")

    months = {int(m) for m in a.months.split(",")}
    d0, d1 = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    days = [d0 + dt.timedelta(days=i) for i in range((d1 - d0).days + 1)]
    days = [d for d in days if d.month in months]
    tasks = [(f, d, a.out_dir) for d in days for f in fields]
    print(f"{len(days)} days x {len(fields)} fields = {len(tasks)} files, box {box_bounds()}")
    with Pool(a.workers) as pool:
        for msg in pool.imap_unordered(do_day, tasks):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
