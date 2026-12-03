"""
Read ARM BNF radiosondes (datastream bnfsondewnpnM1.b1) for the AES 606 storm-probability project.

Import it:
    from read_sondes import inventory, daily_launches, read_profile, metpy_profile
    inv = inventory()
    days = daily_launches(inv)                       # one row per storm day, ~18 and ~12 UTC launch
    prof = read_profile(days.loc["2025-08-20", "path_18"])
    p, T, Td, u, v, z = metpy_profile(prof)          # pint quantities for MetPy

Or run it to write the launch table and check that every ~18 UTC file reads and cleans:
    python read_sondes.py                 # table + read check
    python read_sondes.py --no-check      # table only

Same logic as notebooks/explore_bnf_sondes.ipynb (launch picking and clean_profile).

Hand-made choices (report them):
  - launch picked nearest 17:30 UTC (and 11:30 UTC) within +/-1.5 h
  - samples dropped if any QC bit is set on pres/tdry/dp/u_wind/v_wind, including bit 4
    ("Indeterminate": jump > valid_delta), not only the "Bad" bits 1-3
  - only samples with pressure strictly below every earlier sample are kept (MetPy needs decreasing p)
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import xarray as xr

SONDE_DIR = "/wopr1/users/eebbert/aes606/sonde/bnfsondewnpnM1.b1"
OUT_DIR = "/wopr1/users/eebbert/aes606/sonde"

# Storm days: May-Sep 2025 and 2026, matching the MRMS download (306 days).
YEARS = (2025, 2026)
MONTHS = ("05-01", "09-30")

TARGET_18 = "17:30:00"      # usual time of the "18 UTC" launch
TARGET_12 = "11:30:00"
HALF_WINDOW_H = 1.5

QC_VARS = ["pres", "tdry", "dp", "u_wind", "v_wind"]


def storm_days(years=YEARS):
    return pd.DatetimeIndex([d for y in years for d in pd.date_range(f"{y}-{MONTHS[0]}", f"{y}-{MONTHS[1]}")])


def inventory(sonde_dir=SONDE_DIR):
    """All sonde files, indexed by launch time (UTC) taken from the file name."""
    files = sorted(glob.glob(os.path.join(sonde_dir, "bnfsondewnpnM1.b1.*")))
    if not files:
        raise FileNotFoundError(f"no sonde files in {sonde_dir}")
    inv = pd.DataFrame({"path": files})
    parts = inv.path.map(os.path.basename).str.split(".")
    inv["launch"] = pd.to_datetime(parts.str[2] + parts.str[3], format="%Y%m%d%H%M%S")
    return inv.set_index("launch").sort_index()


def pick_launch(inv, day, target_hhmm, half_window_h=HALF_WINDOW_H):
    """Launch nearest day + target_hhmm within +/- half_window_h. Returns (time, path) or (NaT, None)."""
    target = pd.Timestamp(day) + pd.Timedelta(target_hhmm)
    win = pd.Timedelta(hours=half_window_h)
    cand = inv[(inv.index >= target - win) & (inv.index <= target + win)]
    if cand.empty:
        return pd.NaT, None
    i = np.argmin(np.abs((cand.index - target).total_seconds()))
    return cand.index[i], cand.path.iloc[i]


def daily_launches(inv, days=None):
    """One row per storm day: the ~18 UTC and ~12 UTC launch times and paths (NaT/None if none)."""
    days = storm_days() if days is None else days
    rows = []
    for d in days:
        t18, p18 = pick_launch(inv, d, TARGET_18)
        t12, p12 = pick_launch(inv, d, TARGET_12)
        rows.append({"day": d, "launch_18": t18, "path_18": p18, "launch_12": t12, "path_12": p12})
    return pd.DataFrame(rows).set_index("day")


def read_profile(path):
    """
    Read one sonde file and return a cleaned profile as a DataFrame with columns
    p (hPa), T, Td (degC), rh (%), u, v (m/s), z (m MSL), t (UTC time of each sample).
    Metadata is in df.attrs: launch, path, n_raw, n_kept.
    """
    with xr.open_dataset(path) as d:
        ok = np.ones(d.sizes["time"], bool)
        for v in QC_VARS:
            ok &= (d[f"qc_{v}"].values == 0) & np.isfinite(d[v].values)
        df = pd.DataFrame({
            "p": d.pres.values, "T": d.tdry.values, "Td": d.dp.values, "rh": d.rh.values,
            "u": d.u_wind.values, "v": d.v_wind.values, "z": d.alt.values, "t": d.time.values,
        })
        n_raw = d.sizes["time"]
    df = df[ok]
    # keep only samples with pressure strictly below all earlier samples
    keep = df.p.values < np.minimum.accumulate(np.r_[np.inf, df.p.values[:-1]])
    df = df[keep].reset_index(drop=True)
    name = os.path.basename(path).split(".")
    df.attrs = {
        "launch": pd.to_datetime(name[2] + name[3], format="%Y%m%d%H%M%S"),
        "path": path, "n_raw": n_raw, "n_kept": len(df),
    }
    return df


def metpy_profile(df):
    """Columns of a read_profile() DataFrame as pint quantities: p, T, Td, u, v, z."""
    from metpy.units import units
    return (df.p.values * units.hPa, df["T"].values * units.degC, df.Td.values * units.degC,
            df.u.values * units("m/s"), df.v.values * units("m/s"), df.z.values * units.m)


def check_all(days, col="path_18"):
    """Read every file in days[col]; return one row per day with what cleaning kept."""
    rows = []
    for day, path in days[col].dropna().items():
        try:
            df = read_profile(path)
            rows.append({"day": day, "n_raw": df.attrs["n_raw"], "n_kept": df.attrs["n_kept"],
                         "p_sfc": df.p.iloc[0], "p_top": df.p.iloc[-1],
                         "z_top_km": df.z.iloc[-1] / 1000, "error": ""})
        except Exception as e:  # report and keep going
            rows.append({"day": day, "error": f"{type(e).__name__}: {e}"})
    return pd.DataFrame(rows).set_index("day")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "launches.csv"), help="launch table (CSV)")
    ap.add_argument("--no-check", action="store_true", help="skip reading every ~18 UTC file")
    a = ap.parse_args()

    inv = inventory()
    days = daily_launches(inv)
    days.to_csv(a.out)
    n18, n12 = days.launch_18.notna().sum(), days.launch_12.notna().sum()
    print(f"{len(inv)} files; {len(days)} storm days; ~18 UTC: {n18}, ~12 UTC: {n12}, "
          f"both: {(days.launch_18.notna() & days.launch_12.notna()).sum()}")
    print("no ~18 UTC launch:", ", ".join(days.index[days.launch_18.isna()].strftime("%Y-%m-%d")))
    print(f"wrote {a.out}")

    if a.no_check:
        return
    chk = check_all(days)
    bad = chk[chk.error != ""]
    good = chk[chk.error == ""]
    frac = 100 * (1 - good.n_kept / good.n_raw)
    print(f"\nread {len(chk)} ~18 UTC files: {len(good)} ok, {len(bad)} failed")
    print(f"samples removed by cleaning: median {frac.median():.1f}%, max {frac.max():.1f}% "
          f"({frac.idxmax():%Y-%m-%d})")
    print(f"top of cleaned profile: median {good.p_top.median():.0f} hPa; "
          f"{(good.p_top > 300).sum()} above 300 hPa "
          f"({', '.join(good.index[good.p_top > 300].strftime('%Y-%m-%d'))})")
    print(f"surface pressure: {good.p_sfc.min():.1f} to {good.p_sfc.max():.1f} hPa")
    if len(bad):
        print(bad.error.to_string())


if __name__ == "__main__":
    main()
