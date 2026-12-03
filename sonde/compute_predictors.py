"""
Compute the sounding predictors for every storm day with a ~18 UTC launch (analysis plan section 5).

    python compute_predictors.py            # writes /wopr1/users/eebbert/aes606/sonde/predictors_18utc.csv

Predictors (MetPy defaults unless stated):
  mlcape, mlcin  mixed_layer_cape_cin(p, T, Td, depth=PBL depth)   J/kg  (MAIN)
                 Mixed layer = surface to the Liu-Liang (2010) PBL height from ARM PBLHTSONDE
                 (bnfpblhtsonde1mcfarlM1.c1, doi:10.5439/1991783), converted to pressure on the sonde profile.
                 (MetPy returns 0, 0 when there is no LFC; no_lfc marks those days)
  mlcape_100, mlcin_100   same with MetPy's default 100 hPa mixed layer (sensitivity test)
                 Negative MLCAPE (MetPy integrates from the lowest LFC to the highest EL, so negative area
                 in between can make the total negative) is set to 0 for both versions; raw values are
                 kept in mlcape_raw and mlcape_100_raw.
  rh_850_500     mean_pressure_weighted(p, rh, bottom=850 hPa, depth=350 hPa)    %
                 measured RH from the sonde; samples with a nonzero qc_rh are removed for this one

Also saved for checking: launch time, samples kept, pressure at the top of the cleaned profile.

Days whose cleaned profile ends below P_TOP_MAX (300 hPa) are dropped as incomplete soundings: their CAPE
is cut off at the top of the data (2025-09-05 and 2026-07-06).
Uses only sounding data (no MRMS / no labels).
"""
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import xarray as xr
import metpy.calc as mpcalc
from metpy.units import units

from read_sondes import OUT_DIR, daily_launches, inventory, metpy_profile, read_profile

OUT = os.path.join(OUT_DIR, "predictors_18utc.csv")
PBL_DIR = "/wopr1/users/eebbert/aes606/pblht/bnfpblhtsonde1mcfarlM1.c1"
RH_BOTTOM = 850 * units.hPa
RH_DEPTH = 350 * units.hPa      # 850 -> 500 hPa
P_TOP_MAX = 300                 # hPa; drop profiles that end below this


def predictors(item):
    day, path = item
    prof = read_profile(path)
    p, T, Td, u, v, z = metpy_profile(prof)
    # Liu-Liang PBL height (m MSL) from the ARM PBLHTSONDE file for the same launch
    launch = prof.attrs["launch"]
    with xr.open_dataset(os.path.join(PBL_DIR, f"bnfpblhtsonde1mcfarlM1.c1.{launch:%Y%m%d.%H%M%S}.nc")) as x:
        pbl_z = float(x.pbl_height_liu_liang)
        pbl_qc = int(x.qc_pbl_height_liu_liang)
        regime = int(x.pbl_regime_type_liu_liang)     # 0 neutral, 1 stable, 2 convective
    pbl_p = float(np.interp(pbl_z, prof.z.values, prof.p.values))
    depth = float(prof.p.values[0] - pbl_p)            # plain float: MetPy fails with a numpy.float64 depth
    mlcape, mlcin = mpcalc.mixed_layer_cape_cin(p, T, Td, depth=units.Quantity(depth, "hPa"))
    mlcape_100, mlcin_100 = mpcalc.mixed_layer_cape_cin(p, T, Td)

    # RH: drop samples flagged in qc_rh (read_profile cleans pres/tdry/dp/u/v only)
    with xr.open_dataset(path) as d:
        rh_ok = pd.Series(d.qc_rh.values == 0, index=pd.DatetimeIndex(d.time.values))
    good = rh_ok.reindex(pd.DatetimeIndex(prof.t)).fillna(False).values & np.isfinite(prof.rh.values)
    (rh_mean,) = mpcalc.mean_pressure_weighted(p[good], prof.rh.values[good] * units.percent,
                                               bottom=RH_BOTTOM, depth=RH_DEPTH)
    return {
        "day": day, "launch": prof.attrs["launch"],
        "mlcape": max(mlcape.m_as("J/kg"), 0.0), "mlcape_raw": mlcape.m_as("J/kg"),
        "mlcin": mlcin.m_as("J/kg"),
        "mlcape_100": max(mlcape_100.m_as("J/kg"), 0.0), "mlcape_100_raw": mlcape_100.m_as("J/kg"),
        "mlcin_100": mlcin_100.m_as("J/kg"),
        "pbl_height_ll_m_msl": pbl_z, "pbl_height_ll_m_agl": pbl_z - float(prof.z.iloc[0]),
        "pbl_depth_hpa": depth, "ll_regime": regime, "pbl_qc": pbl_qc,
        "rh_850_500": rh_mean.m_as("percent"),
        "no_lfc": bool(mlcape.m == 0 and mlcin.m == 0),
        "n_kept": prof.attrs["n_kept"], "n_rh_flagged": int((~good).sum()),
        "p_top": float(prof.p.iloc[-1]),
    }


def main():
    days = daily_launches(inventory())
    items = list(days.path_18.dropna().items())
    with Pool(16) as pool:
        rows = pool.map(predictors, items)
    df = pd.DataFrame(rows).set_index("day").sort_index()
    short = df.p_top > P_TOP_MAX
    print("dropped (profile ends below", P_TOP_MAX, "hPa):", ", ".join(df.index[short].strftime("%Y-%m-%d")))
    print("MLCAPE < 0 set to 0 on", (df.mlcape_raw < 0).sum(), "days (PBL depth),",
          (df.mlcape_100_raw < 0).sum(), "days (100 hPa)")
    df = df[~short]
    print("Liu-Liang QC nonzero:", (df.pbl_qc != 0).sum(), "| regime counts (0 neutral, 1 stable, 2 convective):",
          df.ll_regime.value_counts().sort_index().to_dict())
    df.to_csv(OUT)
    print(f"wrote {OUT}: {len(df)} days")


if __name__ == "__main__":
    main()
