# AES 606 storm-probability project: handoff notes

Last updated 2026-12-03 (end of session). Repo: `/nas/rhome/eebbert/git_repos/aes606_project_storm_probs` on wopr
(GitHub: `ethaniebbert/aes606_project_storm_probs`; wopr pushes over SSH).

## The assignment

Atmospheric statistics class project. Requirements: a presentation and a short, GRL-length paper. No other
hard requirements. About **one week** of work time from 2026-11-30, so scope has to stay small.

## Research question

**Can the afternoon sounding environment at the ARM Bankhead National Forest (BNF) site predict whether storms
form nearby?** Method: **logistic regression** with multiple predictors.

Planned design (agreed in discussion, not built yet):
- **Predictors:** 2–4 indices from the **18 UTC BNF radiosonde**, computed with MetPy, e.g. MLCAPE
  (`mixed_layer_cape_cin`), CIN, precipitable water, 850–500 hPa mean RH. Other candidates: lifted index,
  K-index, Total Totals, Showalter, LCL height, 700–500 hPa lapse rate. Keep the model small: roughly 10
  events per predictor, counting the rarer class. **18 UTC was chosen** because it represents the afternoon
  environment better than 12 UTC.
- **Response, two parts:**
  1. P(convection | environment): deep convection within radius *R* of BNF after launch, from MRMS
     (Reflectivity at −10 °C, 30 dBZ echo top, PrecipFlag).
  2. P(lightning | convection, environment): from MRMS NLDN cloud-to-ground density. This answers the
     concern that some storms don't produce lightning, which is why MRMS is used instead of ASOS thunder
     reports. Caveat: NLDN in MRMS is **CG only**, so storms with only intracloud lightning count as no
     lightning. VII is a radar-based check.
- **Storms that form elsewhere:** the plan is **tobac** tracking on the 2-min MRMS data. It would count only
  storms that **initiate within *R*** after the sounding, dropping storms that formed in a different
  environment and moved in. This is why the MRMS box is ±350 km and the cadence is 2 min.
- **Pre-launch contamination:** storms already under way at 18 UTC can put the sonde in outflow or near
  storms. Use only storms after launch, within the response window below, and drop or flag days with storms within *R* before
  launch. This is why the MRMS window starts at 16 UTC.
- **Statistics:** `statsmodels` Logit. Compare models with likelihood-ratio tests and AIC. Evaluate with
  cross-validated Brier skill score against climatology and AUC, using **folds split by year**, and show
  reliability diagrams. Check collinearity with VIF, since the indices are strongly correlated; judge them by
  added skill, not by coefficients. Consider √CAPE: parcel-theory w_max = √(2·CAPE), so it's a physically
  motivated transform, but say it's a choice. One sample per day, so serial dependence is minor; say so in
  one sentence.
- **Possible extra if there's time:** if BNF also launches at 12 UTC, compare the skill of 12 UTC and 18 UTC
  soundings on the same days (paired Brier score difference with a bootstrap over days). That's a cheap and
  arguably new result.

### Response window (decided 2026-12-03)
- **Main window: 6 h after each day's actual ~18 UTC launch time** (usually 17:30–23:30 UTC). It ends at about
  the next scheduled launch (~23:30), so it can be justified as "until the next observation of the environment".
- **Sensitivity tests (keep them):** 4 h and 9.5 h (to 03 UTC, the end of the MRMS data).
- Basis, from a quick check with placeholder settings (Reflectivity at −10 °C ≥ 40 dBZ within 100 km, all 306
  days, counting storms that moved in too): activity peaks 18–22 UTC; 79% of the 17:30–03 UTC activity falls in
  the first 6 h; days labeled "yes" are 62% / 66% / 68% for 4 / 6 / 9.5 h, so 6 h loses little. 41% of days
  already have ≥ 40 dBZ within 100 km during 16:00–17:30 (pre-launch), so dropping those days costs a lot of
  sample; watch that number when choosing thresholds. With these settings "no" is the rarer class (~100 days).
  Counts per frame: `/wopr1/users/eebbert/aes606/mrms/diurnal_ref_m10c_40dbz_100km.csv`.
- Windows of 1–2 h were rejected: they would mostly label storms already under way at launch (persistence,
  not prediction) unless tobac initiation-only labels are used.

### Radius *R* (not decided)
- Plan: see Analysis plan §4. Fit the same model for *R* ≈ 25–300 km and show cross-validated BSS and AUC
  vs *R*. Report the whole curve, not just the best *R* (the best one is biased high); if one *R* is needed, choose
  it on 2025 and test on 2026.
- Literature for framing (numbers from abstracts or citing papers, **check full text before citing**):
  Weckwerth 2000 MWR (abstract read: sounding parameters did not separate storm from no-storm roll days in
  CaPE); Nelson et al. 2021 MWR 149 (boundary-layer profiles decorrelate within ~30 km and 1–2 h);
  Fabry 2006 MWR (moisture dominates CIN variability below ~20 km); Potvin et al. 2010 WAF 25 (tornado
  proximity soundings: 40–80 km, 0–1 h most representative); other proximity studies use 40 km/30 min to
  185 km/3 h. These answer "how close must a sounding be to a known storm", not our forecast question.
- Rejected: *R* from sonde drift. Summer drift is tiny (median ~5 km at 500 hPa, ~12 km at 300 hPa, ~28 km at
  burst) and measures where the sonde sampled, not how far its information reaches.

### Choices made by hand (report them and test sensitivity where possible)
- Radius *R* (not chosen yet), the convection threshold (e.g. Reflectivity at −10 °C ≥ some dBZ), the
  time windows, the MRMS box (±350 km), and all tobac parameters (thresholds, minimum size, smoothing).

### Ideas considered and dropped (for context)
- Logistic regression on SKYLER w / ARMOR dZ/dt (the user's thesis data): one case, strong autocorrelation,
  and circularity (SKYLER w uses ARMOR vt, which comes from ARMOR Z). Set aside as too risky for a week.
- ECAPE vs MLCAPE: possibly novel, but too complicated for the time available.
- Multi-site soundings + ASOS thunder: workable, but the user preferred 18 UTC BNF soundings + MRMS.

## Analysis plan (decided 2026-12-03 except where marked; fixed before computing any labels)

Rule: everything below is chosen on physical or literature grounds and written down **before** labels are
computed or models are fit. Anything changed after looking at results gets disclosed in the paper.
Items marked **TO DECIDE** need the user's call; the suggestion after them is only a suggestion.

### 1. Sample
- Days: May–Sep 2025 and 2026 with a ~18 UTC launch (299 of 306; launch nearest 17:30 within ±1.5 h).
- **Incomplete soundings (decided):** drop days whose cleaned profile ends below 300 hPa (CAPE would be cut
  off): 2025-09-05 and 2026-07-06. Leaves 297 days before the contamination rule.
- **Sonde contamination (decided):** skip the day if a storm object (definition in §2) has any part within
  **25 km** of BNF M1 in any MRMS frame from **60 min before to 40 min after** the actual launch time. 40 min ≈
  median time to reach 200 hPa (36 min). The distance is the same for every *R*, so every *R* uses the same days.
  Disclose: this also drops days where a storm formed next to the site right after launch.

### 2. Responses
- **Storm object (decided):** a connected region (`scipy.ndimage.label`, 4-connectivity) of MRMS
  Reflectivity at −10 °C **≥ 35 dBZ** with area **≥ 7 MRMS pixels (≈ 7 km²)**, the area of a circle 3 km across (π·1.5² ≈ 7.1 km²).
  MRMS pixels at BNF are 0.01° ≈ 1.11 km (N–S) × 0.92 km (E–W) ≈ 1.02 km².
  Reasoning: −10 °C echo cores of weaker storms are small, so a larger minimum (e.g. 27 km², the area of
  3 HRRR pixels a colleague used for tobac on HRRR) would miss them. **Find a citation for 35 dBZ at −10 °C**
  before writing it up. Caveat: MRMS's real resolution coarsens with distance from the radars (beam
  broadening), so near the edge of large *R* a 7 km² object is close to what the radars can resolve.
  MRMS flag values must be looked up first and masked (next step 2).
- **Convection:** at least one storm object with any part within *R* in any 2-min frame of the window.
- **CG lightning given convection:** any MRMS NLDN CG density > 0 within *R* during the window, on convection
  days only. CG only, so IC-only storms count as no lightning (state this).
- **Known limitation:** a simple threshold can't tell new storms from storms already under way at launch or
  moving in. The tobac initiation-only label is the cleaner version; use it as a second label if time allows.

### 3. Window (decided)
- Main: launch time to launch + 6 h. Sensitivity: + 4 h and + 9.5 h (to 03 UTC).
- Disclose: the 6 h choice was checked against MRMS storm frequencies by hour (not against any predictor).

### 4. Radius
- **Radii, all reported:** 25, 50, 100, 150, 200, 300 km (300 km is the largest circle inside the ±350 km box).
- **Main *R* = 100 km (decided)**, used for reliability diagrams, coefficients and the window sensitivity
  tests. Physical justification: several times the ~30 km boundary-layer decorrelation scale (Nelson et al.
  2021), so not dominated by where individual storms happen to start, and well short of the ~200–300 km the
  air can move in 6 h at typical winds (rough estimate), so still about the sampled air mass.

### 5. Predictors (decided)
- From the ~18 UTC sounding, MetPy 1.7.1 defaults unless stated:
  1. **MLCAPE**, raw (no √ transform): `mixed_layer_cape_cin(p, T, Td, depth=PBL depth)`. **Mixed layer =
     surface to the Liu–Liang (2010) PBL height** from ARM PBLHTSONDE (`bnfpblhtsonde1mcfarlM1.c1`,
     doi:10.5439/1991783), converted to pressure on the sonde profile. Median depth 135 hPa (5–95%: 40–208).
     Basis: Zhang, Comstock & Morris 2022 (AMT 15, 4735–4749, doi:10.5194/amt-15-4735-2022) found Liu–Liang
     agreed best with ceilometers under "unstable" conditions, which they define as Liu–Liang convective +
     neutral regimes pooled (291 of our 297 days; 267 neutral, 24 convective). Liu–Liang uses the same
     parcel-based height algorithm for both (per Zhang's description of the ARM VAP). The 6 stable-regime days
     keep Liu–Liang (no method was reliable for stable cases in Zhang et al.); flag them.
     **Sensitivity test:** MLCAPE/MLCIN with MetPy's default 100 hPa mixed layer (`mlcape_100`, `mlcin_100`,
     the SPC convention). The two MLCAPE versions correlate r = 0.88.
  2. **MLCIN**: same call. Note: MetPy returns CAPE = CIN = 0 when there is no LFC, so CIN = 0 means either "no
     inhibition" or "no buoyant parcel"; CAPE = 0 on the latter days. Report this.
     **Negative MLCAPE is set to 0** (7 days with the PBL layer, 12 with 100 hPa; MetPy integrates from the
     lowest LFC to the highest EL, so negative area in between can make the total negative). Raw values kept.
     MLCIN kept as planned (PBL version: 75 days exactly 0, 118 days > −10 J/kg).
  3. **850–500 hPa mean RH**: `mean_pressure_weighted(p, rh, bottom=850 hPa, depth=350 hPa)`, which
     weights by p·dp (alternative, not used: `weighted_continuous_average`, weights by dp).
- Nested model order, fixed now: MLCAPE → + MLCIN → + RH, likelihood-ratio test at each step.
- Rule of thumb: ~10 events of the rarer class per predictor (≥ ~30 here).
- Checked before labels (297 days): VIF 1.23 (MLCAPE), 1.02 (MLCIN), 1.22 (RH) with the PBL mixed layer
  (1.18 / 1.04 / 1.15 with 100 hPa); largest correlation MLCAPE–RH r = 0.42. No collinearity problem.
  MetPy note: `depth` must be a plain float Quantity; a numpy.float64 magnitude crashes `mixed_layer_cape_cin`. Code: `sonde/compute_predictors.py` →
  `/wopr1/users/eebbert/aes606/sonde/predictors_18utc.csv`.
- Physical caveat for the paper: all three are thermodynamic; none measures lifting/triggering, which a single
  sounding can't see (Weckwerth 2000).

### 6. Models and verification
- `statsmodels` Logit (unpenalized). Nested models compared with likelihood-ratio tests and AIC. VIF for
  collinearity.
- Cross-validation by year (train 2025 → test 2026 and the reverse). Climatology for BSS comes from the
  training year.
- Scores: Brier skill score vs climatology and AUC (with the Mann-Whitney test, Wilks 8.10.2, as in the
  professor's example notebook), bootstrap intervals over days; reliability diagrams at the main *R*.
- p-values from the *R* sweep are descriptive, not pre-planned tests (several radii were tried).

### 7. What gets reported
- Skill vs *R* for every radius on the list, for both responses, main window.
- Window sensitivity (4 / 6 / 9.5 h) at the main *R*.
- All pre-specified models, not only the best. Every hand-made choice in the list below.

## Data

### ARM BNF
- Main site M1: 34.342481° N, 87.338177° W, 293 m
  ([ARM page](https://arm.gov/capabilities/observatories/bnf/locations/M1)).
- Observatory started continuous operations on **2024-10-01**, so only the 2025 and 2026 warm seasons are
  available (~300 days at most).
- **Radiosondes (downloaded 2026-12-01):** `/wopr1/users/eebbert/aes606/sonde/bnfsondewnpnM1.b1/`
  (ARM order 286211, datastream `bnfsondewnpnM1.b1`). 3,210 files, 2024-10-01 to 2026-11-29, 1.5 GB.
  The extension changes from `.cdf` (2,393 files) to `.nc` (817); check that the variables didn't change too.
  `file_list.txt` is ARM's list of the files in the order.
- **Launch schedule:** about 4 per day at **~05:30, 11:30, 17:30 and 23:30 UTC**. The "18 UTC" sonde usually
  goes up at **~17:30**, so the pre-launch window ends ~17:30, not 18:00. There are a few extra or off-time
  launches (e.g. 81 in the 18 UTC hour), so pick the launch nearest 17:30 within ±1.5 h (16:00–19:00; a hand-picked window).
- **Coverage of the 306 storm days** (nearest launch within ±1.5 h): ~18 UTC on **299**, ~12 UTC on 299, and
  **both on 292**, so the 12 vs 18 UTC skill comparison is possible. Days with no ~18 UTC launch: 2025-05-15,
  2025-07-19, 2025-09-02, 2025-09-04, 2026-07-07, 2026-08-08, 2026-09-02.
- **File contents:** one ascent per file, sampled every ~1 s (`time` dimension; `sample_int` = 1.2 s). Variables:
  `pres` (hPa), `tdry`/`dp` (°C), `rh` (%), `wspd`/`deg`, `u_wind`/`v_wind` (m/s), `asc`, `lat`/`lon`, `alt` (m MSL),
  each with a bit-packed `qc_<var>` (0 = pass; bits 1–3 "Bad": missing, below `valid_min`, above `valid_max`;
  bit 4 "Indeterminate": jump larger than `valid_delta`). The `.cdf` and `.nc` files have identical variables.
- **~18 UTC files on storm days:**
  - QC flags are rare (6 files have any).
  - **138 files have pressure that isn't strictly decreasing** (repeated values). Keep only strictly decreasing
    points before MetPy.
  - 2 files top out below 300 hPa (lowest top: 6.5 km).
  - The `clean_profile()` function in `notebooks/explore_bnf_sondes.ipynb` does this cleaning.

### ARM PBL height (PBLHTSONDE)
- `/wopr1/users/eebbert/aes606/pblht/bnfpblhtsonde1mcfarlM1.c1/` (ARM order 286254), one file per sonde,
  same time stamp as the sonde file, 2024-09 to 2026-12 (3,244 files). Heights in m **MSL**. Methods: Heffter,
  Liu–Liang (+ regime: 0 neutral, 1 stable, 2 convective), bulk Richardson 0.25 and 0.5, each with a bit-packed QC.
  All 297 analysis days have a Liu–Liang height with QC = 0. Median AGL heights differ a lot by method
  (bulk Ri 0.25: 991 m, Liu–Liang: 1293 m, Heffter: 1831 m).

### MRMS
- Source: public NOAA bucket `https://noaa-mrms-pds.s3.amazonaws.com/CONUS/<product>/<YYYYMMDD>/`,
  gzipped GRIB2, CONUS 3500 × 7000 at 0.01°.
- Cropped to **±350 km around BNF M1** (lat 31.19–37.49, lon −91.15 to −83.53; 630 × 762 points).
- Storm day D = **16 UTC D to 03 UTC D+1**. Days: May–Sep 2025 and 2026 (306 days).
- Output: `/wopr1/users/eebbert/aes606/mrms/<field>/<field>_YYYYMMDD.nc` with dims (time, lat, lon), plus
  `source_file(time)`. The attrs record the product, the box and the missing target times.

| Field | MRMS product | Cadence |
|---|---|---|
| `ref_m10c` | Reflectivity_-10C_00.50 | 2 min |
| `cref` | MergedReflectivityQCComposite_00.50 | 2 min |
| `echotop30` | EchoTop_30_00.50 | 2 min |
| `precipflag` | PrecipFlag_00.00 | 2 min |
| `nldn_cg` | NLDN_CG_005min_AvgDensity_00.00 | 5 min (each file is a 5-min average) |
| `vii` | VII_00.50 | 2 min |
| `h50_above_0c` | H50_Above_0C_00.50 | 2 min |
| `rqi` | RadarQualityIndex_00.00 | 2 min (screen each radar frame for coverage) |

- **Values are stored raw, including MRMS special values.** Meanings from the official NSSL MRMS v12.2 GRIB2
  table (https://www.nssl.noaa.gov/projects/mrms/operational/tables.php, checked 2026-12-03) and the
  PrecipFlag table on GitHub (NOAA-National-Severe-Storms-Laboratory/mrms-support,
  GRIB2_TABLES/UserTable_MRMS_PrecipFlags.csv). "Missing" and "No Coverage" columns per product:

  | Field | Unit | "Missing" | "No Coverage" | What the data show (21 of 306 days sampled) |
  |---|---|---|---|---|
  | cref, ref_m10c | dBZ | −99 | −999 | −99 on ~90% of pixels, so in practice it means "no echo", not missing data. −999 not seen. Real values can be negative (weak echo, e.g. −22.5 dBZ). |
  | h50_above_0c | km | −99 | −999 | −99 on 99.97% (no 50 dBZ echo above 0 °C) |
  | echotop30 | km MSL | −1 | −3 | −1 on 98% (no 30 dBZ echo) |
  | vii | kg/m² | −1 | −3 | −1 on 99% |
  | nldn_cg | flashes/km²/min | −1 | −3 | −1 on 99.99%, so "no flashes" is coded −1, not 0 |
  | rqi | non-dim | −1 | −3 | none seen |
  | precipflag | flag | −1 | −3 | values seen: 0, 1, 6, 7, 91, 96 |

  PrecipFlag codes (CSV wording): −3 no coverage, 0 no precipitation, 1 warm stratiform rain, 3 snow,
  6 convective rain, 7 rain mixed with hail, 10 cold stratiform rain, 91 tropical/stratiform rain mix,
  96 tropical/convective rain mix. (The NSSL page words some differently, e.g. 7 "hail"; codes are the same.)
  Consequences for the plan: a ≥ 35 dBZ threshold can never pick up a special value; the lightning label must
  use density > 0 (−1 means none); radar coverage gaps (−999 / −3) should be checked with `rqi` and counted,
  not assumed absent (only 21 days were sampled for this check).
- Expected size: ~470 GB downloaded (not kept), up to ~75 GB kept.

## Code (repo `mrms/`, `sonde/`, `labels/`, `tracking/`)
- `labels/make_labels.py`: storm objects (4-connected Ref −10 °C ≥ 35 dBZ, ≥ 7 px) → nearest-object
  distance per frame; NLDN density > 0 → nearest-flash distance per frame; contamination flag and
  convection / lightning labels for R = 25–300 km and 4 / 6 / 9.5 h windows. Docstring lists every rule.
  Loads each day's array once (reading frame by frame re-decompresses the 83-frame chunks: 130 s → 5 s/day).
- `sonde/compute_predictors.py`: predictor table (see Analysis plan §5).
- `sonde/read_sondes.py`: sonde reader. `inventory()`, `daily_launches()` (launch nearest 17:30 and 11:30
  within ±1.5 h), `read_profile(path)` (QC + strictly-decreasing-pressure cleaning, as in the notebook),
  `metpy_profile(df)` (pint quantities). Running it writes `/wopr1/users/eebbert/aes606/sonde/launches.csv`
  and reads all 299 ~18 UTC files (all OK; only QC bit 1 "missing" is ever set, on 0.3% of samples, so
  dropping bit-4 "Indeterminate" samples changes nothing here).
- `download_mrms.py`: download, decode in memory with ecCodes, crop, write. Configuration constants are at
  the top.
  - `--test-time 2025-08-20T21:00` grabs one time per field and writes to `<out>/test/`.
  - Full run: `--start/--end/--months/--workers`. It skips files that already exist, so rerunning the same
    command resumes after a crash.
  - Crop checked against cfgrib: identical.
- `notebooks/explore_mrms_cref.ipynb` and `notebooks/explore_bnf_sondes.ipynb`: walk-throughs of each data set's
  format (aes606 kernel). The sonde notebook also previews MetPy indices with default settings.
- `notebooks/tobac_one_day.ipynb`: tobac test bed for one day (settings cell at top; ~2 min per full run).
  It runs feature detection, linking, merge/split and segmentation, then counts cells that initiate within
  `R_KM` after the actual sonde launch time, and ends with a small sensitivity table. First results on
  2025-08-20 (ref_m10c, placeholder settings [30, 40, 50] dBZ, v_max 25):
  - 2,571 cells, **38% start with a split**, so the merge/split step matters.
  - 227 initiations within 100 km after the 17:32 launch; the first one is 2 min after launch.
  - Initiation counts are sensitive to the lowest threshold (80–229 across the tested settings), but the
    day's yes/no label is not.
- `plot_domain.py`: maps a test crop (locator + 8 fields, rings at 100/200/300 km). Example output:
  `/wopr1/users/eebbert/aes606/mrms/test/domain_check_20250820_2100.png`. That's 2025-08-20 21 UTC, the
  stormiest 21 UTC among the summer 2025 days sampled, and the same day as the SKYLER hail case.
  `test_150km/` holds the earlier ±150 km test.
- Conda env **`aes606`** on wopr: `/nas/rhome/eebbert/miniforge3/envs/aes606/bin/python`. It has xarray,
  cfgrib/eccodes, cartopy, MetPy, statsmodels, scikit-learn and tobac. Created for this project so the
  research envs stay untouched.
- wopr's login shell is csh. Run scripts over ssh with `ssh wopr bash -s <<'EOF' ... EOF`.

## Status (2026-12-03, end of session)
- **Analysis plan fixed** (section above), then **labels computed once** with `labels/make_labels.py`
  (2 min, 8 workers). Nothing has been fit yet; no predictor has been compared with any label.
- Predictor table: `/wopr1/users/eebbert/aes606/sonde/predictors_18utc.csv` (297 days).
- Labels: `/wopr1/users/eebbert/aes606/labels/labels_18utc.csv` (297 days, `contaminated` flag; analysis uses
  the 241 days with `contaminated == 0`). Per-frame nearest-storm / nearest-flash distances in
  `frame_ref_m10c.csv` and `frame_nldn.csv` in the same folder, so labels for any R/window can be rebuilt
  without re-reading MRMS.
- Figures: `/wopr1/users/eebbert/aes606/figures/` (`predictors_18utc_hist.png`, `label_frequencies.png`).

### Label counts (241 kept days; 56 contaminated days removed)
Convection yes / no, and CG lightning yes / no among convection days:

| R (km) | conv 4 h | conv **6 h** | conv 9.5 h | ltg 4 h | ltg **6 h** | ltg 9.5 h |
|---|---|---|---|---|---|---|
| 25 | 47/194 | 65/176 | 79/162 | 24/23 | 38/27 | 51/28 |
| 50 | 76/165 | 96/145 | 105/136 | 42/34 | 59/37 | 70/35 |
| **100** | 123/118 | **136/105** | 140/101 | 81/42 | **103/33** | 114/26 |
| 150 | 153/88 | 163/78 | 165/76 | 122/31 | 130/33 | 137/28 |
| 200 | 176/65 | 182/59 | 184/57 | 143/33 | 156/26 | 160/24 |
| 300 | 198/43 | 200/41 | 206/35 | 177/21 | 182/18 | 183/23 |

- Events per predictor (3 predictors → want ≥ ~30 in the rarer class): fine for convection at every R.
  **Lightning falls below 30 in the rarer class** at 25 km (27), 200 km (26) and 300 km (18) for 6 h, and
  more cells for 4 / 9.5 h: report those fits as less reliable (or fewer predictors there); main R is fine (33).
- The "9.5 h" window is capped at the end of the MRMS data (03 UTC) on 83 days with a launch after 17:30.

### Label QC (6 h window)
- Radar: 12 days miss 1–12 frames of 180; two days (2025-06-25, 2025-08-28) contain a frame that is all
  "no coverage" (−999) within 300 km. Neither is contaminated; their labels may miss a storm in that frame.
- NLDN: 16 days miss 1–16 five-minute files. Only a **lightning "no"** can be wrong because of this:
  2025-07-24 (2 missing) and 2025-08-18 (1 missing) at 100 km. The big gaps (2025-05-30, 2026-09-05,
  2025-09-11) are on days with no convection or with lightning found anyway.
- Decide whether to drop or keep the few affected days **before** fitting, and say so in the paper.

## Status (2026-12-01)
- **MRMS download finished** 2026-11-30 ~23:55 (started 17:33, PID 3862174, 16 workers). All 8 fields have
  **306 files** each. No `failed`/`Traceback`/`NO DATA` lines in the log, and no `.part` files. 21 GB on disk.
- Log: `/wopr1/users/eebbert/aes606/mrms/logs/download_20261130_1733.log` (filter with `grep -v Truncating`).
- An earlier launch (17:08) was killed after ~25 min because of a memory bug. `read_cropped` returned a view
  of the full CONUS grid; this is fixed in commit 7aef14c. Its two NLDN files were correct and kept.
- **Missing time steps** (no file within tolerance; listed per file in the `missing_target_times` attr):

  | Field | Missing | Days with gaps |
  |---|---|---|
  | cref, ref_m10c, echotop30, vii, h50_above_0c | 67 of 101,286 (0.07%) | 18 |
  | precipflag | 308 of 101,286 (0.30%) | 183 (scattered single frames) |
  | nldn_cg | 96 of 40,432 (0.24%) | 31 |
  | rqi | 7 of 101,286 (0.01%) | 2 |

  Mostly single scattered frames. Larger gaps:
  - radar fields on **2025-07-09** (18 frames)
  - **NLDN on 2025-05-30, 18:05 to about 19:40 UTC** (20 five-minute files), right after the 18 UTC launch
  - NLDN on 2026-09-05 (16 files)

  Check these days before using their lightning labels.
- Possible cause of some single-frame gaps: the radar fields are matched to 2-min targets within ±60 s. Files
  whose timestamps drift past that are counted missing even if they exist. Not investigated.
- Re-running the download command resumes and skips existing files, if anything needs re-fetching.

## Next steps
1. ~~MRMS codes~~ ~~sonde reader~~ ~~predictors~~ ~~labels~~ Done 2026-12-03.
2. Decide what to do with the QC days above (keep / drop), before fitting.
3. Fit the models exactly as in Analysis plan §6: statsmodels Logit, nested MLCAPE → +MLCIN → +RH with
   likelihood-ratio tests; cross-validation by year (train 2025 → test 2026 and the reverse); BSS vs
   training-year climatology, AUC with the Mann-Whitney test, bootstrap intervals over days; reliability
   diagrams at R = 100 km. Then the skill-vs-R figure for all six radii and the 4 / 9.5 h sensitivity at 100 km,
   and the 100 hPa-MLCAPE sensitivity.
4. Find a citation for 35 dBZ at −10 °C; read the full texts flagged "check before citing".
5. Paper (GRL length) + slides.

## How the user likes to work
- Prefers established, package-provided methods and published relations over new code or hand-picked
  thresholds. Flag every remaining hand-made choice.
- Don't state facts from memory as known; check them or label them unverified.
- Likes to discuss a plan before work starts.
