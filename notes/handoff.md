# AES 606 storm-probability project: handoff notes

Last updated 2026-11-30. Repo: `/nas/rhome/eebbert/git_repos/aes606_project_storm_probs` on wopr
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
  storms. Use only storms after launch (about 19–03 UTC), and drop or flag days with storms within *R* before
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

### Choices made by hand (report them and test sensitivity where possible)
- Radius *R* (not chosen yet), the convection threshold (e.g. Reflectivity at −10 °C ≥ some dBZ), the
  time windows, the MRMS box (±350 km), and all tobac parameters (thresholds, minimum size, smoothing).

### Ideas considered and dropped (for context)
- Logistic regression on SKYLER w / ARMOR dZ/dt (the user's thesis data): one case, strong autocorrelation,
  and circularity (SKYLER w uses ARMOR vt, which comes from ARMOR Z). Set aside as too risky for a week.
- ECAPE vs MLCAPE: possibly novel, but too complicated for the time available.
- Multi-site soundings + ASOS thunder: workable, but the user preferred 18 UTC BNF soundings + MRMS.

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

- **Values are stored raw, including MRMS flag values** (−999, −99, −3, −1; PrecipFlag also has codes 91 and
  96). **Their meanings have not been checked.** Look them up in the MRMS product/code tables before masking
  or thresholding.
- Expected size: ~470 GB downloaded (not kept), up to ~75 GB kept.

## Code (repo `mrms/`)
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
1. ~~Check that the download finished~~ Done (see Status).
2. Look up the MRMS flag and PrecipFlag codes.
3. ~~Get the BNF radiosondes~~ Done; format checked (see Data and `notebooks/explore_bnf_sondes.ipynb`).
4. Compute the sounding indices with MetPy → one row per day.
5. Build the labels: a simple threshold within *R* first (convection yes/no, CG lightning yes/no, storms
   before launch); then tobac initiation-only labels if time allows.
6. Fit the logistic models, verify them, make figures; write the paper and slides.

## How the user likes to work
- Prefers established, package-provided methods and published relations over new code or hand-picked
  thresholds. Flag every remaining hand-made choice.
- Don't state facts from memory as known; check them or label them unverified.
- Likes to discuss a plan before work starts.
