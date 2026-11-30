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
- **Not done yet:** get the radiosonde files (ARM Data Discovery needs a free account). Check the launch
  schedule (is there 18 UTC every day? 12 UTC?) and how many May–Sep days actually have an 18 UTC sounding.

### MRMS (downloading now)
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
- `plot_domain.py`: maps a test crop (locator + 8 fields, rings at 100/200/300 km). Example output:
  `/wopr1/users/eebbert/aes606/mrms/test/domain_check_20250820_2100.png`. That's 2025-08-20 21 UTC, the
  stormiest 21 UTC among the summer 2025 days sampled, and the same day as the SKYLER hail case.
  `test_150km/` holds the earlier ±150 km test.
- Conda env **`aes606`** on wopr: `/nas/rhome/eebbert/miniforge3/envs/aes606/bin/python`. It has xarray,
  cfgrib/eccodes, cartopy, MetPy, statsmodels, scikit-learn and tobac. Created for this project so the
  research envs stay untouched.
- wopr's login shell is csh. Run scripts over ssh with `ssh wopr bash -s <<'EOF' ... EOF`.

## Status (2026-11-30, ~17:35 local)
- Full MRMS download running since 17:33: **PID 3862174**, 16 workers, detached with `setsid nohup`. It
  survives ssh/VPN disconnects. Measured ~0.6 s per file per worker (~24 files/s total, ~0.5–1.5 GB RAM per
  worker), so expect **~9–10 h**.
- An earlier launch (17:08) was killed after ~25 min. `read_cropped` returned a numpy *view* of the full
  CONUS grid, so every time step kept ~200 MB alive (10+ GB per worker, server swap nearly full). Fixed by
  copying the crop (commit "Copy MRMS crop..."). The two NLDN files it finished (2025-05-01/02) are correct
  and were kept.
- Log: `/wopr1/users/eebbert/aes606/mrms/logs/download_20261130_1733.log`. It's full of harmless
  `ECCODES ERROR ... Truncating time` lines; filter them with `grep -v Truncating`. Each finished task
  prints `<field> <date> N times, M missing`.
- Live view: `screen -r aes606_mrms` (tails the log; detach with Ctrl-a d).
- Progress check:
  ```bash
  pgrep -f 'download_mrms.py --start' | wc -l      # 17 while running (main + 16 workers)
  for f in /wopr1/users/eebbert/aes606/mrms/*/; do echo "$f $(ls $f | grep -c '\.nc$')"; done   # 306 each when done
  grep -E 'NO DATA|failed|Traceback' /wopr1/users/eebbert/aes606/mrms/logs/download_20261130_1733.log | head
  ```
- If it died: rerun the same command (it resumes):
  ```bash
  cd /nas/rhome/eebbert/git_repos/aes606_project_storm_probs/mrms
  setsid nohup /nas/rhome/eebbert/miniforge3/envs/aes606/bin/python -u download_mrms.py \
    --start 2025-05-01 --end 2026-09-30 --months 5,6,7,8,9 --workers 16 > <new log> 2>&1 < /dev/null &
  ```
  A crash can leave a `*.nc.part` file. Delete those before rerunning.

## Next steps
1. Check that the download finished: 306 files per field, plus the missing-time attrs and failures in the
   log.
2. Look up the MRMS flag and PrecipFlag codes.
3. Get the BNF radiosondes; count the usable 18 UTC (and 12 UTC) days.
4. Compute the sounding indices with MetPy → one row per day.
5. Build the labels: a simple threshold within *R* first (convection yes/no, CG lightning yes/no, storms
   before launch); then tobac initiation-only labels if time allows.
6. Fit the logistic models, verify them, make figures; write the paper and slides.

## How the user likes to work
- Prefers established, package-provided methods and published relations over new code or hand-picked
  thresholds. Flag every remaining hand-made choice.
- Don't state facts from memory as known; check them or label them unverified.
- Likes to discuss a plan before work starts.
