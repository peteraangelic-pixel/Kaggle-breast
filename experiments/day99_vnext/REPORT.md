# Day99 vNext — post-0.71 research
Public score 0.71 and rank 846 reported by account owner; leaderboard leader 0.79.
No new Kaggle submissions from this research. Labelled cohort: 1146 ST2 only;
unknown ST1 is half of official metric. Registry CV cannot certify trial score.

## Local controlled screens
Pinned peer sources c7122b2, previously built Rust/Rayon native library with
one Rayon/BLAS thread per worker; 5 spawned workers. NumPy/SciPy/sklearn
available locally; CatBoost/XGBoost absent after environment restart. Therefore
BIO5 here excludes CatBoost and is **not the exact public-score notebook**.
Same outer seeds 1701/1702 for first three experiments, 1703/1704 for nested
stacking; each has ten paired folds. Transform parameters and all model
weights estimated on outer training rows only. Outcomes never enter feature
engineering. Aggregate results only.

| Screen | Config count (excluding mixes) | Baseline C | Best mix C | Wins |
|---|---:|---:|---:|---:|
| IPCW multi-horizon logit | 8 | .654119 | .652289 | 3/10 |
| Correlation / supervised / domain-weighted kernels | 18 | .654119 | .653463 | 3/10 |
| Additive block and expanded feature kernels | 6 | .654119 | .653344 | 3/10 |
| Nested robust blend selection | 1 | .655743 | .655559 | 4/10 |

All four screens are negative. None promoted. Native Rust scoring and kernel
pair objective used; multiprocessing only across independent folds.
Wall times respectively 15.3, 97.4, 35.6, 31.9 seconds. 330 candidate/fold fits
plus baselines, blend evaluations and 3-way inner folds. The local best mixes
were selected post-screen and are not unbiased estimates of new candidates.

## Next independent GitHub Actions validation
This workflow builds locked Rayon engine from peer source; verifies native
tests; installs full ML dependencies; obtains authorized competition data
only in a private temp directory. Extracts source of exact prior notebook
using fixed SHA256, runs full actual inference (registry BIO bagging, trial
ST1 weights used only as ST2 proxy) on fresh 10 outer folds and four directional
stage/history transfer holdouts, compares conservative 20% blends with fixed
nested stack, block kernel, and novel CatBoost PairLogit model trained on
explicit comparable pairs. The CatBoost candidate is untested locally because
the package is absent; CI is the first execution. No submissions or patient
data artifacts. Compare paired changes on both ordinary and grouped validation;
do not promote on minor or inconsistent gains.
