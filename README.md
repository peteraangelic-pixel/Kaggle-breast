# Novartis — Breast Cancer Progression Prediction (PFS) — Kaggle Code Competition

Self-contained **Kaggle Code Competition** notebook (`notebooks/novartis_submission.ipynb`) and
importable Python package (`src/novartis`) with an optional **Rust/Rayon shared library**
(`rust/novartis_rs`) that accelerates hot kernels through `ctypes` and **automatically falls back to
pure NumPy/SciPy** when the `.so` cannot be loaded (or `NBC_DISABLE_NATIVE=1` is set).

> **Competition task:** predict risk of disease progression **after day 99**, using baseline
> (`train.csv` / `test.csv`) and longitudinal tables restricted to **`day <= 99`** only.
> Metric: `0.5 * C(STUDYTYPE == 1) + 0.5 * C(STUDYTYPE == 2)` (Harrell's C; higher `prediction` =
> higher risk / earlier progression). Output file: **`submission.csv`** (`USUBJID,prediction`).

---

## 1. Rules & data-privacy compliance (Competition Rule B(5))

- **Competition Use Only.** Competition data is only ever processed on Kaggle (by the notebook) or
  inside private GitHub Actions runners (for timed benchmarks). It is **never** committed to GitHub,
  never uploaded as an artifact, and never published.
- **Notebook works 100% offline (`Internet OFF`, zero `pip install`)** on Kaggle's preinstalled CPU
  image (`numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `catboost`; `threadpoolctl` used
  with a safe `try/except`). The Rust `.so` (compiled on `ubuntu-22.04` against glibc ≤ 2.35, with
  **no** `target-cpu=native`) is embedded inside the notebook as **xz/lzma + base64** and unpacked
  **only into a private `0700` directory under `/tmp`** — never into `/kaggle/working`.
- **`spawn` multiprocessing, not `fork`.** The notebook writes an importable package
  `nbc_rt_pkg` into a private `/tmp/nbc_rt_pkg_*` directory (`0700`) and prepends its parent
  directory to `sys.path` **before** creating any pool. `spawn` workers import
  `nbc_rt_pkg.final_pipeline` cleanly from disk (Jupyter's `__main__` has `__file__ is None`,
  which breaks `spawn` for notebook-defined functions). Every worker pins BLAS/OpenMP,
  XGBoost/CatBoost/ExtraTrees (`NBC_THREADS`), and Rust/Rayon to **1 thread**.
- **Triple fallback in the notebook:** (1) immediate constant `0.5` `submission.csv` written before
  training starts; (2) ridge-Cox checkpoint `submission.csv`; (3) full 4-recipe blend with
  per-recipe failure tolerance. `save_summary_csv=False` so `OUT_DIR` (`/kaggle/working`) contains
  **only** `submission.csv`.
- **No `USUBJID` or patient rows in logs or notebook outputs.** Only aggregate counts, shapes,
  feature dimensions and aggregate Harrell C on training registry slices are printed.
- **Strictly read-only Kaggle access; zero Kaggle submissions by us.** Benchmark CI downloads
  competition data read-only (`kagglehub.competition_download` or `kaggle competitions download`)
  into private `/tmp` directories (`umask 077`, dirs `0700`, credential `access_token` files `0600`
  via `KAGGLE_CONFIG_DIR`) and removes them on exit. Only allowlisted **aggregate** JSON metrics
  (timings, counts, CPU model/`nproc`, aggregate Harrell C rounded to 6 decimals, pairwise run
  correlations of aggregate scalars) are written to JSON artifacts.

## 2. Recipes & public credits

We gratefully acknowledge and credit the authors and open-source contributions of:

### Codex Day99 reference (branch `codex/day99-survival`)
- `experiments/codex_day99/` is copied **byte-for-byte** from `origin/codex/day99-survival`
  (including `model.py`, `candidate.py`, `finalists.py`, `benchmark.py`, `rust_search.py`,
  `native_backend.py`, `native_lib.rs`, `metric.c`, `perf_native.py`, `actions_compare.py`,
  `day99_boost.ipynb`, `Cargo.toml`, `Cargo.lock`, etc.).
- `.github/workflows/day99-rust-benchmark.yml` is **byte-identical** to Codex's workflow (still locked
  to Codex's own branch `codex/day99-survival` — we deliberately do not modify it).
- Our synthetic microbenchmarks reproduce Codex's `perf_native.input_data` (seed `20261221`) and
  compare Codex's C quadratic FFI and Codex's Rust `day99_metric` (`day99_pair`) against pure
  Python, NumPy, warmed `spawn` pools and our own Rust FFI.
- Our real-data CI benchmarks run Codex `predict_final` (`CHOICE=2` in `finalists.py`) and
  `variants` / `v2_boost` from `day99_boost.ipynb` cell 9 via **AST allowlist extraction of only
  `def rank_predict` and `def variants`** — `locate`, `submit_boost` and the trailing
  `submit_boost(locate())` call are **never executed**, and Kaggle submission is never called.

### Public Kaggle recipes combined in our `src/novartis/rankers.py` ensemble
Our four recipes (`bio`, `moh`, `core3`, `fork`) are Python adaptations of public Kaggle notebooks:
- **`bio`** — `caoyupeng`, *V1 Probit* (public notebook, Apache-2.0; authors' public Kaggle claims:
  trial C ≈ 0.65 local slices / public LB ≈ `0.71`).
- **`moh`** — *Mohsen Alihosseini* (`moh` v5 recipe, public notebook; authors' public Kaggle quoted
  trial C ≈ `0.74`).
- **`core3`** — `prvsiyan`, *"Breasts and Hope"* (public notebook, Apache-2.0; authors' public
  quoted trial C up to ~`0.76` / LB ≈ `0.71`).
- **`fork`** — `kalidenaiarys` fork recipe (public notebook; quoted trial C in `0.74–0.76` range /
  LB ≈ `0.71`).

Blend weights are **fixed a priori** (notebook Variant 1: trial `{bio:0.45, core3:0.35, moh:0.20}`,
registry `{fork:0.40, bio:0.35, core3:0.25}`). Ranks/probits are combined **within each `STUDYTYPE`
group separately** so both halves of the `0.5*C(ST1) + 0.5*C(ST2)` metric are weighted 50/50.

> **Crucial honesty note on CV / C numbers:**
> Every row of public `train.csv` has `STUDYTYPE == 2` (registry). Trial patients (`STUDYTYPE == 1`)
> appear only in hidden test data. Therefore, **any CV Harrell C computed on `train.csv` folds is
> a "ST2 registry proxy"** — never the competition metric and never trial C. We never tune blend
> weights on it. Numbers like public LB `0.71` or trial C `0.74–0.76` are claims belonging to the
> original public recipes on Kaggle's trial slice — they are **not** our local CV numbers and are
> **not** established by synthetic smoke tests or microbenchmarks.

## 3. Rust/Rayon kernels (`rust/novartis_rs`) & what "Harrell speedup" really measures

`cdylib` crate `novartis_rs` (`libnovartis_rs.so`) exports a C ABI consumed by `src/novartis/native.py`:

| Kernel | Accelerates | Python/NumPy fallback |
|---|---|---|
| `nb_harrell_c_batch` | Harrell C in **O(n log n)** using Fenwick (BIT) over compressed ranks, with tie/censoring handling identical to reference | `_harrell_c_numpy` (vectorized 256-row blocked O(n²) NumPy) |
| `nb_prep_fit` / `nb_prep_transform` | `ScalePrep` fit (`ScalePrep` median fill, q01/q99 winsorise, >5% NaN flags, >10-unique RankGauss via precomputed `norm.ppf` table) | pure NumPy / pandas `ScalePrep` |
| `nb_cox_loss_grad` | Breslow Cox partial likelihood loss + gradient (risk-set sums over time-sorted rows) | `_cox_nll_grad` (vectorized NumPy) |
| `nb_pair_obj_vec` / `nb_linear_pair_obj` / `nb_kernel_pair_obj` | Pairwise logistic loss + gradients (linear, RKHS/kernel with optional weights/clipping, score-vector rankfit) | NumPy `expit`/`logaddexp`/`bincount` |
| `nb_pairenet_fit` | 200-step FISTA proximal loop for `PairElasticNetM` | Python/NumPy FISTA loop |
| `nb_build_pairs` | Comparable pairs `(i, j)` | `np.where(...)` NumPy |

- **Why Harrell C microbenchmarks can look like 100x–700x speedup:** that compares `O(n log n)`
  Fenwick tree operations in compiled Rust against **quadratic `O(n²)` Python loops** (`py_metric`),
  blocked `O(n²)` NumPy (`numpy_metric`) or quadratic C FFI (`metric.c`). It is primarily an
  **algorithmic complexity difference plus Python-interpreter elimination**, not a magical free
  lunch, and Harrell C is only a tiny fraction of total pipeline wall time (most runtime is fitting
  scikit-learn / XGBoost / CatBoost / feature transforms).
- **`nproc` vs Rayon threads:** Codex's published CI benchmark runner reported `nproc = 1`
  (`RAYON_NUM_THREADS=1` / `workers=2` on a 1-core runner), meaning **no Rayon multi-core speedup**
  was possible there. Our branch workflows report `cpu_count`, `sched_getaffinity` (`nproc`
  equivalent), `nproc` shell output and CPU model explicitly, and report **both** 1-thread and
  multi-thread Rust numbers so algorithmic gains are cleanly separated from multi-core gains.
- **Build flags & glibc portability:** built on GitHub Actions **`ubuntu-22.04`** (glibc `2.35`)
  with Rust `stable` default flags (no `target-cpu=native`); CI verifies via `objdump -T` that max
  `GLIBC_x.y` symbol version ≤ `2.35`. `Cargo.lock` is committed for reproducible `--locked` builds.
- **No loose binaries committed to git:** `target/`, `*.so`, `*.o` and `*.d` are gitignored; the
  `.so` travels only inside the notebook's lzma+base64 string (and ephemeral CI artifacts on
  private runner disks / GitHub artifacts of the public repo's own compiled code).

## 4. Local package usage

```python
import sys
sys.path.insert(0, "src")
from novartis.final_pipeline import run_final_pipeline

run_final_pipeline(
    data_root="/path/to/competition/data",  # contains train.csv, test.csv, train/, test/
    out_dir="local_submission_out",
    seeds=(2026, 2027, 2028),
    n_splits=5,
    quick=False,
    run_cv=True,
    save_summary_csv=False,   # leaves ONLY submission.csv in out_dir
    mp_workers=4,             # `spawn` processes; each pinned to 1 thread internally
)
```

`NBC_DISABLE_NATIVE=1` forces pure NumPy/SciPy fallback immediately (checked dynamically on each
`native.available()` call, in both parent and spawned workers). `NBC_RUST_LIB=/path/to/libnovartis_rs.so`
selects an explicit `.so` path (used in CI so tests can locate the freshly built library without
copying it into `target/`).

## 5. Branch-gated GitHub Actions CI & benchmarks

All our new workflows run **only** on branch **`arena/926955cb-kaggle-breast`** (in `push.branches`
and in job-level `if` conditions), with `permissions` restricted to `contents: read` plus narrowly
scoped `checks: write` for posting compiler/parity/smoke summaries and base64 `.so` payloads through
the GitHub Checks API (useful in network sandboxes where GitHub log downloads redirect to blocked
Azure blob storage hosts; benchmark results are also written as allowlisted JSON artifacts):

- `.github/workflows/rust-ci.yml` (`ubuntu-22.04`):
  1. `cargo test --release`, `cargo build --release`;
  2. verifies `objdump -T` max `GLIBC_` ≤ `2.35`;
  3. runs `tests/test_native_parity.py` — parity of Rust vs `NBC_DISABLE_NATIVE=1` pure NumPy on
     synthetic data (Harrell C on 80 tie/censoring/NaN slices, pair order, `ScalePrep` 5 configs +
     extreme extrapolated values, Cox loss/grad and model fits, linear/spline/pairwise-elastic-net
     models, weighted and unweighted kernel pair closures);
  4. builds the embedded `.so` notebook into `$RUNNER_TEMP` (outside repo tree) and runs
     `scripts/ci_nb_smoke.py` via `nbclient` on synthetic data twice (`native` + `spawn` workers=2,
     and `NBC_DISABLE_NATIVE=1` pure Python fallback + `spawn` workers=2), asserting zero 16-hex or
     USUBJID leaks in cell outputs, `out_dir == ["submission.csv"]` and Pearson r > 0.99.
- `.github/workflows/benchmarks.yml` (`ubuntu-latest`):
  - `synthetic-bench`: synthetic microbenchmarks (`benchmarks/synthetic_microbench.py`) with 1-thread
    and multi-thread Rust, Codex C FFI and Codex Rust FFI, Python loops/NumPy and warmed pools;
  - `real-data-bench`: downloads competition data read-only via `KAGGLEBREAST` secret in isolated
    subprocess with captured output (never using `kaggle competitions submit`), measures:
    * our `run_final_pipeline` on identical folds/seeds (`(2026,)`, 5 folds, `quick=False`) with:
      NumPy sequential, NumPy `spawn` pool, Rust `spawn` pool, Rust sequential + Rayon threads;
    * Codex `predict_final` (`CHOICE=2`) with NumPy `rankfit` (sequential and `spawn` pool),
      Codex Rust `rankfit` and our Rust `rankfit` on the same pool;
    * Codex `variants` / `v2_boost` (sequential vs `spawn` pool) — labeled as a **different recipe**
      from `predict_final` and from our 4-recipe blend;
    * Codex 77-config `benchmark.py` sweep via `rust_search.main` comparing C FFI vs Rust `backend`
      on identical folds and confirming `max_abs_c_diff_c_vs_rust`.

## 6. Local repository layout

- `notebooks/novartis_submission.ipynb` — deliverable Kaggle notebook (upload via Kaggle UI →
  Import Notebook → Save & Run All → Submit). We never submit via API ourselves.
- `src/novartis/` — importable package (`data`, `recipes`, `rankers`, `metric`, `native`,
  `final_pipeline`, `synthetic`).
- `rust/novartis_rs/` — Rust `cdylib` crate (`Cargo.toml`, `Cargo.lock`, `src/lib.rs`).
- `scripts/` — `build_notebook.py` (builds notebook embedding a given `.so`), `ci_nb_smoke.py`
  (end-to-end synthetic nbclient smoke), `ci_post_summary.py` (Checks API text summaries).
- `benchmarks/` — `synthetic_microbench.py` and `real_data_bench.py` (aggregate-only real data).
- `tests/test_native_parity.py` — synthetic parity tests for every FFI kernel.
- `experiments/codex_day99/` — unmodified reference files from Codex (`codex/day99-survival`).

## 7. Measured benchmark results (GitHub Actions, `arena/926955cb-kaggle-breast`)

### 7.1 Synthetic microbenchmarks (`benchmarks/synthetic_microbench.py`, **invented data only**)  
- Run: `benchmarks` workflow, job `synthetic-bench` (run ID `50801023262`), runner `ubuntu-latest`.
- CPU: **INTEL(R) XEON(R) PLATINUM 8573C**, logical CPUs `os.cpu_count()=4`, `sched_getaffinity=4` (`nproc` = 4 on this runner), BLAS=1 thread per process.  
- Versions: Python `3.11.18`, NumPy `2.4.6`; our `.so` and Codex `day99_native` compiled on the runner from source with `stable` Rust (no `target-cpu=native`).  
- Pool rows use **4 warmed `spawn` workers**; parallel Rust rows report both **1 thread** and **4 threads**.

#### Harrell C (`day99_metric` / `nb_harrell_c_batch`) — why these multipliers are **algorithmic**

| Backend (32 risk vectors, n=1146) | Time (s) | vs Python loop | vs NumPy |
|---|---:|---:|---:|
| Python loops | 1.135743 | 1.0x | 0.32x |
| NumPy | 0.362825 | 3.13x | 1.0x |
| Python pool (warmed) | 0.534232 | 2.13x | 0.68x |
| NumPy pool (warmed) | 0.150220 | 7.56x | 2.42x |
| C quadratic FFI | 0.061142 | 18.58x | 5.93x |
| Codex Rust day99_metric | 0.000979 | 1160.11x | 370.61x |
| Our Rust nb_harrell_c_batch (4 threads) | 0.001202 | 944.88x | 301.85x |
| Our Rust nb_harrell_c_batch (1 thread) | 0.003075 | 369.35x | 117.99x |

Same comparison at **256 risk vectors, n=1146**:

| Backend | Time (s) | vs Python loop | vs NumPy |
|---|---:|---:|---:|
| Python loops | 9.177039 | 1.0x | 0.32x |
| NumPy | 2.937321 | 3.12x | 1.0x |
| Python pool (warmed) | 4.224608 | 2.17x | 0.7x |
| NumPy pool (warmed) | 1.155749 | 7.94x | 2.54x |
| C quadratic FFI | 0.487922 | 18.81x | 6.02x |
| Codex Rust day99_metric | 0.007328 | 1252.33x | 400.84x |
| Our Rust nb_harrell_c_batch (4 threads) | 0.009091 | 1009.46x | 323.1x |
| Our Rust nb_harrell_c_batch (1 thread) | 0.024757 | 370.68x | 118.65x |

Honest interpretation: the Python loop is quadratic O(n²) interpreted work, NumPy is blocked O(n²) pair comparisons, C FFI is still a quadratic O(n²) loop (`metric.c`), while both Rust libraries implement **O(n log n) Fenwick over compressed ranks**. The huge (hundreds-fold) numbers are therefore primarily algorithmic complexity + native compilation, and do NOT translate linearly to full model training. On 1 thread our Rust Harrell C is comparable to Codex Rust on 4 threads at this tiny size; with 4 threads both are ~1–1.2 ms for 32 vectors. Codex's published CI (`nproc=1`, `RAYON_NUM_THREADS=1` in its sweep step) cannot use multi-core Rayon speedup; our table explicitly separates 1-thread and 4-thread numbers.

#### Pairwise logistic loss + gradient and full linear pair

| Workload | Time (s) |
|---|---:|
| NumPy pair loss+grad (32 vectors, n=1146) | 0.323197 |
| Codex Rust day99_pair (32 vectors, n=1146) | 0.067444 |
| Our Rust nb_pair_obj_vec (4 threads) (32 vectors) | 0.160569 |
| Full linear pair NumPy (40 w on 1146x300, BLAS=1) | 0.453947 |
| Full linear pair Our Rust 1 thread (40 w on 1146x300) | 0.467168 |
| Full linear pair Our Rust 4 threads (40 w on 1146x300) | 0.220348 |

Notes: `nb_pair_obj_vec` allocates its gradient buffer per call and uses Rayon dispatch (overhead at small pair counts compared with Codex's simpler kernel), whereas the full linear objective (`Z @ w` and `Z.T @ ds`) is break-even on 1 thread (NumPy already calls BLAS `dgemv` in C!) and **2.06x faster on 4 Rust threads** vs NumPy restricted to BLAS=1 (`0.220s` vs `0.454s`).

#### Our pipeline's hot kernels (`our_kernels`: ScalePrep, Cox loss+grad, FISTA)

| `ScalePrep` config (fit on 916×155 synthetic, transform on 920×155) | NumPy fit (s) | Rust fit (s) | Fit speedup | NumPy transform (s) | Rust transform (s) | Transform speedup | Max abs diff |
|---|---:|---:|---:|---:|---:|---:|---:|
| #1 `{"rank_gauss": true, "flags": true, "clip_q": true, "zclip": null}` | 0.146896 | 0.004349 (1T) / 0.004236 (4T) | 33.78x / 34.68x | 0.117966 | 0.006433 (1T) / 0.003053 (4T) | 18.34x / 38.64x | 0.0 |
| #2 `{"rank_gauss": true, "flags": false, "clip_q": true, "zclip": 4.0}` | 0.136706 | 0.004192 (1T) / 0.004066 (4T) | 32.61x / 33.63x | 0.112413 | 0.006315 (1T) / 0.003002 (4T) | 17.8x / 37.45x | 0.0 |
| #3 `{"rank_gauss": false, "flags": true, "clip_q": true, "zclip": null}` | 0.103512 | 0.001934 (1T) / 0.001875 (4T) | 53.51x / 55.19x | 0.085429 | 0.001168 (1T) / 0.000833 (4T) | 73.11x / 102.59x | 8.88e-16 |

- **Cox Breslow loss+grad** (50 evaluations on `916×300`, `l2=1.5, l1=0.01`, 1 thread): NumPy `0.007750s` vs Rust 1T `0.016027s` (**0.48x** — i.e. **NumPy is ~2x faster** here!). Honest takeaway: for small matrices where NumPy groups risk sets via vectorized reverse-cumsum and evaluates `Z.T @ pull` through OpenBLAS SIMD `dgemv`, a 1-thread Rust loop is slower. Our Rust FFI accelerates `CoxBreslowRG` mainly through `ScalePrep` (RankGauss + missing flags) and pairwise kernels, not through a false claim about every Cox evaluation.
- **PairwiseElasticNet FISTA** (200 iterations on `916×155`, 217137 comparable pairs): NumPy `0.643399s` vs Rust 1T `0.526093s` (**1.22x**) and Rust 4T `0.528974s` (**1.22x**), with fitted `w` matching NumPy to max abs difference `6.94e-17` (machine precision — `1e-16` level!). Speedup is modest because the pair-accumulation inner loop in `nb_pairenet_fit` is serial and memory-bandwidth-bound.

### 7.2 Real-data benchmarks on Kaggle competition data (branch-gated CI, aggregate-only)

- Run: `benchmarks` workflow, job `real-data-bench` (run ID `50801023262`), runner `ubuntu-latest`.
- CPU: **AMD EPYC 7763 64-Core Processor**, `os.cpu_count()=4`, `sched_getaffinity=4` (`nproc` = 4 logical CPUs). Note: GitHub schedules each job on its own VM — this job ran on an AMD EPYC VM, whereas the synthetic microbenchmark above ran on an Intel Xeon VM. Compare times **within** each job, not raw seconds between different VMs.
- Package versions on this runner: Python `3.12.16`, NumPy `2.5.5`, SciPy `1.18.1`, scikit-learn `1.10.0`, XGBoost `3.4.1`, CatBoost `1.2.10`.
- Kaggle access: **read-only** download (`kagglehub.competition_download` via Codex `actions_compare.fetch` in an isolated subprocess). Credentials stored only in a private `0600` `KAGGLE_CONFIG_DIR/access_token` file (`umask(0o077)` = `0o77`, temp dir `0o700` outside repo, removed on exit). **Zero Kaggle submissions** were made by us; `submit_final`, `submit_boost` and `locate` were never called or executed. Only aggregate scalar statistics are recorded above / below; the regex guard verified zero 16-hex `USUBJID` tokens in the JSON.
- Data facts confirmed on runner: `train.csv` has **1146 rows, 100% `STUDYTYPE==2`** (`ST1=0`, `ST2=1146`). Public `test.csv` downloaded from the competition is Kaggle's tiny synthetic placeholder (our pipeline's `submission.csv` had `6` rows = that placeholder's row count; on Kaggle scoring Kaggle swaps in the hidden 920-patient test set).

#### 1) Our pipeline (`run_final_pipeline`) — comparison on identical folds & seeds (protocol in text)

Protocol: `quick=False`, `n_splits=5`, `seeds=(2026,)` (**1 fixed seed × 5 folds**, plus each pipeline's own full-train refits — 1 seed chosen to keep all 4 configs comfortably inside CI budget), `save_summary_csv=False`, fixed Variant 1 weights `trial={bio:0.45, core3:0.35, moh:0.20}` and `reg={fork:0.40, bio:0.35, core3:0.25}` (never tuned on OOF). Every `wall_s` below includes feature engineering and model fitting on identical folds/seeds.

| Config | Native `.so` | `mp_workers` (`spawn`) | Rayon threads / `NBC_THREADS` | Wall time (s) | Speedup vs reference | `used_fallback` | `out_dir` files |
|---|---|---:|---|---:|---|---|---|
| NumPy sequential (`numpy_sequential`) | off (`NBC_DISABLE_NATIVE=1`) | 1 | 1 / 1 (XGB, ET, CatBoost & BLAS all 1 thread) | 169.092 | 1.000x (baseline) | False | `submission.csv` only (True) |
| NumPy `spawn` pool (`numpy_spawn_pool`) | off (`NBC_DISABLE_NATIVE=1`) | 4 | 1 / 1 per worker | 77.621 | **2.178x** vs NumPy seq | False | `submission.csv` only (True) |
| Rust in `spawn` pool (`rust_spawn_pool`) | on | 4 | 1 / 1 per worker | 65.467 | **1.186x** vs NumPy pool; **2.583x** vs NumPy seq | False | `submission.csv` only (True) |
| Rust sequential + Rayon (`rust_sequential_rayon_pool`) | on | 1 | 4 / 4 (XGB, ET, CatBoost & Rayon 4 threads) | 90.020 | 1.878x vs NumPy seq (not like-for-like thread count: uses 4 threads in-process) | False | `submission.csv` only (True) |

Notes:
- **Multiprocessing (`spawn`) dominates scaling** on 4 vCPUs: NumPy sequential **169.1s** -> NumPy 4-worker `spawn` pool **77.6s** (**2.1784x**).
- **Rust FFI kernels add ~18.6% additional speedup (1.1857x)** inside the identical 4-worker pool (77.6s -> 65.5s), giving **2.5829x** combined over NumPy sequential. This is modest and expected: >80% of end-to-end time is fitting compiled C++ libraries (CatBoost/XGBoost) and sklearn `ExtraTreesRegressor` that are already native and already parallelised across workers, plus Python feature assembly.
- NumPy sequential, NumPy pool and Rust variants produce the **same registry predictions to 5+ decimals**: blend ST2 OOF proxy C is `0.640613` in all configs (Rust diff ≤ 3e-5 from L-BFGS-B trajectory floating-point differences on different matrix layouts).
- Note that `out_dir` in this CI job runs on a **6-row synthetic public `test.csv` placeholder** (`submission_shape_ok = [6, 2]`); only `train.csv` (1146 real registry patients) has real labels. On Kaggle scoring, Kaggle replaces `test.csv` with the hidden 920-patient set.

**ST2 registry proxy OOF Harrell C (5-fold on `train.csv` = 1146 `STUDYTYPE=2` patients — NOT trial C and NOT competition `0.5*C1+0.5*C2`):**

| Recipe / blend | ST2 registry proxy C (fixed weights) |
|---|---:|
| Our `bio` recipe | 0.651063 |
| Our `moh` recipe | 0.643469 |
| Our `fork` recipe | 0.631617 |
| Our `core3` recipe | 0.628481 |
| Our blend with fixed `reg_weights` (`fork:0.40, bio:0.35, core3:0.25`) | 0.640613 |

Compare these registry CV numbers (~0.63–0.65) with the public Kaggle trial claims of ~0.74–0.76 / LB 0.71 quoted by the original authors: they are **different metrics on different populations** (100% registry ST2 here vs trial ST1 on Kaggle's hidden LB), so they cannot be directly equated.

#### 2) Codex `predict_final` (`CHOICE=2`) and `variants`/`v2_boost` on real data

Split scheme for both: Codex's `StratifiedKFold(5, shuffle=True, random_state=299)` on the 1146 ST2 rows of `train.csv`. `variants` was loaded via AST allowlist (only `def rank_predict` and `def variants` — zero `submit_*` calls) from `day99_boost.ipynb`.

**Cross-recipe warning:** Codex `predict_final[:, CHOICE]`, Codex `v2_boost` and our 4-recipe blend are **different recipes**. Timings below are only compared like-for-like **within** the `predict_final` table (NumPy vs Rust rankfit on the same recipe/pool) or **within** the `variants` table (sequential vs pool on the same recipe).

- **Codex `predict_final[:, CHOICE]` (`predict_final_ch2`):** fold fit takes only `~0.71s` sequentially (`fit_only_sum_s = 3.575s` across all 5 folds). Sequential wall `3.683s`, 4-worker `spawn` pool wall `3.833s` (pool ratio `0.9609x` — **process-pool startup (~2–3s of Python/XGBoost/sklearn imports in fresh interpreters)** is larger than the ~3.6s total compute!). Same-pool `rankfit` backends give `wall = 3.71s` with Codex's Rust `rankfit` (`1.0332x`) and `wall = 3.813s` with our Rust `rankfit` (`1.0052x`). ST2 registry proxy OOF C is `0.638486` **identical to 6 decimals in all 4 variants** (`errors_count = 0` everywhere).

| Codex `variants` key (`day99_boost.ipynb` cell 9) | ST2 registry proxy OOF C (identical seq & pool, errors=0) |
|---|---:|
| `variants__aft_family` | 0.634471 |
| `variants__boost_family` | 0.637151 |
| `variants__cat_family` | 0.631692 |
| `variants__v2` | 0.638486 |
| `variants__v2_boost` | 0.641204 |
| `variants__xcox_family` | 0.638296 |

- **`variants` timing (different recipe — 54 returned keys from 48 XGB-Cox / XGB-AFT / CatBoost fits per fold):** sequential wall `14.633s` (`fit_only_sum_s = 14.615s`) vs 4-worker `spawn` pool wall `9.467s` -> **1.5457x**. Expected scaling is also bounded by scheduling 5 folds across 4 workers (2 waves: 4 folds then 1 fold -> max ideal compute ratio `5/2 = 2.5x` before spawn overhead).
- Cross-check `variants['v2']` vs `predict_final[:, CHOICE]` mean C diff: `0.0` (exact agreement — verifies our AST runner is faithful).

#### 3) Codex 77-configuration sweep: C FFI vs Rust/Rayon (`benchmark.py` via `rust_search.main`)

Same code, folds and 5 folds (`repeats=1`) in both columns; only `benchmark.measure` and `benchmark.rankfit` switch between C FFI (`metric.c`) and Rust FFI (`native_lib.rs` via `native_backend.enable_search()`), with `RAYON_NUM_THREADS=1` and `threadpool_limits(1)` in workers (matching Codex's CI convention — **no Rayon multi-thread speedup** here):

| Pool workers | Backend C (s) | Backend Rust (s) | Speedup Rust vs C | Max abs C diff across all 5×77 entries | Mean C over 77 configs (ST2 proxy) |
|---|---:|---:|---:|---:|---:|
| 4 | 24.132 | 21.938 | 1.1x | 0.0 | 0.62594 |
| 2 | 27.091 | 25.497 | 1.0625x | 0.0 | 0.62594 |

These full-sweep speedups (`1.06x`–`1.10x`) agree with Codex's own reported CI result (~`1.074x` on `nproc=1`): Harrell C and the small pairwise `rankfit` kernel are a tiny fraction of end-to-end model-search time, which is dominated by fitting sklearn Ridge/Huber/`ExtraTrees` and `HistGradientBoosting` — all of which are already compiled C/C++.

---

**Bottom line (honest summary):**
- Harrell C microbench speedups (~370x on 1 thread, ~945x on 4 threads vs Python loop; ~120x / ~300x vs NumPy) come from **O(n log n) Fenwick algorithm + Rust compilation**, not from parallel magic (Codex's own Rust is in the same ~1 ms class for 32 vectors).
- On real competition registry folds, our full pipeline runs in **~65s** with our Rust kernels inside a 4-worker `spawn` pool (vs **169s** NumPy sequential: **~2.6x combined**, of which **~2.2x** is `spawn` multiprocessing and **~1.19x** is our Rust kernels).
- Cross-pipeline timings compare **different recipes**. All CV Harrell C numbers computed on `train.csv` are **ST2 registry proxy** values (train is 100% `STUDYTYPE=2`), **never** trial C and **never** the `0.5*C(ST1)+0.5*C(ST2)` competition score, and were **never** used to tune blend weights.
