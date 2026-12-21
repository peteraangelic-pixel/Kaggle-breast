# Handoff / Audit Notes — Steps 2/3 (`novartis-breastcancer`)

Branch: `arena/926955cb-kaggle-breast` (base for Step 1 was `40e2a83`; Steps 2/3 code + CI + Step 3 results on branch).
**Status on Kaggle competition `novartis-breastcancer`: ZERO competition submissions made by this branch / this agent.**
Final Submissions (2 slots) are intentionally **not selected** — left for the user.

## 1. What is implemented and committed

- `src/novartis/recipes.py` — `_endday_series` clips `ENDDAY` at `upper=99` for landmark features while **preserving `<0` values (negative ENDDAY, used in `m_last_end` recency features) and NaN**. Verified bitwise/equality against untouched source when all `ENDDAY <= 99` in tests.
- `src/novartis/data.py` — `find_data_root` prioritizes official Kaggle competition mount `/kaggle/input/competitions/novartis-breastcancer` (also handles `/kaggle/input/novartis-breastcancer` and `rglob` fallback).
- `src/novartis/final_pipeline.py` — writes `submission.csv` in `sample_submission.csv` ID order when ID set & length match (falls back to `test.csv` ID order), `save_summary_csv=False` supported so notebook leaves only `submission.csv` in `/kaggle/working`.
- `scripts/build_notebook.py` — self-contained Kaggle notebook builder (`MODULE_ORDER` modules inlined into clean module namespaces + `native` module loading optional embedded Rust `.so` with automatic NumPy/SciPy fallback inside native helpers). Default `BLEND_VARIANT = 1`; `RUN_CELL` normalizes `1`, `2`, `"V1"`, `"V2"` and selects frozen weights (sum = 1.0 each):
  - **V1 (`BLEND_VARIANT = 1`)**: trial `{bio: 0.45, core3: 0.35, moh: 0.20}`, registry `{fork: 0.40, bio: 0.35, core3: 0.25}`; fits all 4 recipes (`bio`, `moh`, `core3`, `fork`).
  - **V2 (`BLEND_VARIANT = 2`)**: trial `{bio: 0.65, moh: 0.35}`, registry `{fork: 0.50, bio: 0.50}`; fits `{bio, moh, fork}` (skips `core3`, giving a trial blend with 0 event-count / `SPARSE` count features and diversification relative to V1).
  - Fail-loud `RUN_CELL`: **no `ast.Try`** wrapper (asserted by `verify_offline.py`), `assert used_fallback == False`, asserts all `EXPECTED_BLEND_KEYS` appear in `results["test_blend_parts"]` (V2's missing `core3` is expected by its own `EXPECTED_BLEND_KEYS` — see `tests/test_step23_guards.py`).
  - Initial format-only `0.5` `submission.csv` written to `OUT_DIR` at start is **never silently adopted on failure** (fail-loud asserts prevent Kaggle scoring of a failed run; after `VERIFY_CELL` only `submission.csv` remains in `/kaggle/working`).
- `scripts/verify_offline.py` — offline verifier used in CI and local `--build-only` on notebooks in `/tmp` / `$RUNNER_TEMP`: AST checks (required cells & knobs, fail-loud RUN cell `ast.Try` ban, `competition_sources` without secrets/network/`pip`/`competitions submit`), `py_compile` (tempdir), `symtable` name resolution, embedded `.so` base64+lzma decode == ELF64 and **SHA-256 match with `--so-bin`** (so only the CI-built `.so` on `ubuntu-22.04` without `target-cpu=native` is used), `kernel-metadata.json` checks (`enable_internet: false`, `enable_gpu: false`, `is_private: true`, `competition_sources: ["novartis-breastcancer"]`).
- `tests/test_step23_guards.py` — 9 tests (run in `rust-ci` `notebook-smoke` with `NBC_TEST_SO` pointing to the CI-built `.so`):
  1. `ENDDAY` `<=99` invariance and exact preservation of `<0` and `NaN` in recipes/views;
  2. `m_last_end` negative `ENDDAY` behavior preserved;
  3. weights-spy on `run_final_pipeline` / `domain_blend` for `BLEND_VARIANT` in `(1, 2, "V1", "V2")` — exact frozen weights and sums `1.0`, V2 never fits `core3`;
  4. end-to-end `BLEND_VARIANT=2` smoke on synthetic data with **6-row `placeholder=True` `test.csv`**;
  5. submission ID order aligned to `sample_submission.csv` when IDs/length match;
  6. `STEP 3 sensitivity` unit check on synthetic tables: masking affects only validation patients (`vai`) and only rows `QS1`/`QS2` with `QSDAY <= 99` or `VS` with `63 < VSTESTDAY <= 99`; training views `V_orig.iloc[tri]` used for fit remain unchanged; baseline scenario equals direct `benchmarks.real_data_bench._run_one_recipe_task` call for all 4 recipes.
- `scripts/step3_sensitivity.py` + `.github/workflows/step3-sensitivity.yml` — branch-guarded (`arena/926955cb-kaggle-breast`), `push` paths limited to `scripts/step3_sensitivity.py` and its own workflow file + `workflow_dispatch`. Downloads competition data **read-only** into a `0700` temp dir (`DAY99_KAGGLE_SECRET`/`KAGGLEBREAST`), scrubs all `KAGGLE*` env vars before spawning model workers (`spawn`, `threadpool_limits(1)`), cleans up temp files in `finally`, publishes only scalar aggregate JSON via Check Run `ci-sum-step3-sensitivity` (`scripts/ci_post_summary.py`).
- `.github/workflows/kaggle-submit.yml` — **strictly `on: workflow_dispatch` only** (no `push` trigger in committed file; branch guard `arena/926955cb-kaggle-breast` both in job `if` and inside `scripts/kaggle_gh_pipeline.py` which refuses network modes unless `GITHUB_ACTIONS == "true"` and `GITHUB_REF == refs/heads/arena/926955cb-kaggle-breast`). Default `mode` input is **`probe`** (read-only auth + `competition_get_submission_limits` + `competition_submissions` summary — pushes 0 kernels, makes 0 submissions). Other manual modes: `push_both_no_submit` (kernels pushed private, internet OFF, GPU OFF; **0 submissions**), `submit_v1`, `submit_v2`, `submit_both` (submissions **only** via `competition_submit_code` after kernel run `COMPLETE`, hard local budget `min(wanted, num_allowed_now)` capped at 2 per run, then `get_submission` polled to `COMPLETE` (`public_score`) or `ERROR`, honest `PENDING` if poll budget expires; no file submissions). Summary JSON is published via `ci-sum-kaggle-submit` even on cancellation (`if: always()`).

## 2. CI verification evidence (readable via GitHub API Check Runs — Azure log blobs are blocked in sandbox)

- **`rust-ci` run `50838596331` on commit `7399294`** — `build-rust` ✅, `notebook-smoke` ✅:
  - Built `libnovartis_rs.so` on `ubuntu-22.04` (no `target-cpu=native`).
  - Built embedded `.so` notebook in `$RUNNER_TEMP` (`scripts/build_notebook.py`) → `scripts/verify_offline.py` (`--so-bin`) **passed**.
  - `pytest -q tests/test_step23_guards.py` with `NBC_TEST_SO` set → **9 passed**.
  - `scripts/ci_nb_smoke.py` (nbclient native + spawn multiprocessing and `NBC_DISABLE_NATIVE=1` pure-Python fallback) → **passed** (locally `pred_corr_by_st` = 1.0 on synthetic ST1 and ST2; zero patient IDs printed).
- **Also locally before push**: `TMPDIR=/tmp /tmp/vpy/bin/python -m pytest -q tests/test_step23_guards.py` → `9 passed in 68.42s`; `scripts/kaggle_gh_pipeline.py --build-only --so ...` passed for both V1 (`BLEND_VARIANT=1`) and V2 (`BLEND_VARIANT=2`).
- **`step3-sensitivity` run `50838596565` on commit `7399294`** — `completed`, `success` in ~46 s (`total_step3_wall_s` = 46.43 s), Check Run `ci-sum-step3-sensitivity` with full aggregate JSON. Exact JSON copied into **`step3_sensitivity_results.json`** in repo root (aggregate scalars only; verified 0 16-hex tokens, 0 `USUBJID`).

## 3. Step 3 sensitivity on real ST2 (`train.csv`, N = 1146, 606 events, 100% `STUDYTYPE == 2`) — ST2 proxy, NOT LB / NOT ST1

Protocol: 5 folds, seed `2026`, fixed split over real ST2 patients, model fits always on `V_orig.iloc[tri]` (unmasked training feature views); only the validation patients' inputs (`QS1`/`QS2` rows with `QSDAY <= 99`, and/or `VS` rows with `63 < VSTESTDAY <= 99`) are removed **for `vai` before computing features**, and C is computed on all `vai` patients. Compared to `step1-audit` (`regW` pooled OOF `0.63990`), this job's base `oof_blend_regW` pooled is `0.6399` (same Python `3.11` / `ubuntu-22.04` environment — compare `deltas_vs_base` inside this job only).

Aggregate training measurement coverage:
- `QSDAY <= 99`: **890 / 1146 (77.661%)** patients have at least one `QS` row; 100% of `QS` rows in `train` have `QSDAY <= 99` (`QS` is post-baseline early window only).
- `63 < VSTESTDAY <= 99`: **814 / 1146 (71.03%)** patients have at least one late VS row in this window, representing **21.092%** of all `VS` rows.

Fold-mean Harrell C (`fold_sd` in parentheses) and pooled OOF (`oof` in square brackets) from `step3_sensitivity_results.json`:

| Model / blend | `base` | `no_QS_on_val` | `no_late_VS_on_val` | `no_QS_and_no_late_VS_on_val` |
|---|---|---|---|---|
| `bio` | 0.65279 (0.02116) [0.65095] | 0.65152 (-0.00127 Δ) | 0.65505 (+0.00226 Δ) | 0.65274 (-0.00005 Δ) |
| `core3` | 0.62878 (0.01543) [0.62757] | 0.62871 (-0.00006 Δ) | 0.63096 (+0.00219 Δ) | 0.63209 (+0.00331 Δ) |
| `fork` | 0.63205 (0.01457) [0.63066] | 0.63544 (+0.00339 Δ) | 0.63449 (+0.00244 Δ) | 0.63723 (+0.00518 Δ) |
| `moh` | 0.64519 (0.01998) [0.64334] | 0.64208 (-0.00311 Δ) | 0.64592 (+0.00073 Δ) | 0.64272 (-0.00247 Δ) |
| `oof_blend_regW` (`0.4 fork + .35 bio + .25 core3` in regW; weight keys per `real_data_bench`) | 0.64186 (0.01387) [0.63990] | 0.64323 (+0.00138 Δ) | 0.64398 (+0.00213 Δ) | 0.64444 (+0.00259 Δ) |
| `oof_blend_trialW` | 0.64635 (0.01493) [0.64502] | 0.64644 (+0.00009 Δ) | 0.64939 (+0.00304 Δ) | 0.64842 (+0.00207 Δ) |

Exact `deltas_vs_base` per metric (both `delta_fold_c_mean_vs_base` and `delta_fold_c_pooled_oof_vs_base`) are in `step3_sensitivity_results.json` → `step3_st2_sensitivity.deltas_vs_base`. Note: in the sensitivity script `oof_blend_regW` and `oof_blend_trialW` use the exact frozen weight formulas recorded in `regW_weights_formula` / `trialW_weights_formula` in that JSON.

Interpretation caveats (important!):
- Deltas are small (~±0.001–0.003 fold mean C for blends, well inside fold SD ~0.011–0.016 and 5-fold noise) and slightly positive when validation measurements are masked — ST2 scores on masked validation features are NOT hurt by dropping late VS or QS. This does **not** prove hidden `STUDYTYPE == 1` behavior: `train.csv` is 100% ST2 registry, `ST1` has 0 labeled patients in `train.csv`.
- Masking mechanism here (removing raw measurement rows in `QS`/`VS` windows for `vai` before feature engineering) differs from Codex's `experiments/codex_day99/sensitivity.py` (which NaN-ed precomputed feature columns). Do not directly equate numeric deltas with Codex's column-NaN sensitivity.
- `no_vs_after_63` slice in `final_pipeline._eval_slices` is a different concept (a subset of patients with no late VS rows — not a counterfactual masked-input model).
- All weights are frozen a priori — nothing was tuned on OOF.

## 4. Exact Kaggle state & why submissions are NOT made yet (user decision)

- Read-only probe (`workflow_dispatch` runs `50840798621`, `50841170972`, Check Run `ci-sum-kaggle-submit`) found:
  - `competition_get_submission_limits("novartis-breastcancer")` → `{"num_today": 2, "num_total": 2, "num_allowed_now": 1, "limited_by_total": false}`.
  - `competition_submissions("novartis-breastcancer")` showed lifetime only **2** submissions, both made earlier today (`2026-12-21`) by Codex Day99 (`ref=60214857` at `10:36:03` → `COMPLETE`, `public_score = 0.68`; `ref=60216270` at `11:11:27` → `COMPLETE`, `public_score = 0.69`). Neither came from this branch. So **2 of 3 daily submissions were already used**, leaving **1** (`num_allowed_now = 1`; Kaggle daily counts reset at **00:00 UTC**).
  - Earlier session notes claiming "0 submissions on Kaggle" were an unverified assumption and were superseded by the verified read-only probe.
- Run `50841830402` (`mode=push_both_no_submit`, commit `c7122b2`):
  - Authenticated OK (`kgat_token`); built and offline-verified V1 and V2 notebooks on CI (`ubuntu-22.04`, embedded CI `.so`, `verify_offline_ok: true` for both).
  - **Pushed two PRIVATE kernels on Kaggle** via `kernels_push(no_run=False)`: slug `novartis-st2-hybrid-v1` (`BLEND_VARIANT=1`) and slug `novartis-st2-clean-v2` (`BLEND_VARIANT=2`), both **version 1**, `is_private: true`, `enable_internet: false`, `enable_gpu: false`, `competition_sources: ["novartis-breastcancer"]` (`invalid_competition_sources_count: 0`, `kernel_push_ok: true` for both). This proves `kernels_push` works with `KAGGLEBREAST` on CI.
  - **Cancelled by us on user instruction ("narazie nie planuj wrzucac nic")** while the kernels were still running (`PUSHED_RUNNING`), **before any `competition_submit_code` call** (`intended_variants_for_submission: []`, `local_submit_budget_for_run: 0` in Check Run `ci-sum-kaggle-submit` on `c7122b2`; `submitted` never set for either). So **0 competition submissions were made** and `num_allowed_now` was left at `1`.
  - Consequence: those two private, unsubmitted kernel versions may have continued running to completion on Kaggle's servers (writing `submission.csv` only inside their private Kaggle output folders). They are **not submitted to the competition**.
- **Not yet verified live**: `competition_submit_code` itself has **never been called** by us — neither on the real competition nor for scoring on hidden ST1+ST2 test. Push of private kernels (`kernels_push`), `kernels_status` loop code, auth, limits and `competition_submissions` / `get_submission` are implemented (and `kernels_push` is CI-verified), but code-submission scoring via API remains unexecuted.

## 5. How to trigger manually later (user decision, `workflow_dispatch` only)

Workflow ID on GitHub: `462706960` (`kaggle-submit`, `.github/workflows/kaggle-submit.yml`, only `workflow_dispatch`).

```bash
# Read-only limits + recent submissions summary (0 kernels pushed, 0 submissions):
gh workflow run kaggle-submit.yml --ref arena/926955cb-kaggle-breast -f mode=probe
# (or by numeric ID: gh api -X POST repos/peteraangelic-pixel/Kaggle-breast/actions/workflows/462706960/dispatches -f ref=arena/926955cb-kaggle-breast -f "inputs[mode]=probe")

# Submit only V1 or only V2 as a code submission (checks num_allowed_now, max 1 in that run):
gh workflow run kaggle-submit.yml --ref arena/926955cb-kaggle-breast -f mode=submit_v1   # or submit_v2

# After daily limit reset (00:00 UTC), submit BOTH V1 and V2 as code submissions (uses 2 of 3):
gh workflow run kaggle-submit.yml --ref arena/926955cb-kaggle-breast -f mode=submit_both
```

Results appear in Check Run `ci-sum-kaggle-submit` (`ci_post_summary.py` posts via `api.github.com`, so results are readable even without access to Azure blob log URLs).
