#!/usr/bin/env python3
"""Branch-gated GitHub Actions Kaggle submission pipeline (NEVER runs in local sandbox in live mode).

Modes:
  * `--build-only` : builds both notebooks (V1 and V2) with an embedded Rust `.so` into a private `/tmp`
                     temp dir, writes `kernel-metadata.json` for each, runs `verify_offline.py` (AST,
                     competition_sources, no pip/network/submit, ELF64 + SHA-256 match of `.so`,
                     `py_compile` in tempdir, `outputs==[]`, hard RUN guards, `symtable` names) and
                     `kernel-metadata.json` checks — with ZERO network and ZERO Kaggle credentials.
  * live mode     : requires `GITHUB_REF == refs/heads/arena/926955cb-kaggle-breast`, reads secret
                    `KAGGLEBREAST` ONLY from env (never argv), writes `0600` credential files inside a
                    private `0700` mkdtemp dir in `/tmp`, removes raw secret env vars immediately,
                    pushes PRIVATE kernels (`is_private: true`, `enable_internet: false`,
                    `enable_gpu: false`, `competition_sources: ["novartis-breastcancer"]`) with
                    Save & Run All (`no_run=False`), waits for kernel `COMPLETE` before calling
                    `competition_submit_code(...)`, then polls `get_submission` until COMPLETE/ERROR
                    (never stops at PENDING/SCORING unless soft time budget runs out, and then reports
                    honest `"PENDING"` status!). Writes aggregate-only summary JSON atomically so an
                    `if: always()` CI step can publish it via Check Runs. Final Submissions selection
                    is left to the user. Logs and summaries NEVER contain patient IDs, USUBJID, rows
                    or credentials.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.umask(0o077)

REPO = Path(__file__).resolve().parents[1]
SRC_DIR = REPO / "src"
SCRIPTS_DIR = REPO / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

COMP_SLUG = "novartis-breastcancer"
ALLOWED_BRANCH_REF = "refs/heads/arena/926955cb-kaggle-breast"

VARIANT_SPECS = {
    "V1": {
        "variant_num": 1,
        "kernel_slug": "novartis-st2-hybrid-v1",
        "title": "Novartis ST2 Hybrid V1",
        "trial_weights": {"bio": 0.45, "core3": 0.35, "moh": 0.20},
        "reg_weights": {"fork": 0.40, "bio": 0.35, "core3": 0.25},
    },
    "V2": {
        "variant_num": 2,
        "kernel_slug": "novartis-st2-clean-v2",
        "title": "Novartis ST2 Clean V2",
        "trial_weights": {"bio": 0.65, "moh": 0.35},
        "reg_weights": {"fork": 0.50, "bio": 0.50},
    },
}

HEX16_OR_32_RE = re.compile(r"[0-9A-Fa-f]{64}|[0-9A-Fa-f]{32}|[0-9A-Fa-f]{16}")
URL_RE = re.compile(r"https?://\S+")


def redact(text: str | None, max_len: int = 240) -> str:
    if not text:
        return ""
    s = str(text)
    s = URL_RE.sub("<URL>", s)
    s = HEX16_OR_32_RE.sub("<REDACTED>", s)
    s = " ".join(s.split())
    return s[:max_len]


def write_summary_atomic(path: Path, summary: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700) if str(path.parent).startswith("/tmp") else None
    raw = json.dumps(summary, indent=2, sort_keys=True)
    # Guard: never allow 16-hex tokens or raw secret patterns into the public summary JSON.
    if HEX16_OR_32_RE.search(raw):
        raise RuntimeError("Summary contains 16-hex token — refusing to write!")
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
        os.chmod(tmp, 0o600)
    except Exception:
        os.unlink(str(tmp))
        raise
    os.replace(tmp, path)


def kernel_metadata_for(variant_key: str, owner: str) -> tuple[dict, str]:
    spec = VARIANT_SPECS[variant_key]
    code_fname = f"novartis_submission_{variant_key.lower()}.ipynb"
    meta = {
        "id": f"{owner}/{spec['kernel_slug']}",
        "title": spec["title"],
        "code_file": code_fname,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_internet": False,
        "enable_gpu": False,
        "dataset_sources": [],
        "competition_sources": [COMP_SLUG],
        "kernel_sources": [],
    }
    return meta, code_fname


def build_and_verify_both(so_path: Path, out_base_dir: Path, owner_for_meta: str, summary: dict) -> dict[str, Path]:
    """Builds both `.ipynb` files and `kernel-metadata.json` in private subdirs under `out_base_dir`,
    running `verify_offline.py` CLI (AST/ELF/py_compile/guards/symtable/metadata) on each."""
    import subprocess
    import build_notebook as bnb

    if not Path(so_path).is_file():
        raise FileNotFoundError("Required Rust .so path does not exist")
    so_bytes = Path(so_path).read_bytes()
    if so_bytes[:4] != b"\x7fELF" or len(so_bytes) < 64 or so_bytes[4] != 2:
        raise RuntimeError(".so is not a 64-bit ELF binary")

    folders: dict[str, Path] = {}
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE") and k not in ("KAGGLEBREAST", "DAY99_KAGGLE_SECRET")}

    for vk in ("V1", "V2"):
        vdir = out_base_dir / vk.lower()
        vdir.mkdir(parents=True, exist_ok=True)
        os.chmod(vdir, 0o700)
        meta, code_fname = kernel_metadata_for(vk, owner_for_meta)
        ipynb_path = vdir / code_fname
        meta_path = vdir / "kernel-metadata.json"

        bnb.build(ipynb_path, so_path=Path(so_path), embed_so=True)
        nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
        # Rewrite BLEND_VARIANT knob in the CONFIG cell (exactly one config cell contains it).
        target_num = VARIANT_SPECS[vk]["variant_num"]
        found_cfg = 0
        for c in nb.get("cells", []):
            if c.get("cell_type") != "code":
                continue
            c["outputs"] = []
            c["execution_count"] = None
            s = "".join(c["source"]) if isinstance(c["source"], list) else str(c["source"])
            if "BLEND_VARIANT = 1" in s and "QUICK =" in s:
                s2 = s.replace("BLEND_VARIANT = 1", f"BLEND_VARIANT = {target_num}", 1)
                c["source"] = s2
                found_cfg += 1
        if found_cfg != 1:
            raise RuntimeError(f"Expected exactly 1 CONFIG cell with BLEND_VARIANT=1, found {found_cfg}")

        # Strictly confirm CONFIG_CELL knob now reads the expected value and RUN_CELL untouched.
        nb_text_sources = [
            ("".join(c["source"]) if isinstance(c["source"], list) else str(c["source"]))
            for c in nb.get("cells", []) if c.get("cell_type") == "code"
        ]
        assert any(f"BLEND_VARIANT = {target_num}" in s and "QUICK =" in s for s in nb_text_sources), (
            f"BLEND_VARIANT knob not set to {target_num} for {vk}"
        )

        ipynb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
        os.chmod(ipynb_path, 0o600)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.chmod(meta_path, 0o600)

        # Run the standalone verify_offline.py CLI with --metadata and --so-bin (CI-built ELF SHA-256 match).
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "verify_offline.py"),
             "--ipynb", str(ipynb_path),
             "--metadata", str(meta_path),
             "--so-bin", str(so_path)],
            env=clean_env, capture_output=True, text=True, timeout=120,
        )
        vrec = summary["variants"].setdefault(vk, {})
        vrec["verify_offline_ok"] = (proc.returncode == 0)
        vrec["expected_trial_weights"] = VARIANT_SPECS[vk]["trial_weights"]
        vrec["expected_reg_weights"] = VARIANT_SPECS[vk]["reg_weights"]
        vrec["kernel_is_private"] = True
        vrec["kernel_internet"] = False
        vrec["kernel_gpu"] = False
        if proc.returncode != 0:
            vrec["verify_offline_log_redacted"] = redact(proc.stdout + "\n" + proc.stderr, 800)
            write_summary_atomic(summary["_out_path"], summary)
            raise RuntimeError(f"verify_offline.py failed for {vk} (details in summary log_redacted)")

        folders[vk] = vdir
        print(f"[build-verify] {vk} notebook + metadata passed offline checks (variant={target_num}).", flush=True)

    write_summary_atomic(summary["_out_path"], summary)
    return folders


# ---------------------------------------------------------------------------
# Live Kaggle API part (runs ONLY inside GitHub Actions on our branch)
# ---------------------------------------------------------------------------

def _status_name(st) -> str:
    if st is None:
        return "UNKNOWN"
    nm = getattr(st, "name", None)
    if nm:
        return str(nm).upper()
    s = str(st).upper()
    for tok in ("COMPLETE", "ERROR", "SCORING", "PENDING", "RUNNING", "QUEUED"):
        if s == tok or s.endswith("." + tok) or s.endswith(" " + tok):
            return tok
    return s[:40]


def setup_kaggle_api_from_secret(tmp_root: Path):
    """Create 0600 credential files in private 0700 dir inside tmp_root (umask 077 already on),
    load KaggleApi ONLY AFTER pointing KAGGLE_CONFIG_DIR to it, then purge raw secret env vars."""
    secret = (os.environ.get("KAGGLEBREAST") or os.environ.get("DAY99_KAGGLE_SECRET") or "").strip()
    if not secret:
        raise RuntimeError("Secret KAGGLEBREAST is empty on runner")

    kg_cfg = tmp_root / "kg_cfg"
    kg_cfg.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(kg_cfg, 0o700)

    # Normalize secret format without ever printing it:
    sec = secret
    if sec.startswith('"'):
        try:
            sec = str(json.loads(sec))
        except Exception:
            pass

    # Remove KAGGLEBREAST raw env variable EARLY (after extracting values into locals that never go into env/logs).
    token_for_file = None
    kaggle_json_data = None

    if sec.startswith("{"):
        obj = json.loads(sec)
        if "username" in obj and "key" in obj:
            kaggle_json_data = {"username": str(obj["username"]), "key": str(obj["key"])}
        elif "token" in obj or "api_token" in obj:
            token_for_file = str(obj.get("token", obj.get("api_token")))
        else:
            raise RuntimeError("Unsupported JSON shape for KAGGLEBREAST")
    elif sec.startswith("KGAT_"):
        token_for_file = sec
    else:
        # Bare legacy key: user associated with this competition account in existing Codex fetch code:
        kaggle_json_data = {"username": "petersharps", "key": sec}

    # Purge secret variables from os.environ so child processes never inherit the raw secret.
    for k in ("KAGGLEBREAST", "DAY99_KAGGLE_SECRET", "KAGGLE_KEY", "KAGGLE_USERNAME", "KAGGLE_API_TOKEN"):
        os.environ.pop(k, None)

    # Purge any credentials from home ~/.kaggle via KAGGLE_CONFIG_DIR isolation:
    os.environ["KAGGLE_CONFIG_DIR"] = str(kg_cfg)

    if token_for_file:
        # kagglesdk's get_access_token_from_env() accepts KAGGLE_API_TOKEN pointing to an existing file path!
        tok_path = kg_cfg / "access_token"
        tok_path.write_text(token_for_file, encoding="utf-8")
        os.chmod(tok_path, 0o600)
        os.environ["KAGGLE_API_TOKEN"] = str(tok_path)
        token_for_file = None  # drop local reference

    if kaggle_json_data:
        kj = kg_cfg / "kaggle.json"
        kj.write_text(json.dumps(kaggle_json_data), encoding="utf-8")
        os.chmod(kj, 0o600)
        kaggle_json_data = None

    # Import KaggleApi AFTER setting KAGGLE_CONFIG_DIR, and also pin class config paths explicitly.
    from kaggle.api.kaggle_api_extended import KaggleApi
    KaggleApi.config_dir = str(kg_cfg)
    KaggleApi.config = str(kg_cfg / "kaggle.json")

    api = KaggleApi()
    api.authenticate()
    # Token is now held inside `api.config_values['token']` only — drop the token path pointer from env too.
    os.environ.pop("KAGGLE_API_TOKEN", None)
    owner = api.get_config_value("username")
    if not owner:
        # Fallback for access-token config where config_values has CONFIG_NAME_USER:
        owner = getattr(api, "config_values", {}).get("username")
    if not owner:
        raise RuntimeError("Could not determine authenticated Kaggle username via API")
    print("[auth] Authenticated to Kaggle API successfully (username kept out of public logs).", flush=True)
    return api, str(owner)


def run_live(so_path: Path, summary_path: Path, poll_minutes: float, submit_order: list[str]) -> int:
    summary = {
        "summary_type": "kaggle_gh_actions_submission_aggregate_only",
        "branch_ref": ALLOWED_BRANCH_REF,
        "started_unix": int(time.time()),
        "mode": "LIVE_GITHUB_ACTIONS",
        "competition_slug": COMP_SLUG,
        "limits_before": None,
        "variants": {},
        "honesty_notes": (
            "Status COMPLETE + public_score = public leaderboard score from Kaggle scoring of that submission. "
            "PENDING/SCORING = submitted and still awaiting/finishing scoring (NO leaderboard score yet). "
            "ST2 CV results on train.csv are ST2 registry proxy (100% STUDYTYPE==2), NOT C(ST1) or LB. "
            "Final Submissions (2 slots) are intentionally LEFT FOR THE USER to select on Kaggle."
        ),
    }
    summary["_out_path"] = str(summary_path)
    write_summary_atomic(summary_path, summary)

    tmp_root = Path(tempfile.mkdtemp(prefix="kgsub_priv_", dir="/tmp"))
    os.chmod(tmp_root, 0o700)
    t_all = time.time()
    exit_code = 0

    try:
        api, owner = setup_kaggle_api_from_secret(tmp_root)

        # 1. Limits BEFORE any submission
        try:
            lim = api.competition_get_submission_limits(COMP_SLUG)
            summary["limits_before"] = {
                "num_today": int(getattr(lim, "num_today", 0) or 0),
                "num_total": int(getattr(lim, "num_total", 0) or 0),
                "num_allowed_now": int(getattr(lim, "num_allowed_now", 0) or 0),
            }
            print(f"[limits] Daily remaining allowance reported by API: {summary['limits_before']['num_allowed_now']} "
                  f"(num_today={summary['limits_before']['num_today']}, num_total={summary['limits_before']['num_total']}).", flush=True)
        except Exception as exc_l:
            summary["limits_before_error"] = type(exc_l).__name__
            print(f"[limits] Could not read submission limits ({type(exc_l).__name__}); continuing cautiously.", flush=True)
        write_summary_atomic(summary_path, summary)
        local_submit_budget = int(summary["limits_before"]["num_allowed_now"]) if summary["limits_before"] is not None else 2
        local_submit_budget = max(0, min(2, local_submit_budget))
        submitted_count = 0

        # 2. Build & verify BOTH notebooks + metadata BEFORE touching Kaggle kernels or submitting
        folders = build_and_verify_both(so_path, tmp_root / "builds", owner, summary)

        # 3. Push PRIVATE kernels (Save & Run All, no_run=False) — NO submissions yet!
        for vk in submit_order:
            vrec = summary["variants"].setdefault(vk, {})
            if summary["limits_before"] is not None and summary["limits_before"]["num_allowed_now"] < 1:
                vrec["skipped_reason"] = "num_allowed_now_zero_before_submit"
                continue
            try:
                t_p = time.time()
                resp = api.kernels_push(folder=str(folders[vk]), no_run=False)
                p_err = str(getattr(resp, "error", "") or "").strip()
                inv_comp = list(getattr(resp, "invalid_competition_sources", None) or [])
                vrec["kernel_push_wall_s"] = round(time.time() - t_p, 1)
                vrec["invalid_competition_sources_count"] = len(inv_comp)
                vrec["kernel_version"] = int(getattr(resp, "version_number", 0) or 0)
                if p_err or inv_comp:
                    vrec["kernel_push_ok"] = False
                    vrec["kernel_push_error_redacted"] = redact(p_err, 240)
                    print(f"[kernel-push] {vk}: Kaggle reported error/invalid sources; skipping submission for {vk}.", flush=True)
                else:
                    vrec["kernel_push_ok"] = True
                    vrec["kernel_state"] = "PUSHED_RUNNING"
                    print(f"[kernel-push] {vk}: pushed private kernel (version={vrec['kernel_version']}); Save & Run All started.", flush=True)
            except Exception as exc_p:
                vrec["kernel_push_ok"] = False
                vrec["kernel_push_error_type"] = type(exc_p).__name__
                vrec["kernel_push_error_redacted"] = redact(str(exc_p), 240)
                vrec["kernel_state"] = "PUSH_FAILED"
                print(f"[kernel-push] {vk}: push raised {type(exc_p).__name__}.", flush=True)
            write_summary_atomic(summary_path, summary)

        # 4. Poll kernels until COMPLETE; submit each kernel IMMEDIATELY once its own run reaches COMPLETE
        kernel_wait_deadline = time.time() + 90 * 60  # 90 min budget for public kernel runs
        kernels_pending = {vk: True for vk in submit_order if summary["variants"].get(vk, {}).get("kernel_push_ok")}
        poll_round = 0
        while kernels_pending and time.time() < kernel_wait_deadline:
            poll_round += 1
            time.sleep(25)
            for vk in list(kernels_pending.keys()):
                vrec = summary["variants"][vk]
                kernel_ref_full = f"{owner}/{VARIANT_SPECS[vk]['kernel_slug']}"
                try:
                    st_resp = api.kernels_status(kernel_ref_full)
                    sname = _status_name(getattr(st_resp, "status", None))
                except Exception as exc_s:
                    # Do not crash polling on transient API glitches; record error type only
                    vrec["last_status_poll_error_type"] = type(exc_s).__name__
                    continue

                vrec["last_kernel_status"] = sname
                if sname == "COMPLETE":
                    vrec["kernel_state"] = "COMPLETE"
                    kernels_pending.pop(vk, None)
                    print(f"[kernel-poll] {vk}: kernel run COMPLETE (notebook passed hard fail-loud assertions on Kaggle!).", flush=True)

                    if submitted_count >= 2 or local_submit_budget < 1:
                        vrec["submitted"] = False
                        vrec["skipped_reason"] = "local_daily_budget_guard_exhausted"
                        print(f"[submit] {vk}: skipped by local daily budget guard (limit protection).", flush=True)
                        write_summary_atomic(summary_path, summary)
                        continue

                    # Submit ONLY after COMPLETE!
                    try:
                        msg = f"{vk} ({ 'trial bio .45 / core3 .35 / moh .20' if vk == 'V1' else 'trial bio .65 / moh .35; registry fork .50 / bio .50' })"
                        msg = msg[:90]
                        sub_resp = api.competition_submit_code(
                            file_name="submission.csv",
                            message=msg,
                            competition=COMP_SLUG,
                            kernel=kernel_ref_full,
                            kernel_version=int(vrec.get("kernel_version") or 0),
                            quiet=False,
                        )
                        ref = getattr(sub_resp, "ref", None)
                        ref_int = int(ref) if (ref is not None and str(ref).strip() != "") else None
                        if ref_int is not None and ref_int > 0:
                            submitted_count += 1
                            local_submit_budget -= 1
                            vrec["submitted"] = True
                            vrec["submission_ref"] = int(ref_int)
                            vrec["submission_status"] = "PENDING"
                            vrec["public_score"] = None
                            print(f"[submit] {vk}: submitted to {COMP_SLUG} via competition_submit_code (ref={ref_int}); status=PENDING.", flush=True)
                        else:
                            vrec["submitted"] = False
                            vrec["submission_submit_error_redacted"] = redact(getattr(sub_resp, "message", ""), 240)
                            print(f"[submit] {vk}: competition_submit_code returned non-positive ref; NOT confirmed submitted.", flush=True)
                    except Exception as exc_sub:
                        vrec["submitted"] = False
                        vrec["submission_submit_error_type"] = type(exc_sub).__name__
                        vrec["submission_submit_error_redacted"] = redact(str(exc_sub), 240)
                        print(f"[submit] {vk}: competition_submit_code raised {type(exc_sub).__name__} (message redacted in summary).", flush=True)
                    write_summary_atomic(summary_path, summary)

                elif sname in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED") or sname.startswith("CANCEL"):
                    vrec["kernel_state"] = sname
                    fm = getattr(st_resp, "failure_message", "") or ""
                    vrec["kernel_failure_redacted"] = redact(str(fm), 240)
                    vrec["submitted"] = False
                    kernels_pending.pop(vk, None)
                    print(f"[kernel-poll] {vk}: kernel run ended with {sname} — NOT submitting to Kaggle (limit protected).", flush=True)
                    write_summary_atomic(summary_path, summary)
                else:
                    if poll_round % 4 == 1:
                        print(f"[kernel-poll] {vk}: still running ({sname}); elapsed={round(time.time() - t_all, 1)}s.", flush=True)

        for vk, _ in kernels_pending.items():
            vrec = summary["variants"][vk]
            vrec["kernel_state"] = "KERNEL_RUN_TIMEOUT_UNSUBMITTED"
            vrec["submitted"] = False
        write_summary_atomic(summary_path, summary)

        # 5. Poll competition submissions via get_submission until COMPLETE or ERROR
        # (never mistake PENDING/SCORING for a result — report honestly if budget ends while pending)
        sub_deadline = time.time() + float(poll_minutes) * 60
        unresolved = {
            vk for vk in submit_order
            if summary["variants"].get(vk, {}).get("submitted") and summary["variants"][vk].get("submission_status") != "COMPLETE"
        }
        last_overall_poll = 0.0
        while unresolved and time.time() < sub_deadline:
            time.sleep(30)
            now = time.time()
            do_log = (now - last_overall_poll) >= 120
            if do_log:
                last_overall_poll = now
            for vk in sorted(list(unresolved)):
                vrec = summary["variants"][vk]
                ref = vrec.get("submission_ref")
                if not ref:
                    unresolved.discard(vk)
                    continue
                try:
                    sub = api.get_submission(int(ref))
                except Exception as exc_g:
                    vrec["last_get_submission_error_type"] = type(exc_g).__name__
                    continue
                sname = _status_name(getattr(sub, "status", None))
                vrec["submission_status"] = sname
                if sname == "COMPLETE":
                    raw_score = getattr(sub, "public_score", None)
                    try:
                        pscore = float(raw_score) if raw_score is not None and str(raw_score).strip() != "" else None
                    except Exception:
                        pscore = None
                    vrec["public_score"] = pscore
                    unresolved.discard(vk)
                    print(f"[sub-poll] {vk}: submission COMPLETE! public_score={pscore}", flush=True)
                elif sname == "ERROR":
                    vrec["submission_error_redacted"] = redact(getattr(sub, "error_description", ""), 240)
                    vrec["public_score"] = None
                    unresolved.discard(vk)
                    print(f"[sub-poll] {vk}: submission ERROR on Kaggle scoring (details redacted in Check Run summary).", flush=True)
                else:
                    if do_log:
                        print(f"[sub-poll] {vk}: status={sname} (waiting for actual LB score; elapsed={round((now - t_all) / 60.0, 1)} min).", flush=True)
            write_summary_atomic(summary_path, summary)

        for vk in unresolved:
            vrec = summary["variants"][vk]
            # Honest: still pending if no COMPLETE/ERROR arrived before soft budget end.
            vrec["submission_status"] = vrec.get("submission_status") if vrec.get("submission_status") in ("PENDING", "SCORING") else "PENDING"
            vrec["poll_budget_note"] = "Still pending when workflow poll budget elapsed — check submission page later."
        summary["total_wall_s"] = round(time.time() - t_all, 1)
        summary["finished_or_budget_end"] = True
        write_summary_atomic(summary_path, summary)

        any_scored = any(v.get("submission_status") == "COMPLETE" and v.get("public_score") is not None for v in summary["variants"].values())
        return 0 if any_scored else (0 if any(v.get("submitted") for v in summary["variants"].values()) else 1)
    except Exception as exc:
        summary["fatal_error_type"] = type(exc).__name__
        summary["fatal_error_redacted"] = redact(str(exc), 240)
        summary["total_wall_s"] = round(time.time() - t_all, 1)
        write_summary_atomic(summary_path, summary)
        print(f"[fatal] Kaggle pipeline aborted with {type(exc).__name__} (details redacted in summary).", flush=True)
        return 2
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Branch-gated Kaggle push+submit pipeline (CI only in live mode).")
    ap.add_argument("--so", type=Path, required=True, help="Path to CI-built libnovartis_rs.so (ELF64)")
    ap.add_argument("--summary-json", type=Path, default=Path("/tmp/kaggle_submit_summary.json"))
    ap.add_argument("--build-only", action="store_true",
                    help="Local /tmp build + verify_offline ONLY (no network, no secrets)")
    ap.add_argument("--owner", default="dryrun-owner", help="Dummy owner used in kernel-metadata during --build-only")
    ap.add_argument("--poll-minutes", type=float, default=210.0,
                    help="Max minutes to poll submissions after kernel COMPLETE in live mode")
    args = ap.parse_args(argv)

    os.umask(0o077)
    if args.build_only:
        tmp_root = Path(tempfile.mkdtemp(prefix="kgsub_buildonly_", dir="/tmp"))
        os.chmod(tmp_root, 0o700)
        try:
            out_sum = tmp_root / "summary.json"
            summary = {
                "summary_type": "kaggle_build_only_local_verification",
                "variants": {},
            }
            # build_and_verify_both reads summary['_out_path'] for incremental updates:
            summary["_out_path"] = str(out_sum)
            folders = build_and_verify_both(Path(args.so), tmp_root / "builds", args.owner, summary)
            for vk, vdir in folders.items():
                expected_names = {f"novartis_submission_{vk.lower()}.ipynb", "kernel-metadata.json"}
                assert {p.name for p in vdir.iterdir()} == expected_names, (
                    f"Unexpected files in {vk} build folder: {[p.name for p in vdir.iterdir()]}"
                )
                summary["variants"][vk]["folder_files_count"] = len(list(vdir.iterdir()))
            summary.pop("_out_path", None)
            summary["build_only_success"] = True
            args.summary_json.parent.mkdir(parents=True, exist_ok=True)
            args.summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
            print("BUILD-ONLY VERIFICATION PASSED for V1 and V2 (zero network, zero secrets).")
            return 0
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    # Live mode — hard branch gate:
    if os.environ.get("GITHUB_REF", "") != ALLOWED_BRANCH_REF:
        print(f"REFUSING live Kaggle mode: GITHUB_REF is '{os.environ.get('GITHUB_REF')}' (expected {ALLOWED_BRANCH_REF}).")
        return 3
    return run_live(Path(args.so), args.summary_json, float(args.poll_minutes), ["V1", "V2"])


if __name__ == "__main__":
    sys.exit(main())
