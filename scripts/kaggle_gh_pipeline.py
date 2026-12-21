#!/usr/bin/env python3
"""Branch-gated GitHub Actions Kaggle pipeline for `novartis-breastcancer` (NEVER live in sandbox).

Modes:
  * `--build-only` (zero network, zero secrets — safe locally):
      builds V1 (`BLEND_VARIANT = 1`) and V2 (`BLEND_VARIANT = 2`) notebooks embedding the given
      Rust `.so` into a private `0700` mkdtemp dir under `/tmp`, writes `kernel-metadata.json`
      (`is_private: true`, `enable_internet: false`, `enable_gpu: false`,
      `competition_sources: ["novartis-breastcancer"]`), and runs `scripts/verify_offline.py` CLI
      (`--metadata`, `--so-bin` SHA-256/ELF match, AST guards, RUN_CELL fail-loud `ast.Try` ban, etc.).
  * `--probe-only` (CI branch only, READ-ONLY Kaggle API — 0 kernels pushed, 0 submissions):
      authenticates with `KAGGLEBREAST` via `0600` files in a `0700` dir, calls
      `competition_get_submission_limits("novartis-breastcancer")` and records aggregate integer
      limits + outcome in summary JSON.
  * default LIVE mode (CI branch `arena/926955cb-kaggle-breast` only):
      builds + offline-verifies BOTH notebooks BEFORE touching Kaggle, pushes both PRIVATE kernels
      with `enable_internet: false`, `enable_gpu: false` (Save & Run All, `no_run=False`), waits for
      kernel `COMPLETE` (polls exact `owner/slug/<version>` of our pushed version), and ONLY THEN calls
      `competition_submit_code(file_name="submission.csv", competition="novartis-breastcancer",
      kernel="<owner>/<slug>", kernel_version=<int>)` subject to strict daily-limit protection
      (at most 2 submissions from this run, never exceeding API `num_allowed_now`).
      Polls `get_submission(ref)` to `COMPLETE` (`public_score`) or `ERROR` (`error_description`
      classified into fixed safe strings only), or honestly reports `"PENDING"` if soft budget ends.
      Never calls `competition_submit` (file upload), `submit_final`, `submit_boost`, `locate`.
      Never selects Final Submissions (left to user). Writes aggregate-only summary JSON atomically
      so `if: always()` CI step can publish it via Check Run `ci-sum-kaggle-submit` (Azure log blobs
      are unreachable from sandbox, so Check Runs are our verified channel!).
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
BRANCH_NAME = "arena/926955cb-kaggle-breast"

# Overall wall-clock budget inside GitHub's hard 360-minute runner cap:
# Workflow job timeout-minutes: 350; bash `timeout 338m` (338 min) on the live python call.
# From pipeline start: up to 85 min for Save & Run All kernels (typical: ~10–30 min each),
# leaving >= 220 min of polling budget for `get_submission` scoring on hidden test.
TOTAL_PIPELINE_BUDGET_S = 320 * 60
KERNEL_RUN_WAIT_MAX_S = 85 * 60
KERNEL_RUN_MIN_SUB_RESERVE_S = 200 * 60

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

HEX_GUARD_RE = re.compile(r"(?:[0-9A-Fa-f]{16}){1,4}")
TOKEN_PREFIX_RE = re.compile(r"KGAT_[A-Za-z0-9]+")
URL_RE = re.compile(r"https?://\S+")


def redact(text: object, max_len: int = 200) -> str:
    """Best-effort string sanitizer for NON-HTTP-body text (fixed local validation messages)."""
    if text is None:
        return ""
    s = str(text)
    s = TOKEN_PREFIX_RE.sub("<TOKEN>", s)
    s = URL_RE.sub("<URL>", s)
    s = HEX_GUARD_RE.sub("<REDACTED_HEX>", s)
    s = " ".join(s.split())
    return s[:max_len]


def classify_exc(exc: BaseException) -> dict:
    """Return ONLY safe structured metadata (fixed categories, never raw response text or URLs)."""
    etype = type(exc).__name__
    status_code = None
    body = ""
    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            if getattr(resp, "status_code", None) is not None:
                status_code = int(resp.status_code)
        except Exception:
            status_code = None
        try:
            raw_t = str(getattr(resp, "text", "") or "")[:12000]
            body = raw_t.lower()
        except Exception:
            body = ""
    b_low = body
    msg_low = str(exc).lower()

    reason = "unknown"
    if status_code == 400:
        if "non-versioned" in b_low:
            reason = "http_400_non_versioned_dataset"
        elif "code" in b_low and ("competition" in b_low or "notebook" in b_low) and ("only" in b_low or "code competition" in b_low):
            reason = "http_400_competition_submission_type_restriction"
        elif "failed_precondition" in b_low:
            reason = "http_400_failed_precondition"
        else:
            reason = "http_400_bad_request"
    elif status_code == 401:
        reason = "http_401_unauthorized_or_expired_token"
    elif status_code == 403:
        if "kernelsessions.get" in b_low or "kernelsessions.get" in msg_low:
            reason = "http_403_permission_kernelsessions_get"
        elif "competitions.participate" in b_low:
            reason = "http_403_permission_competitions_participate"
        elif "rules" in b_low or "accept" in b_low or "phone" in b_low:
            reason = "http_403_rules_or_account_verification_required"
        else:
            reason = "http_403_forbidden_permission_or_rules"
    elif status_code == 404:
        reason = "http_404_not_found"
    elif status_code == 409:
        reason = "http_409_conflict"
    elif status_code == 429:
        reason = "http_429_rate_limited"
    elif status_code is not None and 500 <= status_code < 600:
        reason = f"http_{status_code}_server_error"
    elif status_code is not None:
        reason = f"http_{status_code}_client_error"
    elif isinstance(exc, TimeoutError) or "timeout" in msg_low:
        reason = "timeout"
    elif isinstance(exc, ValueError):
        # Client-side metadata / validation ValueErrors from kaggle_api_extended have fixed safe messages.
        reason = f"value_error:{redact(str(exc), 160)}"
    else:
        reason = etype
    return {"exception_class": etype, "http_status": status_code, "reason_class": reason}


def write_summary_atomic(path: Path, summary: dict) -> None:
    """Atomically write summary JSON (strips internal `_`-prefixed fields; hard hex16/32/64 + token guard)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_summary = {k: v for k, v in summary.items() if not str(k).startswith("_")}
    raw = json.dumps(clean_summary, indent=2, sort_keys=True, ensure_ascii=True)
    if TOKEN_PREFIX_RE.search(raw) or HEX_GUARD_RE.search(raw):
        raise RuntimeError("Summary JSON contains token or >=16 consecutive hex chars — refusing to write!")
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
        os.chmod(tmp, 0o600)
    except BaseException:
        try:
            os.unlink(str(tmp))
        except OSError:
            pass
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
    """Builds V1 & V2 with BLEND_VARIANT set explicitly to 1 and 2, runs verify_offline.py CLI on each."""
    import subprocess
    import build_notebook as bnb

    so_path = Path(so_path)
    if not so_path.is_file():
        raise FileNotFoundError("Required Rust .so path does not exist")
    so_bytes = so_path.read_bytes()
    if so_bytes[:4] != b"\x7fELF" or len(so_bytes) < 64 or so_bytes[4] != 2:
        raise RuntimeError(".so is not a 64-bit ELF binary")

    folders: dict[str, Path] = {}
    clean_env = {
        k: v for k, v in os.environ.items()
        if not k.startswith("KAGGLE") and k not in ("KAGGLEBREAST", "DAY99_KAGGLE_SECRET")
    }

    for vk in ("V1", "V2"):
        vdir = Path(out_base_dir) / vk.lower()
        vdir.mkdir(parents=True, exist_ok=True)
        os.chmod(vdir, 0o700)
        meta, code_fname = kernel_metadata_for(vk, owner_for_meta)
        ipynb_path = vdir / code_fname
        meta_path = vdir / "kernel-metadata.json"

        bnb.build(ipynb_path, so_path=so_path, embed_so=True)
        nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
        target_num = int(VARIANT_SPECS[vk]["variant_num"])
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
            raise RuntimeError(f"Expected exactly 1 CONFIG cell with 'BLEND_VARIANT = 1', found {found_cfg}")

        srcs = [
            ("".join(c["source"]) if isinstance(c["source"], list) else str(c["source"]))
            for c in nb.get("cells", []) if c.get("cell_type") == "code"
        ]
        if not any(f"BLEND_VARIANT = {target_num}" in s and "QUICK =" in s for s in srcs):
            raise RuntimeError(f"BLEND_VARIANT knob not set to {target_num} for {vk}")

        ipynb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
        os.chmod(ipynb_path, 0o600)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.chmod(meta_path, 0o600)

        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "verify_offline.py"),
             "--ipynb", str(ipynb_path),
             "--metadata", str(meta_path),
             "--so-bin", str(so_path)],
            env=clean_env, capture_output=True, text=True, timeout=120,
        )
        vrec = summary["variants"].setdefault(vk, {})
        vrec["verify_offline_ok"] = (proc.returncode == 0)
        vrec["blend_variant_in_config"] = target_num
        vrec["expected_trial_weights"] = dict(VARIANT_SPECS[vk]["trial_weights"])
        vrec["expected_reg_weights"] = dict(VARIANT_SPECS[vk]["reg_weights"])
        vrec["weights_sum_trial"] = round(sum(VARIANT_SPECS[vk]["trial_weights"].values()), 6)
        vrec["weights_sum_reg"] = round(sum(VARIANT_SPECS[vk]["reg_weights"].values()), 6)
        vrec["kernel_is_private"] = True
        vrec["kernel_internet"] = False
        vrec["kernel_gpu"] = False
        if proc.returncode != 0:
            vrec["verify_offline_rc"] = int(proc.returncode)
            vrec["verify_offline_log_redacted"] = redact((proc.stdout or "") + "\n" + (proc.stderr or ""), 600)
            write_summary_atomic(summary["_out_path"], summary)
            raise RuntimeError(f"verify_offline.py failed for {vk}")

        folders[vk] = vdir
        print(f"[build-verify] {vk} notebook + metadata passed offline checks (BLEND_VARIANT={target_num}).", flush=True)

    write_summary_atomic(summary["_out_path"], summary)
    return folders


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
    """Create 0600 credentials in private 0700 dir, authenticate via KaggleApi, purge secret env vars."""
    secret = (os.environ.get("KAGGLEBREAST") or os.environ.get("DAY99_KAGGLE_SECRET") or "").strip()
    if not secret:
        raise RuntimeError("Secret KAGGLEBREAST is empty on runner")

    kg_cfg = Path(tmp_root) / "kg_cfg"
    kg_cfg.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(kg_cfg, 0o700)

    sec = secret
    if sec.startswith('"'):
        try:
            sec = str(json.loads(sec))
        except Exception:
            pass

    token_for_file = None
    kaggle_json_data = None
    auth_kind = "unknown"

    if sec.startswith("{"):
        obj = json.loads(sec)
        if "username" in obj and "key" in obj:
            kaggle_json_data = {"username": str(obj["username"]), "key": str(obj["key"])}
            auth_kind = "legacy_json"
        elif "token" in obj or "api_token" in obj:
            token_for_file = str(obj.get("token", obj.get("api_token"))).strip()
            auth_kind = "token_json"
        else:
            raise RuntimeError("Unsupported JSON shape for KAGGLEBREAST")
    elif sec.startswith("KGAT_"):
        token_for_file = sec
        auth_kind = "kgat_token"
    else:
        # Legacy bare key — username matches proven Codex fetch code in experiments/codex_day99/actions_compare.py.
        kaggle_json_data = {"username": "petersharps", "key": sec}
        auth_kind = "legacy_bare_key"

    # Purge secret variables from os.environ so nothing inherits raw secrets.
    for k in ("KAGGLEBREAST", "DAY99_KAGGLE_SECRET", "KAGGLE_KEY", "KAGGLE_USERNAME", "KAGGLE_API_TOKEN"):
        os.environ.pop(k, None)
    sec = ""
    secret = ""

    os.environ["KAGGLE_CONFIG_DIR"] = str(kg_cfg)

    if token_for_file:
        # kagglesdk get_access_token_from_env() checks: if os.environ["KAGGLE_API_TOKEN"] is an existing
        # file path, it reads token string from that file (verified in kaggle_env.py).
        tok_path = kg_cfg / "access_token"
        tok_path.write_text(token_for_file, encoding="utf-8")
        os.chmod(tok_path, 0o600)
        os.environ["KAGGLE_API_TOKEN"] = str(tok_path)
        token_for_file = ""

    if kaggle_json_data:
        kj = kg_cfg / "kaggle.json"
        kj.write_text(json.dumps(kaggle_json_data), encoding="utf-8")
        os.chmod(kj, 0o600)
        kaggle_json_data = None

    from kaggle.api.kaggle_api_extended import KaggleApi
    KaggleApi.config_dir = str(kg_cfg)
    KaggleApi.config = str(kg_cfg / "kaggle.json")

    api = KaggleApi()
    api.authenticate()
    # Drop KAGGLE_API_TOKEN (path pointer) from process env too; token now lives in api.config_values['token'].
    os.environ.pop("KAGGLE_API_TOKEN", None)
    owner = api.get_config_value("username") or getattr(api, "config_values", {}).get("username")
    if not owner:
        raise RuntimeError("Authenticated to Kaggle API but could not obtain username")
    print(f"[auth] Kaggle API authentication OK (mode={auth_kind}); username kept out of logs/JSON.", flush=True)
    return api, str(owner), auth_kind


def _read_limits_dict(api) -> dict:
    lim = api.competition_get_submission_limits(COMP_SLUG)
    out = {
        "num_today": int(getattr(lim, "num_today", 0) or 0),
        "num_total": int(getattr(lim, "num_total", 0) or 0),
        "num_allowed_now": int(getattr(lim, "num_allowed_now", 0) or 0),
    }
    if hasattr(lim, "limited_by_total"):
        try:
            out["limited_by_total"] = bool(getattr(lim, "limited_by_total"))
        except Exception:
            pass
    return out


def run_probe(summary_path: Path) -> int:
    summary = {
        "summary_type": "kaggle_readonly_probe_aggregate_only",
        "branch_ref": ALLOWED_BRANCH_REF,
        "started_unix": int(time.time()),
        "pushed_kernels": 0,
        "submitted_count": 0,
    }
    summary["_out_path"] = str(summary_path)
    write_summary_atomic(summary_path, summary)
    tmp_root = Path(tempfile.mkdtemp(prefix="kgprobe_priv_", dir="/tmp"))
    os.chmod(tmp_root, 0o700)
    try:
        api, _owner, auth_kind = setup_kaggle_api_from_secret(tmp_root)
        summary["auth_ok"] = True
        summary["auth_kind"] = auth_kind
        summary["limits"] = _read_limits_dict(api)
        try:
            subs = api.competition_submissions(COMP_SLUG, page_number=1, page_size=20) or []
            recs = []
            for it in list(subs)[:15]:
                if it is None:
                    continue
                sname = _status_name(getattr(it, "status", None))
                psc = None
                if sname == "COMPLETE":
                    raw_ps = getattr(it, "public_score", None)
                    try:
                        psc = float(raw_ps) if raw_ps is not None and str(raw_ps).strip() != "" else None
                    except Exception:
                        psc = None
                dt_raw = getattr(it, "date", None)
                dt_s = redact(str(dt_raw), 40) if dt_raw is not None else ""
                rec = {
                    "ref": int(getattr(it, "ref", 0) or 0),
                    "date": dt_s,
                    "status": sname,
                    "public_score": psc,
                    "file_name": redact(getattr(it, "file_name", ""), 60),
                    "description_redacted": redact(getattr(it, "description", ""), 120),
                }
                recs.append(rec)
            summary["recent_submissions"] = recs
        except BaseException as exc_cs:
            summary["recent_submissions_error"] = classify_exc(exc_cs)
        summary["probe_ok"] = True
        write_summary_atomic(summary_path, summary)
        print(f"[probe] Read-only limits OK: {summary['limits']}. Pushed 0 kernels, submitted 0.", flush=True)
        return 0
    except BaseException as exc:
        summary["probe_ok"] = False
        summary["error"] = classify_exc(exc)
        write_summary_atomic(summary_path, summary)
        print(f"[probe] Read-only probe failed with safe category: {summary['error']['reason_class']}.", flush=True)
        return 1
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def run_live(so_path: Path, summary_path: Path, submit_order: list[str], submit_variants: set[str]) -> int:
    summary = {
        "summary_type": "kaggle_gh_actions_submission_aggregate_only",
        "branch_ref": ALLOWED_BRANCH_REF,
        "started_unix": int(time.time()),
        "mode": "LIVE_GITHUB_ACTIONS_PRIVATE_KERNELS_AND_OPTIONAL_CODE_SUBMISSIONS",
        "intended_variants_for_submission": sorted(submit_variants),
        "competition_slug": COMP_SLUG,
        "limits_before": None,
        "limits_after": None,
        "variants": {},
        "honesty_notes": (
            "Status COMPLETE + public_score = Kaggle Public Leaderboard score of that code submission. "
            "PENDING/SCORING = submitted and not yet scored on LB (NO score yet). "
            "ST2 CV metrics on train.csv (100% STUDYTYPE==2) are registry-proxy ST2 CV, NOT C(ST1) and NOT LB. "
            "Final Submissions (2 slots) are intentionally LEFT FOR THE USER to select on Kaggle."
        ),
    }
    summary["_out_path"] = str(summary_path)
    write_summary_atomic(summary_path, summary)

    tmp_root = Path(tempfile.mkdtemp(prefix="kgsub_priv_", dir="/tmp"))
    os.chmod(tmp_root, 0o700)
    t_all = time.time()
    overall_deadline = t_all + TOTAL_PIPELINE_BUDGET_S

    try:
        api, owner, auth_kind = setup_kaggle_api_from_secret(tmp_root)
        summary["auth_ok"] = True
        summary["auth_kind"] = auth_kind

        # 1. Read daily limits BEFORE any submission (read-only)
        try:
            summary["limits_before"] = _read_limits_dict(api)
            print(f"[limits] Before: {summary['limits_before']}", flush=True)
        except BaseException as exc_l:
            summary["limits_before_error"] = classify_exc(exc_l)
            print(f"[limits] Limits read failed ({summary['limits_before_error']['reason_class']}); defaulting local cap to <=2.", flush=True)
        write_summary_atomic(summary_path, summary)

        n_wanted = len(submit_variants)
        if summary["limits_before"] is not None:
            local_submit_budget = max(0, min(n_wanted, int(summary["limits_before"]["num_allowed_now"])))
        else:
            local_submit_budget = min(n_wanted, 2)
        summary["local_submit_budget_for_run"] = local_submit_budget

        # 2. Build & verify BOTH notebooks (offline AST, SHA-256 of .so, metadata flags, fail-loud RUN guards)
        # BEFORE pushing any kernel or submitting anything.
        folders = build_and_verify_both(Path(so_path), tmp_root / "builds", owner, summary)
        summary["both_variants_offline_verified"] = True
        write_summary_atomic(summary_path, summary)

        # 3. Push PRIVATE kernels (Save & Run All, no_run=False; is_private/enable_internet/enable_gpu all False/True as designed).
        # Pushing a kernel costs ZERO competition submissions.
        for vk in submit_order:
            vrec = summary["variants"].setdefault(vk, {})
            try:
                t_p = time.time()
                resp = api.kernels_push(folder=str(folders[vk]), timeout=None, acc=None, no_run=False)
                p_err = str(getattr(resp, "error", "") or "").strip()
                inv_comp = list(getattr(resp, "invalid_competition_sources", None) or [])
                vrec["kernel_push_wall_s"] = round(time.time() - t_p, 1)
                vrec["invalid_competition_sources_count"] = len(inv_comp)
                vn = getattr(resp, "version_number", None)
                vrec["kernel_version"] = int(vn) if vn is not None else 0
                if p_err or inv_comp:
                    vrec["kernel_push_ok"] = False
                    vrec["kernel_push_error_redacted"] = redact(p_err, 160) if p_err else "invalid_competition_sources"
                    vrec["kernel_state"] = "PUSH_REJECTED"
                    print(f"[kernel-push] {vk}: push rejected/invalid sources -> will NOT submit {vk}.", flush=True)
                else:
                    vrec["kernel_push_ok"] = True
                    vrec["kernel_state"] = "PUSHED_RUNNING"
                    print(f"[kernel-push] {vk}: pushed private kernel version={vrec['kernel_version']} (Save & Run All started, internet=False).", flush=True)
            except BaseException as exc_p:
                vrec["kernel_push_ok"] = False
                vrec["kernel_push_error"] = classify_exc(exc_p)
                vrec["kernel_state"] = "PUSH_FAILED"
                print(f"[kernel-push] {vk}: push raised {type(exc_p).__name__} (reason_class={vrec['kernel_push_error']['reason_class']}).", flush=True)
            write_summary_atomic(summary_path, summary)

        # 4. Poll pushed kernels until COMPLETE on their exact version, then submit via competition_submit_code ONLY!
        kernel_wait_deadline = min(t_all + KERNEL_RUN_WAIT_MAX_S, overall_deadline - KERNEL_RUN_MIN_SUB_RESERVE_S)
        kernels_pending = {vk: True for vk in submit_order if summary["variants"].get(vk, {}).get("kernel_push_ok")}
        submitted_count = 0
        poll_round = 0

        while kernels_pending and time.time() < kernel_wait_deadline and time.time() < overall_deadline:
            poll_round += 1
            time.sleep(20)
            for vk in list(kernels_pending.keys()):
                vrec = summary["variants"][vk]
                slug_full = f"{owner}/{VARIANT_SPECS[vk]['kernel_slug']}"
                ver = int(vrec.get("kernel_version") or 0)
                status_target = f"{slug_full}/{ver}" if ver >= 1 else slug_full
                try:
                    st_resp = api.kernels_status(status_target)
                    sname = _status_name(getattr(st_resp, "status", None))
                    vrec.pop("last_kernel_poll_error", None)
                except BaseException as exc_s:
                    vrec["last_kernel_poll_error"] = classify_exc(exc_s)
                    continue

                vrec["last_kernel_status"] = sname
                if sname == "COMPLETE":
                    vrec["kernel_state"] = "COMPLETE"
                    kernels_pending.pop(vk, None)
                    print(f"[kernel-poll] {vk}: kernel COMPLETE (passed fail-loud RUN & VERIFY assertions on Kaggle!).", flush=True)

                    if vk not in submit_variants:
                        vrec["submitted"] = False
                        vrec["skipped_reason"] = "not_in_selected_submission_variants_for_this_mode"
                        print(f"[submit] {vk}: NOT submitted (mode pushes kernels only for {vk}).", flush=True)
                        write_summary_atomic(summary_path, summary)
                        continue
                    if submitted_count >= 2 or submitted_count >= n_wanted or local_submit_budget < 1:
                        vrec["submitted"] = False
                        vrec["skipped_reason"] = "local_daily_limit_budget_guard_insufficient_num_allowed_now"
                        print(f"[submit] {vk}: NOT submitted — local daily limit budget guard (num_allowed_now insufficient).", flush=True)
                        write_summary_atomic(summary_path, summary)
                        continue

                    # Submit EXCLUSIVELY as code submission via competition_submit_code:
                    msg = (
                        "Arena Step2/3 V1 (trial bio.45 core3.35 moh.20; reg fork.40 bio.35 core3.25)" if vk == "V1"
                        else "Arena Step2/3 V2 (trial bio.65 moh.35; reg fork.50 bio.50)"
                    )[:90]
                    try:
                        sub_resp = api.competition_submit_code(
                            file_name="submission.csv",
                            message=msg,
                            competition=COMP_SLUG,
                            kernel=slug_full,
                            kernel_version=ver if ver >= 1 else None,
                            quiet=True,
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
                            print(f"[submit] {vk}: competition_submit_code OK (submission_ref={ref_int}); polling LB status.", flush=True)
                        else:
                            vrec["submitted"] = False
                            vrec["submit_result_note"] = redact(getattr(sub_resp, "message", ""), 120)
                            print(f"[submit] {vk}: competition_submit_code returned non-positive ref; treated as NOT submitted.", flush=True)
                    except BaseException as exc_sub:
                        vrec["submitted"] = False
                        vrec["submission_submit_error"] = classify_exc(exc_sub)
                        print(f"[submit] {vk}: competition_submit_code error reason_class={vrec['submission_submit_error']['reason_class']} (HTTP {vrec['submission_submit_error']['http_status']}).", flush=True)
                    write_summary_atomic(summary_path, summary)

                elif sname in ("ERROR",) or sname.startswith("CANCEL"):
                    vrec["kernel_state"] = sname
                    vrec["kernel_failure_redacted"] = redact(getattr(st_resp, "failure_message", ""), 160)
                    vrec["submitted"] = False
                    kernels_pending.pop(vk, None)
                    print(f"[kernel-poll] {vk}: kernel ended with {sname} — NOT submitting (limit protected).", flush=True)
                    write_summary_atomic(summary_path, summary)
                else:
                    if poll_round % 3 == 1:
                        print(f"[kernel-poll] {vk}: {sname} (elapsed {round((time.time() - t_all) / 60.0, 1)} min).", flush=True)

        for vk in list(kernels_pending.keys()):
            vrec = summary["variants"][vk]
            vrec["kernel_state"] = "KERNEL_RUN_TIMEOUT_UNSUBMITTED"
            vrec["submitted"] = False
        summary["submitted_count"] = submitted_count
        write_summary_atomic(summary_path, summary)

        # 5. Poll competition submissions via get_submission until COMPLETE (public_score) or ERROR.
        # Never report PENDING/SCORING as a score; report honest PENDING if budget ends first.
        sub_deadline = min(overall_deadline, time.time() + KERNEL_RUN_MIN_SUB_RESERVE_S)
        unresolved = {
            vk for vk in submit_order
            if summary["variants"].get(vk, {}).get("submitted") and summary["variants"][vk].get("submission_status") != "COMPLETE"
        }
        last_log = 0.0
        while unresolved and time.time() < sub_deadline:
            time.sleep(25)
            now = time.time()
            do_log = (now - last_log) >= 180
            if do_log:
                last_log = now
            for vk in sorted(list(unresolved)):
                vrec = summary["variants"][vk]
                ref = vrec.get("submission_ref")
                if not ref:
                    unresolved.discard(vk)
                    continue
                try:
                    sub = api.get_submission(int(ref))
                    vrec.pop("last_get_submission_error", None)
                except BaseException as exc_g:
                    vrec["last_get_submission_error"] = classify_exc(exc_g)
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
                    vrec["submission_error_redacted"] = redact(getattr(sub, "error_description", ""), 200)
                    vrec["public_score"] = None
                    unresolved.discard(vk)
                    print(f"[sub-poll] {vk}: submission ERROR on Kaggle scoring.", flush=True)
                else:
                    if do_log:
                        print(f"[sub-poll] {vk}: status={sname} (waiting for LB score; elapsed={round((now - t_all) / 60.0, 1)} min).", flush=True)
            write_summary_atomic(summary_path, summary)

        for vk in unresolved:
            vrec = summary["variants"][vk]
            st_prev = str(vrec.get("submission_status") or "PENDING")
            vrec["submission_status"] = st_prev if st_prev in ("PENDING", "SCORING") else "PENDING"
            vrec["poll_budget_note"] = "Still pending when workflow poll budget elapsed (query submission_ref later)."

        try:
            summary["limits_after"] = _read_limits_dict(api)
        except BaseException as exc_la:
            summary["limits_after_error"] = classify_exc(exc_la)

        summary["submitted_count"] = sum(1 for v in summary["variants"].values() if v.get("submitted"))
        summary["scored_count"] = sum(
            1 for v in summary["variants"].values() if v.get("submission_status") == "COMPLETE" and v.get("public_score") is not None
        )
        summary["total_wall_s"] = round(time.time() - t_all, 1)
        summary["finished_or_budget_end"] = True
        write_summary_atomic(summary_path, summary)
        print(f"[done] finished summary: submitted={summary['submitted_count']}, scored={summary['scored_count']}, wall_s={summary['total_wall_s']}.", flush=True)
        # Return 0 when submissions were cleanly submitted (scored or pending in Kaggle queue) or pipeline logic completed.
        return 0

    except BaseException as exc:
        summary["fatal_error"] = classify_exc(exc)
        summary["total_wall_s"] = round(time.time() - t_all, 1)
        try:
            write_summary_atomic(summary_path, summary)
        except Exception as e2:
            print(f"[fatal] summary write also failed: {type(e2).__name__}", flush=True)
        print(f"[fatal] Pipeline aborted: {summary['fatal_error']['reason_class']}", flush=True)
        return 2
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Branch-gated Kaggle code-submission pipeline (live/probe ONLY in GitHub Actions CI).")
    ap.add_argument("--so", type=Path, default=None, help="Path to CI-built libnovartis_rs.so (ELF64)")
    ap.add_argument("--summary-json", type=Path, default=Path("/tmp/kaggle_submit_summary.json"))
    ap.add_argument("--build-only", action="store_true", help="Local /tmp build + verify_offline ONLY (zero network, zero secrets)")
    ap.add_argument("--probe-only", action="store_true", help="CI branch READ-ONLY auth + limits probe (0 kernels pushed, 0 submissions)")
    ap.add_argument("--owner", default="dryrun-owner", help="Dummy owner used in kernel-metadata during --build-only")
    ap.add_argument("--variants", default="V1,V2", choices=["none", "V1", "V2", "V1,V2"],
                    help="Live mode variants to SUBMIT (order = push order). 'none' = push both kernels, submit ZERO.")
    args = ap.parse_args(argv)

    os.umask(0o077)
    if args.build_only:
        tmp_root = Path(tempfile.mkdtemp(prefix="kgsub_buildonly_", dir="/tmp"))
        os.chmod(tmp_root, 0o700)
        try:
            summary = {"summary_type": "kaggle_build_only_local_verification", "variants": {}}
            summary["_out_path"] = str(tmp_root / "summary.json")
            if not args.so:
                raise SystemExit("--so is required for --build-only")
            folders = build_and_verify_both(Path(args.so), tmp_root / "builds", args.owner, summary)
            for vk, vdir in folders.items():
                expected_names = {f"novartis_submission_{vk.lower()}.ipynb", "kernel-metadata.json"}
                assert {p.name for p in vdir.iterdir()} == expected_names
            summary["build_only_success"] = True
            args.summary_json.parent.mkdir(parents=True, exist_ok=True)
            args.summary_json.write_text(
                json.dumps({k: v for k, v in summary.items() if not k.startswith("_")}, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            print("BUILD-ONLY VERIFICATION PASSED for V1 and V2 (zero network, zero secrets).")
            return 0
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    # All Kaggle-network modes require explicit branch gate:
    if os.environ.get("GITHUB_REF", "") != ALLOWED_BRANCH_REF or os.environ.get("GITHUB_ACTIONS", "") != "true":
        print(
            f"REFUSING Kaggle API mode outside GitHub Actions on {ALLOWED_BRANCH_REF} "
            f"(GITHUB_REF={os.environ.get('GITHUB_REF')!r}, GITHUB_ACTIONS={os.environ.get('GITHUB_ACTIONS')!r})."
        )
        return 3

    if args.probe_only:
        return run_probe(Path(args.summary_json))

    if not args.so:
        print("--so is required for live submission mode", flush=True)
        return 4
    if args.variants == "none":
        order, sub_vars = ["V1", "V2"], set()
    elif args.variants == "V1":
        order, sub_vars = ["V1"], {"V1"}
    elif args.variants == "V2":
        order, sub_vars = ["V2"], {"V2"}
    else:
        order, sub_vars = ["V1", "V2"], {"V1", "V2"}
    return run_live(Path(args.so), Path(args.summary_json), order, sub_vars)


if __name__ == "__main__":
    sys.exit(main())
