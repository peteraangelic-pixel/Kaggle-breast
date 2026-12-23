#!/usr/bin/env python3
"""GitHub Actions runner for bench_v1 (private, offline, non-submitting Kaggle script kernel).

Hard guarantees:
- NEVER calls any competition submit method (checked statically and never imported/called here).
- Pushes a PRIVATE script kernel (`is_private=True`, `enable_internet=False`, `enable_gpu=False`) with
  `competition_sources=["novartis-breastcancer"]` and `dataset_sources=["leoprovorov/survivalpfn-v01-offline"]`.
- Downloads ONLY `bench_results.json` (aggregate benchmark metrics written by bench_v1.py).
- Re-validates that JSON before emitting anything into GHA outputs / Check Run summaries:
  no USUBJID, no per-patient arrays, no prediction vectors, scalar leaves only.
- Reads Kaggle secret ONLY from env `KAGGLEBREAST` at the very start, writes 0600 creds under 0700 dir,
  and purges secret variables from `os.environ` before touching anything else.
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import shutil
import time
from pathlib import Path

COMP_SLUG = "novartis-breastcancer"
KERNEL_SLUG = "novartis-bench-v1-agg"
KERNEL_TITLE = "Novartis Bench V1 Agg"
PFN_DATASET = "leoprovorov/survivalpfn-v01-offline"

OUT_DIR = Path("/tmp/bench_gh")
REPORT_PATH = OUT_DIR / "report.txt"
RESULTS_JSON_PATH = OUT_DIR / "results_validated.json"

RE_HEX = re.compile(r"(?<![0-9A-Za-z])[0-9a-f]{16,64}(?![0-9A-Za-z])")


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def clean_env_secrets() -> None:
    for k in ("KAGGLEBREAST", "DAY99_KAGGLE_SECRET", "KAGGLE_KEY", "KAGGLE_USERNAME", "KAGGLE_API_TOKEN"):
        os.environ.pop(k, None)


def auth_kaggle_from_env(tmp_root: Path):
    """Self-contained equivalent of setup_kaggle_api_from_secret; purges env secrets early."""
    secret = (os.environ.get("KAGGLEBREAST") or os.environ.get("DAY99_KAGGLE_SECRET") or "").strip()
    if not secret:
        raise RuntimeError("secret_missing")
    kg_cfg = Path(tmp_root) / "kg_cfg"
    kg_cfg.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(kg_cfg, 0o700)

    token_for_file = None
    kaggle_json_data = None
    sec = secret
    if sec.startswith('"'):
        try:
            sec = str(json.loads(sec))
        except Exception:
            pass
    if sec.startswith("{"):
        obj = json.loads(sec)
        if "username" in obj and "key" in obj:
            kaggle_json_data = {"username": str(obj["username"]), "key": str(obj["key"])}
        elif "token" in obj or "api_token" in obj:
            token_for_file = str(obj.get("token", obj.get("api_token"))).strip()
    elif sec.startswith("KGAT_"):
        token_for_file = sec
    else:
        kaggle_json_data = {"username": "petersharps", "key": sec}

    clean_env_secrets()
    os.environ["KAGGLE_CONFIG_DIR"] = str(kg_cfg)
    if token_for_file:
        tok_path = kg_cfg / "access_token"
        tok_path.write_text(token_for_file, encoding="utf-8")
        os.chmod(tok_path, 0o600)
        os.environ["KAGGLE_API_TOKEN"] = str(tok_path)
    if kaggle_json_data:
        kj = kg_cfg / "kaggle.json"
        kj.write_text(json.dumps(kaggle_json_data), encoding="utf-8")
        os.chmod(kj, 0o600)

    from kaggle.api.kaggle_api_extended import KaggleApi

    KaggleApi.config_dir = str(kg_cfg)
    KaggleApi.config = str(kg_cfg / "kaggle.json")
    api = KaggleApi()
    api.authenticate()
    os.environ.pop("KAGGLE_API_TOKEN", None)
    owner = api.get_config_value("username") or getattr(api, "config_values", {}).get("username")
    if not owner:
        raise RuntimeError("no_username_from_auth")
    return api, str(owner)


def status_name(st) -> str:
    if st is None:
        return "UNKNOWN"
    nm = getattr(st, "name", None)
    if nm:
        return str(nm).upper()
    s = str(st).upper()
    for tok in ("COMPLETE", "ERROR", "SCORING", "PENDING", "RUNNING", "QUEUED", "CANCELLED"):
        if s == tok or s.endswith("." + tok) or s.endswith(" " + tok):
            return tok
    return s[:20]


def safe_exc_class(exc: BaseException) -> str:
    et = type(exc).__name__
    code = None
    r = getattr(exc, "response", None)
    if r is not None:
        try:
            code = getattr(r, "status_code", None)
        except Exception:
            code = None
    if isinstance(code, int):
        return f"{et}_http{code}"[:60]
    return et[:60]


def static_preflight(source_path: Path) -> dict:
    src = source_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden_names = {
        "competition_submit", "competition_submit_code", "competition_submit_rules",
        "submit_final", "to_csv", "to_parquet",
    }
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute):
                if f.attr in forbidden_names or "competition_submit" in f.attr or "submit_final" in f.attr:
                    bad.append(f"attr_call:{f.attr}")
            elif isinstance(f, ast.Name):
                if f.id in forbidden_names or "competition_submit" in f.id:
                    bad.append(f"name_call:{f.id}")
    if bad:
        raise RuntimeError(f"forbidden_calls_in_bench:{bad[:5]}")
    if "/kaggle/working/bench_results.json" not in src:
        raise RuntimeError("missing_expected_default_output_path")
    if 'os.environ.get("BENCH_SELFTEST", "0")' not in src:
        raise RuntimeError("unexpected_selftest_default_flag")
    return {"ast_ok": True, "bytes": len(src.encode("utf-8"))}


FORBIDDEN_JSON_KEYS = {
    "usubjid", "usubjids", "oof", "oof_store", "oof_pred", "predictions", "preds",
    "patient_ids", "submission", "submission_csv", "competition_submit",
}


def validate_results(obj) -> tuple[bool, str]:
    if not isinstance(obj, dict):
        return False, "root_not_dict"
    if obj.get("selftest") is not False:
        return False, "selftest_not_false_or_missing"

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if str(k).lower() in FORBIDDEN_JSON_KEYS:
                    raise ValueError(f"key_{k}"[:40])
                walk(v)
        elif isinstance(o, list):
            if len(o) > 200:
                raise ValueError("list_too_long")
            for v in o:
                walk(v)
        elif o is None or isinstance(o, (bool, int)):
            return
        elif isinstance(o, float):
            if not math.isfinite(o):
                raise ValueError("nonfinite_float")
        elif isinstance(o, str):
            if len(o) > 600 or len(o) < 0:
                raise ValueError("string_too_long")
        else:
            raise ValueError("bad_leaf_type")

    try:
        walk(obj)
    except ValueError as ve:
        return False, str(ve)[:50]
    blob = json.dumps(obj, allow_nan=False)
    if len(blob) > 3_500_000:
        return False, "json_too_large"
    if RE_HEX.search(blob):
        return False, "hex_like_token_found"
    return True, "ok"


def fmt(x, nd=4):
    if x is None or isinstance(x, str):
        return str(x)[:30] if x is not None else "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def build_markdown_report(meta: dict, obj: dict | None) -> str:
    lines = []
    lines.append("# bench_v1 Kaggle Benchmark Summary (aggregate-only)")
    lines.append("")
    lines.append(f"- runner_success: `{meta.get('runner_success')}` | stage: `{meta.get('stage')}`")
    if meta.get("last_kernel_status") is not None:
        lines.append(f"- kernel_state: `{meta.get('last_kernel_status')}` | kernel_version: `{meta.get('kernel_version')}` | kernel_wall_s: `{meta.get('kernel_wall_s')}`")
    lim = meta.get("limits") or {}
    lines.append(f"- submission limits check (read-only): `num_today_before={lim.get('num_today_before')}`, `num_today_after={lim.get('num_today_after')}`, `competition submissions made by this job = {lim.get('delta_num_today')}`")
    if meta.get("notes"):
        lines.append(f"- notes: {meta['notes']}")
    if obj is None:
        lines.append("")
        lines.append("No validated aggregate results JSON available from kernel.")
        return "\n".join(lines)[:60000] + "\n"

    lines.append(f"- kernel JSON status: `{obj.get('status')}` | `audit_ok={obj.get('audit_ok')}` | `selftest={obj.get('selftest')}` | `total_wall_s_final={obj.get('total_wall_s_final')}` | `total_fit_errors={obj.get('total_fit_errors')}`")
    lines.append(f"- cv_plan_size: `{obj.get('cv_plan_size')}` | cv entries done: `{len(obj.get('cv') or {})}` | cv_stopped_early_by_budget: `{obj.get('cv_stopped_early_by_budget', False)}`")
    env = obj.get("env") or {}
    pkgs = env.get("packages") or {}
    lines.append(f"- env: python `{env.get('python_version')}`, cpu_count `{env.get('cpu_count')}`, pkgs `{json.dumps(pkgs)}`")

    prof = obj.get("profile") or {}
    if prof:
        lines.append("")
        lines.append("## Train profile (ST2 registry, aggregate)")
        lines.append(f"- n_train={prof.get('n_train')}, event_mean={prof.get('event_mean')}, T_all_q={prof.get('T_all_q')}")
        lines.append(f"- T_event_q={prof.get('T_event_q')}, T_cens_q={prof.get('T_cens_q')}")
        lines.append(f"- frac_T_le: `{json.dumps(prof.get('frac_T_le'))}`")
        lines.append(f"- zero_train_count={prof.get('zero_train_count')}, zero_cols_prefix_counts=`{json.dumps(prof.get('zero_cols_prefix_counts'))}`")
        ms = prof.get("mean_THERAPY1"), prof.get("mean_THERAPY2"), prof.get("mean_THERAPY3"), prof.get("mean_THERAPY4")
        lines.append(f"- baseline means THERAPY1..4: `{ms}`, frac_stageinit8={prof.get('frac_stageinit8')}, frac_hg3={prof.get('frac_hg3')}, frac_premeno1={prof.get('frac_premeno1')}")
        pm = prof.get("PriorMED")
        if pm:
            lines.append(f"- PriorMED profile: `{json.dumps({k: pm[k] for k in list(pm)[:10]})}`")

    msize = obj.get("mask_sizes") or {}
    mer = obj.get("mask_event_rate") or {}
    lines.append("")
    lines.append("## Subset masks on train (sizes & event rates)")
    lines.append("| mask | n | event_rate |")
    lines.append("|---|---:|---:|")
    for k, v in msize.items():
        lines.append(f"| {k} | {v} | {mer.get(k)} |")

    fps = obj.get("fixed_prior_scores") or {}
    if fps:
        lines.append("")
        lines.append("## Fixed label-free literature prior scores (0 fitting)")
        for k, v in fps.items():
            lines.append(f"- `{k}`: `{json.dumps(v)}`")

    cv = obj.get("cv") or {}
    if cv:
        lines.append("")
        lines.append("## All CV runs (grouped by view; OOF C-index on ST2, higher = better)")
        by_v = {}
        for key, ent in cv.items():
            vk = key.split("::", 1)[0]
            by_v.setdefault(vk, []).append((key, ent))
        for vk in sorted(by_v):
            lines.append(f"")
            lines.append(f"### {vk}")
            lines.append("| model | C_all | c_tl_ecog | c_not_tl_ecog | c_s3_le1 | c_s3_zero | c_no_chemo | c_tl_ecog_s3 | c_ecog_dense | cols | wall_s |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            rows = sorted(by_v[vk], key=lambda kv: (-(kv[1].get("c_tl_ecog") or 0.0)))
            for key, ent in rows:
                mk = key.split("::", 1)[1]
                lines.append(
                    f"| {mk} | {fmt(ent.get('c_pooled'))} | {fmt(ent.get('c_tl_ecog'))} | "
                    f"{fmt(ent.get('c_not_tl_ecog'))} | {fmt(ent.get('c_s3_le1'))} | {fmt(ent.get('c_s3_zero'))} | "
                    f"{fmt(ent.get('c_no_chemo'))} | {fmt(ent.get('c_tl_ecog_s3'))} | {fmt(ent.get('c_ecog_dense'))} | "
                    f"{ent.get('n_cols')} | {ent.get('wall_s')} |"
                )

    bf = obj.get("blends_fixed") or {}
    if bf:
        lines.append("")
        lines.append("## Pre-specified fixed OOF blends (top 20 by c_tl_ecog + non-pair blends)")
        non_pair = {k: v for k, v in bf.items() if not k.startswith("50_50__")}
        pairs = [(k, v) for k, v in bf.items() if k.startswith("50_50__")]
        pairs.sort(key=lambda kv: -(kv[1].get("c_tl_ecog") or 0.0))
        show = list(non_pair.items()) + pairs[:12]
        lines.append("| blend | c_rand/c_all | c_tl_ecog | c_s3_le1 | c_s3_zero | c_not_tl_ecog | sp_parts |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for k, v in show:
            lines.append(
                f"| {k} | {fmt(v.get('c_all') or v.get('c_rand'))} | {fmt(v.get('c_tl_ecog'))} | "
                f"{fmt(v.get('c_s3_le1'))} | {fmt(v.get('c_s3_zero'))} | {fmt(v.get('c_not_tl_ecog'))} | {fmt(v.get('spearman_parts'), 3)} |"
            )

    for title, key in (
        ("Transfer tests (fixed TL holdout: train non-TL vs train random of same size)", "transfer_nonTL_to_TL"),
        ("Protocol-thinning stress test (predict on visit-thinned features)", "stress_thin_visits"),
        ("SurvivalPFN (offline Apache-2.0) on V_lm", "survivalpfn"),
    ):
        val = obj.get(key)
        if val is not None:
            lines.append("")
            lines.append(f"## {title}")
            js = json.dumps(val, indent=1)
            lines.append("```json\n" + js[:14000] + "\n```")

    fe = obj.get("fit_errors")
    if fe:
        lines.append("")
        lines.append(f"## Fit error counts: {len(fe)} models (messages not echoed to public)")
        lines.append(f"keys: {list(fe.keys())[:20]}")

    out = "\n".join(lines)
    if len(out) > 64000:
        out = out[:64000] + "\n...(truncated to fit Check Run limit)\n"
    return out


def read_limits(api):
    out = {}
    try:
        lim = api.competition_get_submission_limits(COMP_SLUG)
        for k in ("num_today", "num_total", "num_allowed_now"):
            out[k] = int(getattr(lim, k, 0) or 0)
    except Exception:
        pass
    return out


def main() -> int:
    OUT_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(OUT_DIR, 0o700)
    meta = {"runner_success": False, "stage": "init", "notes": [], "limits": {}}
    validated_obj = None

    repo_root = Path(__file__).resolve().parent.parent
    bench_src_path = repo_root / "benchmarks" / "bench_v1" / "bench_v1.py"

    try:
        meta["preflight"] = static_preflight(bench_src_path)
        meta["stage"] = "auth"
        api, owner = auth_kaggle_from_env(Path("/tmp/kgbench"))  # purges KAGGLEBREAST from env here
        assert "KAGGLEBREAST" not in os.environ, "KAGGLEBREAST env was not purged!"

        lim_before = read_limits(api)
        meta["limits"]["num_today_before"] = lim_before.get("num_today")
        meta["limits"]["num_total_before"] = lim_before.get("num_total")

        meta["stage"] = "push_kernel"
        kdir = Path("/tmp/bench_kernel_src")
        if kdir.exists():
            shutil.rmtree(kdir)
        kdir.mkdir(mode=0o700, parents=True)
        os.chmod(kdir, 0o700)
        shutil.copyfile(bench_src_path, kdir / "bench_v1.py")
        kmeta = {
            "id": f"{owner}/{KERNEL_SLUG}",
            "title": KERNEL_TITLE,
            "code_file": "bench_v1.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_internet": False,
            "enable_gpu": False,
            "dataset_sources": [PFN_DATASET],
            "competition_sources": [COMP_SLUG],
            "kernel_sources": [],
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(kmeta, indent=2), encoding="utf-8")

        t_push = time.time()
        resp = api.kernels_push(folder=str(kdir), timeout=None, acc=None, no_run=False)
        p_err = str(getattr(resp, "error", "") or "").strip()
        inv_comp = list(getattr(resp, "invalid_competition_sources", None) or [])
        inv_data = list(getattr(resp, "invalid_data_sources", None) or [])
        vn = getattr(resp, "version_number", None)
        meta["kernel_version"] = int(vn) if vn is not None else None
        meta["push_wall_s"] = round(time.time() - t_push, 1)
        if p_err or inv_comp or inv_data:
            meta["notes"].append("push_rejected_or_invalid_sources")
            meta["last_kernel_status"] = "PUSH_REJECTED"
            raise RuntimeError("push_rejected")

        slug_full = f"{owner}/{KERNEL_SLUG}"
        ver = meta.get("kernel_version")
        status_target = f"{slug_full}/{ver}" if ver and ver >= 1 else slug_full
        meta["stage"] = "poll_kernel"
        t_poll = time.time()
        deadline = t_poll + 4 * 3600.0  # 4h absolute ceiling (GHA timeout-minutes is 310)
        last_st = "QUEUED"
        while time.time() < deadline:
            time.sleep(30)
            try:
                st_resp = api.kernels_status(status_target)
                last_st = status_name(getattr(st_resp, "status", None))
            except Exception as e_st:
                meta["notes"].append(f"poll_exc_{safe_exc_class(e_st)}"[:60])
                if len(meta["notes"]) > 15:
                    meta["notes"] = meta["notes"][-15:]
                continue
            elapsed = int(time.time() - t_poll)
            if elapsed % 300 < 35:
                print(f"[kbench] kernel running... status={last_st}, elapsed={elapsed}s", flush=True)
            if last_st in ("COMPLETE", "ERROR", "CANCELLED"):
                break

        meta["last_kernel_status"] = last_st
        meta["kernel_wall_s"] = round(time.time() - t_poll, 1)
        meta["stage"] = "download_results"

        out_dir = Path("/tmp/bench_k_out")
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(mode=0o700, parents=True)
        os.chmod(out_dir, 0o700)
        api.kernels_output(slug_full, path=str(out_dir), file_pattern=r"^bench_results\.json$", force=True, quiet=True)
        found = list(out_dir.rglob("bench_results.json"))
        if not found:
            meta["notes"].append("bench_results_json_not_found_in_kernel_output")
        else:
            raw = found[0].read_bytes()
            meta["raw_results_bytes"] = len(raw)
            obj = json.loads(raw.decode("utf-8"))
            ok_v, why_v = validate_results(obj)
            meta["validation"] = {"ok": ok_v, "reason": why_v}
            if ok_v:
                validated_obj = obj
                meta["runner_success"] = (obj.get("status") == "complete") and bool(obj.get("audit_ok")) and last_st == "COMPLETE"
                if obj.get("status") != "complete":
                    meta["notes"].append(f"kernel_json_status={obj.get('status')}")
            else:
                meta["notes"].append(f"validation_failed_{why_v}")

        lim_after = read_limits(api)
        meta["limits"]["num_today_after"] = lim_after.get("num_today")
        meta["limits"]["num_total_after"] = lim_after.get("num_total")
        if lim_after.get("num_today") is not None and lim_before.get("num_today") is not None:
            meta["limits"]["delta_num_today"] = lim_after["num_today"] - lim_before["num_today"]
        meta["stage"] = "done"
        write_atomic(RESULTS_JSON_PATH, json.dumps(validated_obj, indent=1) if validated_obj is not None else "{}")
        report = build_markdown_report(meta, validated_obj)
        write_atomic(REPORT_PATH, report)
        print(f"[kbench] Done. runner_success={meta['runner_success']}, status={last_st}, report_chars={len(report)}", flush=True)
        return 0 if meta["runner_success"] else 1
    except Exception as exc:
        meta["notes"].append(f"runner_exc_{safe_exc_class(exc)}"[:70])
        meta["stage_failed_at"] = meta.get("stage")
        try:
            lim_after = read_limits(api) if "api" in locals() else {}
            meta["limits"]["num_today_after"] = lim_after.get("num_today")
            if lim_after.get("num_today") is not None and meta["limits"].get("num_today_before") is not None:
                meta["limits"]["delta_num_today"] = lim_after["num_today"] - meta["limits"]["num_today_before"]
        except Exception:
            pass
        write_atomic(RESULTS_JSON_PATH, json.dumps(validated_obj, indent=1) if validated_obj is not None else "{}")
        write_atomic(REPORT_PATH, build_markdown_report(meta, validated_obj))
        print(f"[kbench] Runner failed safely at stage={meta.get('stage')} ({safe_exc_class(exc)}).", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
