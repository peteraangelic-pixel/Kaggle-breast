"""Read-only Kaggle metadata probe for the Novartis competition.

Runs only inside GitHub Actions on the arena branch using repository secret
KAGGLEBREAST. Never downloads competition data archives, never prints patient
IDs (USUBJID = 16-char hex is always redacted), never prints submission rows.
"""
from __future__ import annotations
import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ID_RE = re.compile(r"\b[0-9a-f]{16}\b")
ALLOW_LOG = re.compile(
    r"(mean_C|fold_sd|no_QS_C|Cox core|Cox extended|Cox trees|Blend|Patients|Saved |"
    r"STUDYTYPE|Study type|study type|BENCH|Benchmark|seconds|OOF|CV |Traceback|Error)"
)


def clean(s: str, limit: int = 160) -> str:
    s = ID_RE.sub("<ID>", str(s or "")).replace("\n", " ").strip()
    return s[:limit]


def run_cli(args, env, timeout=120):
    return subprocess.run(
        ["kaggle"] + args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, timeout=timeout,
    )


def setup_env(secret: str, tmp: Path):
    secret = secret.strip()
    if secret.startswith('"'):
        secret = json.loads(secret)
    env = os.environ.copy()
    for k in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
        env.pop(k, None)
    cfg = tmp / "cfg"
    cfg.mkdir(mode=0o700)
    env["KAGGLE_CONFIG_DIR"] = str(cfg)
    if isinstance(secret, str) and secret.startswith("{"):
        values = json.loads(secret)
        if "username" in values and "key" in values:
            env["KAGGLE_USERNAME"] = str(values["username"])
            env["KAGGLE_KEY"] = str(values["key"])
            (cfg / "kaggle.json").write_text(json.dumps(env["KAGGLE_USERNAME"] and {"username": env["KAGGLE_USERNAME"], "key": env["KAGGLE_KEY"]}))
        elif "token" in values or "api_token" in values:
            tok = str(values.get("token") or values.get("api_token"))
            env["KAGGLE_API_TOKEN"] = tok
            (cfg / "access_token").write_text(tok)
        else:
            raise RuntimeError("Unsupported JSON credential shape")
    elif isinstance(secret, str) and secret.startswith("KGAT_"):
        env["KAGGLE_API_TOKEN"] = secret
        (cfg / "access_token").write_text(secret)
        print("Auth mode: KGAT token", flush=True)
    else:
        env["KAGGLE_USERNAME"] = "petersharps"
        env["KAGGLE_KEY"] = secret
        (cfg / "kaggle.json").write_text(json.dumps({"username": env["KAGGLE_USERNAME"], "key": secret}))
        print("Auth mode: legacy key", flush=True)
    os.chmod(cfg / ("access_token" if (cfg / "access_token").exists() else "kaggle.json"), 0o600)
    return env


def main():
    secret = os.environ.pop("KAGGLEBREAST_SECRET", "")
    if not secret:
        print("KAGGLEBREAST secret is empty; skipping Kaggle probe.", flush=True)
        return
    os.umask(0o077)
    # Install CLI in clean env without competition credentials.
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "kaggle"],
                   check=True, timeout=180, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    with tempfile.TemporaryDirectory(prefix="arena-kprobe-") as td:
        tmp = Path(td)
        env = setup_env(secret, tmp)

        r = run_cli(["competitions", "submissions", "novartis-breastcancer", "-v"], env)
        print(f"SUBMISSIONS_LIST_RC={r.returncode}", flush=True)
        if r.returncode == 0:
            try:
                rows = list(csv.DictReader(io.StringIO(r.stdout)))
                print(f"SUBMISSIONS_COUNT_LISTED={len(rows)}", flush=True)
                for row in rows[:20]:
                    keys = list(row.keys())
                    def pick(*cands):
                        for c in cands:
                            for k in keys:
                                if k and k.strip().lower() == c.lower() and row.get(k) not in (None, ""):
                                    return row[k]
                        return ""
                    print("SUB_ROW " + json.dumps({
                        "ref": clean(pick("ref", "id")),
                        "date": clean(pick("date", "dateSubmitted", "submittedAt")),
                        "status": clean(pick("status", "state")),
                        "publicScore": clean(pick("publicScore", "public_score", "score")),
                        "privateScore": clean(pick("privateScore", "private_score")),
                        "description": clean(pick("description", "notes"), 120),
                    }), flush=True)
            except Exception as exc:
                print("SUBMISSIONS_PARSE_ERR", type(exc).__name__, flush=True)
        else:
            print("SUBMISSIONS_ERR", clean(ID_RE.sub("<ID>", r.stderr)[-300:], 300), flush=True)

        rk_ = run_cli(["kernels", "list", "--mine", "--page-size", "30", "-v"], env)
        print(f"KERNELS_LIST_RC={rk_.returncode}", flush=True)
        refs = []
        if rk_.returncode == 0:
            try:
                krows = list(csv.DictReader(io.StringIO(rk_.stdout)))
                print(f"KERNELS_COUNT_LISTED={len(krows)}", flush=True)
                for row in krows[:30]:
                    vals = {str(k).strip().lower(): v for k, v in row.items() if k}
                    ref = clean(vals.get("ref", ""))
                    refs.append(ref)
                    print("KERNEL_ROW " + json.dumps({
                        "ref": ref,
                        "title": clean(vals.get("title", ""), 90),
                        "lastRunTime": clean(vals.get("lastrunTime", vals.get("lastRunTime", vals.get("lastruntime", "")))),
                    }), flush=True)
            except Exception as exc:
                print("KERNELS_PARSE_ERR", type(exc).__name__, flush=True)
        else:
            print("KERNELS_ERR", clean(rk_.stderr[-300:], 300), flush=True)

        chosen = [x for x in refs if re.search(r"day99|novartis|breast", x, re.I)][:5]
        if not chosen:
            chosen = refs[:3]
        for ref in chosen:
            if not ref:
                continue
            outdir = tmp / ("out_" + re.sub(r"[^A-Za-z0-9_]", "_", ref))
            outdir.mkdir()
            ro = run_cli(["kernels", "output", ref, "-p", str(outdir), "--quiet"], env, timeout=180)
            print(f"KERNEL_OUT ref={clean(ref)} rc={ro.returncode}", flush=True)
            logs = sorted(outdir.rglob("*.log")) if ro.returncode == 0 else []
            for lf in logs[:1]:
                txt = lf.read_text(errors="replace")
                lines = [clean(ln, 220) for ln in txt.splitlines() if ALLOW_LOG.search(ln)]
                print(f"KERNEL_LOG_LINES {len(txt.splitlines())} total, filtered {len(lines)}", flush=True)
                for ln in lines[-45:]:
                    print("KLOG " + ln, flush=True)
            shutil.rmtree(outdir, ignore_errors=True)
    print("PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
