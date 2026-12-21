#!/usr/bin/env python3
"""Publish CI text summaries via GitHub Checks API (`api.github.com`).

Used by branch-gated workflows so automated agents/tools restricted to GitHub API hosts
can read compiler/test logs and aggregate benchmark JSON without downloading Azure-backed
Actions log/artifact blobs.

Only ever used on non-patient CI logs (compiler output, parity tests, synthetic smoke) or
on our own compiled Rust library `.so` (public-repo code; base64 of lzma; verified via
sha256). Never pass Competition Data, patient predictions or secrets to this script.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import lzma
import os
import re
import urllib.error
import urllib.request
from pathlib import Path


def _post_check(name: str, summary: str, conclusion: str = "neutral") -> int:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    sha = os.environ.get("GITHUB_SHA", "")
    if not token or not repo or not sha:
        raise RuntimeError("GITHUB_TOKEN, GITHUB_REPOSITORY or GITHUB_SHA missing")
    url = f"https://api.github.com/repos/{repo}/check-runs"
    body = {
        "name": name[:250],
        "head_sha": sha,
        "status": "completed",
        "conclusion": conclusion,
        "output": {"title": name[:250], "summary": summary[:65000] or "(empty)"},
    }
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    if run_id:
        body["details_url"] = f"https://github.com/{repo}/actions/runs/{run_id}"
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "ci-post-summary",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
        return int(obj["id"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--file", type=Path, required=True)
    ap.add_argument("--tail", type=int, default=0, help="Keep only last N chars (0 = all).")
    ap.add_argument("--chunk-size", type=int, default=0, help="If >0, post parts of N chars + count + meta.")
    ap.add_argument("--b64-lzma", action="store_true", help="Encode binary file as lzma+base64 (for .so transfer).")
    ap.add_argument("--conclusion", default="neutral")
    args = ap.parse_args()

    prefix = f"ci-sum-{args.label}"
    try:
        if args.b64_lzma:
            raw = args.file.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            comp = lzma.compress(raw, preset=6)
            text = base64.b64encode(comp).decode("ascii")
            meta = f"sha256={sha}\nraw_len={len(raw)}\nb64_lzma_len={len(text)}\nchunks={int(len(text) + args.chunk_size - 1) // args.chunk_size}\n"
        else:
            text = args.file.read_text(encoding="utf-8", errors="replace")
            text = re.sub(r"(?<![0-9A-Za-z])(?=[0-9a-f]*[a-f])[0-9a-f]{16}(?![0-9A-Za-z])", "<REDACTED16>", text)
            if args.tail > 0 and len(text) > args.tail:
                text = text[-args.tail:]
            meta = None

        if args.chunk_size and args.chunk_size > 0:
            parts = [text[i:i + args.chunk_size] for i in range(0, len(text), args.chunk_size)] or [""]
            for idx, part in enumerate(parts):
                _post_check(f"{prefix}-{idx:03d}", part, args.conclusion)
            summary_meta = (meta or "") + f"chunks={len(parts)}\n"
            cid = _post_check(f"{prefix}-count", summary_meta, args.conclusion)
        else:
            cid = _post_check(prefix, text or "(empty)", args.conclusion)
        print(f"Posted check summary '{prefix}' (id={cid})")
    except urllib.error.HTTPError as e:
        # Never fail an otherwise successful CI job because summary posting had an issue.
        print(f"WARNING: ci_post_summary HTTP {e.code}: {e.read()[:200]!r}")
    except Exception as exc:
        print(f"WARNING: ci_post_summary failed ({type(exc).__name__}: {exc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
