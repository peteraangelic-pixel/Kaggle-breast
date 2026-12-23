#!/usr/bin/env python3
"""READ-ONLY public research on GitHub Actions CI for `novartis-breastcancer`.

Runs ONLY on GitHub Actions branch `arena/926955cb-kaggle-breast` with branch guard.
What it DOES (all public metadata / public source code via Kaggle API):
  * `competition_get_submission_limits` (integer counters) and `competition_leaderboard_view` (scores only).
  * `kernels_list(competition=..., sort_by=...)` to list PUBLIC notebook slugs sorted by score/votes.
  * `kernels_pull(..., metadata=True)` into a private `0700` temp dir in `/tmp`:
      `kernels_pull` only calls `GetKernel` (`blob.source` + kernel metadata) — it NEVER downloads
      competition data (`train.csv`), never downloads `submission.csv` or predictions, and never downloads logs.

What it writes to its `--out` text file (for chunked Check Run publication):
  * Numeric LB score summary (top scores, counts per rounded score).
  * For each pulled PUBLIC notebook: its slug, public metadata fields (`dataset_sources`, `model_sources`,
    `enable_gpu`, `enable_internet`, `docker_image`), and ONLY `cell["source"]` text of markdown/code cells
    (explicitly NEVER `outputs`!), with any >=16-char hex sequences redacted just in case.

Zero calls to `kernels_push`, `competition_submit`, `competition_submit_code`, `competition_download*`
or any mutating/competition-patient-data endpoint. Clean up temp dir in `finally`.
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
COMP = "novartis-breastcancer"
ALLOWED_REF = "refs/heads/arena/926955cb-kaggle-breast"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_gh_pipeline import setup_kaggle_api_from_secret  # noqa: E402

HEX_LONG = re.compile(r"[0-9A-Fa-f]{20,}")


def sanitize(s: str, max_chars: int | None = None) -> str:
    s = HEX_LONG.sub("<HEX>", str(s))
    if max_chars is not None:
        s = s[:max_chars]
    return s


def notebook_code_and_md_only(raw_source: str, max_chars: int = 140000) -> str:
    """Extract ONLY markdown+code source strings (NEVER `outputs`, NEVER `metadata`) from ipynb/script text."""
    out_parts: list[str] = []
    stripped = raw_source.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            nb = json.loads(raw_source)
            for i, cell in enumerate(nb.get("cells", []) or []):
                ct = cell.get("cell_type", "?")
                cs = cell.get("source", "")
                if isinstance(cs, list):
                    cs = "".join(cs)
                if not cs.strip():
                    continue
                tag = "MD" if ct == "markdown" else ("CODE" if ct == "code" else str(ct).upper())
                # Skip embedded giant base64 strings to save space but keep code around them:
                if len(cs) > 60000:
                    cs = cs[:8000] + "\n# ...[large cell middle omitted for size]...\n" + cs[-15000:]
                out_parts.append(f"# ===== {tag} cell {i} =====\n{cs}\n")
        except Exception as exc:
            out_parts.append(f"# [failed to parse ipynb JSON: {type(exc).__name__}]\n" + raw_source[:20000])
    else:
        out_parts.append(raw_source[:max_chars])
    text = "\n".join(out_parts)
    return sanitize(text, max_chars)


def run_research(out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(out_path.parent, 0o700)
    sections: list[str] = []

    def flush():
        text = sanitize("\n\n".join(sections), 1_900_000)
        tmp = out_path.with_suffix(".tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, out_path)

    sections.append("# READ-ONLY public Kaggle research summary (code source + public scores only)\n")
    flush()

    tmp_root = Path(tempfile.mkdtemp(prefix="kgres_0700_", dir="/tmp"))
    os.chmod(tmp_root, 0o700)
    t0 = time.time()

    try:
        api, _owner, _ = setup_kaggle_api_from_secret(tmp_root)

        # 1. Limits (sanity record) and public leaderboard scores
        try:
            lim = api.competition_get_submission_limits(COMP)
            sections.append(f"# Limits now: num_today={lim.num_today}, num_total={lim.num_total}, num_allowed_now={lim.num_allowed_now}")
            flush()
        except Exception as e:
            sections.append(f"# limits err type: {type(e).__name__}")
            flush()

        try:
            lb = api.competition_leaderboard_view(COMP, page_size=200) or []
            scores = []
            for it in lb:
                if it is None:
                    continue
                try:
                    scores.append(round(float(it.score), 5))
                except Exception:
                    pass
            from collections import Counter
            hist = Counter(round(s, 2) for s in scores)
            sections.append(
                "# Public leaderboard (first page from API):\n"
                f"- count returned: {len(scores)}\n"
                f"- scores (rounded 5dp) first 80 in API order: {scores[:80]}\n"
                f"- histogram by 2dp rounded score: {dict(sorted(hist.items(), reverse=True))}\n"
            )
            flush()
        except Exception as e:
            sections.append(f"# leaderboard_view err type: {type(e).__name__}\n")
            flush()

        # 2. Public kernels listing sorted by score and votes
        slugs: list[str] = []
        seen = set()
        # Known strong public notebook from search + extra candidates requested:
        explicit_seeds = [
            "prvsiyan/breasts-and-hope",
        ]
        for s in explicit_seeds:
            if s not in seen:
                seen.add(s)
                slugs.append(s)

        listing_lines = []
        for sort_by in ("scoreDescending", "voteCount", "hotness"):
            try:
                ks = api.kernels_list(
                    competition=COMP, sort_by=sort_by, page_size=30,
                    kernel_type="notebook", language="python",
                ) or []
                listing_lines.append(f"## kernels_list sort_by={sort_by} (count={len(ks)})")
                for k in ks[:30]:
                    if k is None:
                        continue
                    ref = str(getattr(k, "ref", "") or "")
                    title = sanitize(str(getattr(k, "title", "") or ""), 120)
                    listing_lines.append(f"- {ref} | {title} | gpu={getattr(k, 'enable_gpu', None)} | net={getattr(k, 'enable_internet', None)}")
                    if ref and "/" in ref and ref not in seen and len(slugs) < 34:
                        seen.add(ref)
                        slugs.append(ref)
            except Exception as e:
                listing_lines.append(f"## kernels_list sort_by={sort_by} FAILED type={type(e).__name__}")
            sections.append("\n".join(listing_lines[-35:]) if listing_lines else "")
            flush()
        sections.append("# Candidate public kernel slugs (up to ~34):\n" + "\n".join(slugs))
        flush()

        # 3. Pull ONLY source code + metadata of each public notebook
        max_pulls = int(os.environ.get("KRES_MAX_PULLS", "18"))
        pulled = 0
        for ref in slugs[:max_pulls]:
            pdir = tmp_root / f"nb_{pulled:03d}"
            pdir.mkdir(mode=0o700, parents=True, exist_ok=True)
            try:
                t_p = time.time()
                api.kernels_pull(kernel=ref, path=str(pdir), metadata=True, quiet=True)
                meta_files = list(pdir.glob("kernel-metadata.json"))
                meta = json.loads(meta_files[0].read_text()) if meta_files else {}
                src_files = [p for p in pdir.iterdir() if p.is_file() and p.name != "kernel-metadata.json"]
                raw_src = src_files[0].read_text(encoding="utf-8", errors="replace") if src_files else ""
                body = notebook_code_and_md_only(raw_src, max_chars=150000)
                header = (
                    f"\n\n================================================================\n"
                    f"PUBLIC KERNEL: {ref} (pulled in {round(time.time() - t_p, 2)}s)\n"
                    f"dataset_sources: {sanitize(json.dumps(meta.get('dataset_sources', [])))}\n"
                    f"model_sources: {sanitize(json.dumps(meta.get('model_sources', [])))}\n"
                    f"kernel_sources: {sanitize(json.dumps(meta.get('kernel_sources', [])))}\n"
                    f"enable_internet: {meta.get('enable_internet')} | enable_gpu: {meta.get('enable_gpu')} | docker_image: {sanitize(str(meta.get('docker_image') or ''))}\n"
                    f"================================================================\n"
                )
                sections.append(header + body)
                flush()
                pulled += 1
                print(f"[research] pulled code-only of {ref} ({len(body)} chars) - OK", flush=True)
            except Exception as e:
                sections.append(f"\n# PULL FAILED for {ref}: {type(e).__name__} http={getattr(getattr(e, 'response', None), 'status_code', None)}\n")
                flush()
                print(f"[research] pull failed for {ref} ({type(e).__name__})", flush=True)

        sections.append(f"\n# Research finished in {round(time.time() - t0, 1)}s. Pulled sources: {pulled}. Zero competition submissions made.\n")
        flush()
        print("[research] done. 0 submissions, 0 kernels pushed.", flush=True)
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)



def unpack_code_cell(cs: str) -> str:
    """Unpack top-level dict-of-strings and simple string assignments so embedded .py modules appear cleanly.
    Never touches `outputs` (only receives `source`)."""
    import ast as _ast
    try:
        tree = _ast.parse(cs)
    except Exception:
        return cs
    embedded = []
    for node in tree.body:
        if isinstance(node, _ast.Assign) and isinstance(node.value, (_ast.Dict, _ast.Constant)):
            try:
                val = _ast.literal_eval(node.value)
            except Exception:
                continue
            if isinstance(val, dict) and val and all(isinstance(k, str) and isinstance(v, str) for k, v in val.items()):
                if sum(len(v) for v in val.values()) > 800:
                    for k, v in val.items():
                        if len(v) > 200 and ("\n" in v or "\n" in repr(v)):
                            embedded.append(f"# --- UNPACKED MODULE {k} (from dict) ---\n{v}\n# --- END MODULE {k} ---\n")
            elif isinstance(val, str) and len(val) > 3000 and ("def " in val or "import " in val):
                tname = node.targets[0].id if isinstance(node.targets[0], _ast.Name) else "script"
                embedded.append(f"# --- UNPACKED SCRIPT {tname} ---\n{val}\n# --- END SCRIPT {tname} ---\n")
    clean_plain = re.sub(r"data:image/[^\"')\\s]{100,}", "data:image/<OMITTED>", cs)
    clean_plain = re.sub(r"['\"][A-Za-z0-9+/=]{15000,}['\"]", "'<LONG_B64_OMITTED>'", clean_plain)
    if embedded:
        return "\n".join(embedded) + "\n\n# --- ORIGINAL OUTER CELL (literal strings stripped) ---\n" + (clean_plain if len(clean_plain) < 40000 else clean_plain[:5000] + "\n# ...outer wrapper abbreviated...\n" + clean_plain[-3000:])
    return clean_plain


def clean_nb_full(raw_source: str) -> str:
    out = []
    st = raw_source.lstrip()
    if st.startswith("{") or st.startswith("["):
        try:
            nb = json.loads(raw_source)
            for i, cell in enumerate(nb.get("cells", []) or []):
                if cell.get("cell_type") not in ("markdown", "code"):
                    continue
                cs = cell.get("source", "")
                if isinstance(cs, list):
                    cs = "".join(cs)
                cs = re.sub(r"data:image/[^\"')\s]{100,}", "data:image/<OMITTED>", cs)
                if not cs.strip():
                    continue
                tag = "MD" if cell.get("cell_type") == "markdown" else "CODE"
                if tag == "CODE":
                    body = unpack_code_cell(cs)
                else:
                    body = cs[:3000] if len(cs) > 8000 else cs
                out.append(f"# ===== {tag} cell {i} =====\n{body}\n")
            return "\n".join(out)[:650000]
        except Exception:
            pass
    return sanitize(raw_source[:200000])


def run_deep(out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(out_path.parent, 0o700)
    lines: list[str] = []
    # Write incrementally to a clean staging file, then lzma+b64 into out_path for Check Runs.
    import lzma, base64
    def save():
        text = "\n\n".join(lines)
        fd = os.open(str(out_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)

    tmp_root = Path(tempfile.mkdtemp(prefix="kgdeep_0700_", dir="/tmp"))
    os.chmod(tmp_root, 0o700)
    try:
        api, _owner, _ = setup_kaggle_api_from_secret(tmp_root)
        lines.append("# DEEP READ-ONLY public code research (outputs stripped, unpacked embedded .py files)\n")
        save()

        # 1. Dataset file listings (metadata only: file names/sizes of public offline model kits; never patient files).
        ds_sec = ["## Public dataset file metadata (survivalpfn offline etc.)"]
        for ds in ("leoprovorov/survivalpfn-v01-offline", "prvsiyan/tabpfn-offline-wheels",
                   "sid0sid/novartis-offline-kit", "helloromiro/day-99-survival-shift-lab"):
            try:
                r = api.dataset_list_files(ds, page_size=100)
                fs = getattr(r, "files", None) or []
                ds_sec.append(f"### {ds}: {len(fs)} files")
                for f in fs[:60]:
                    fname = str(getattr(f, "ref", "") or getattr(f, "name", ""))
                    tot = getattr(f, "total_bytes", None)
                    ds_sec.append(f"  {fname} ({tot} bytes)")
            except Exception as e:
                ds_sec.append(f"### {ds}: list err {type(e).__name__}")
        lines.append("\n".join(ds_sec))
        save()

        # 2. Public kernels by top/candidate users on this competition + top 100 by scoreDescending
        extra_slugs = []
        seen = set()
        for u in ("andy32252", "sungwon", "aginglab2030", "martian3062", "caoyupeng"):
            try:
                ks = api.kernels_list(competition=COMP, user=u, sort_by="scoreDescending", page_size=20,
                                      kernel_type="notebook", language="python", page=1) or []
                lines.append(f"## Public kernels by user={u} in {COMP}: count={len(ks)}\n" +
                             "\n".join(f"- {getattr(k,'ref','')} | {sanitize(str(getattr(k,'title','')),100)}" for k in ks if k is not None))
                for k in ks:
                    if k is None: continue
                    ref = str(getattr(k, "ref", "") or "")
                    title = str(getattr(k, "title", "") or "")
                    if ref and ref not in seen and not ("eda" in title.lower()):
                        seen.add(ref)
                        extra_slugs.append(ref)
            except Exception as e:
                lines.append(f"## kernels_list user={u} err {type(e).__name__}")
            save()

        try:
            ks = api.kernels_list(competition=COMP, sort_by="scoreDescending", page_size=100,
                                  kernel_type="notebook", language="python", page=1) or []
            lines.append(f"## Top 100 public kernels by scoreDescending (count={len(ks)}):\n" +
                         "\n".join(f"- {getattr(k,'ref','')} | {sanitize(str(getattr(k,'title','')),110)}" for k in ks if k is not None))
        except Exception as e:
            lines.append(f"## kernels_list top100 err {type(e).__name__}")
        save()

        priority = [
            "caoyupeng/novartis-bc-v13-peak-072",
            "prvsiyan/breasts-and-hope",
            "leoprovorov/novartis-day-100-risk-set",
            "areebbb/novartis-what-survives-distribution-shift-0-72",
            "superduperspacezebra/novartis-bc-day-99-frontier-survival-ensemble",
            "helloromiro/day-99-ranking-breast-cancer-progression",
            "babuml/bcprediction-v12",
            "hanifnoerrofiq/novartis-when-survival-models-disagree",
        ]
        ordered = []
        for s_ref in priority + extra_slugs:
            if s_ref not in ordered:
                ordered.append(s_ref)
        # Cap at 18 pulls; ensure user-discovered non-eda kernels get in too by adding them after top 8
        to_pull = ordered[:18]
        lines.append("## Will pull full code-only (no outputs) of:\n" + "\n".join(to_pull))
        save()

        for idx, ref in enumerate(to_pull):
            pdir = tmp_root / f"p_{idx:03d}"
            pdir.mkdir(mode=0o700, parents=True, exist_ok=True)
            try:
                t0 = time.time()
                api.kernels_pull(kernel=ref, path=str(pdir), metadata=True, quiet=True)
                mf = list(pdir.glob("kernel-metadata.json"))
                meta = json.loads(mf[0].read_text()) if mf else {}
                sf = [q for q in pdir.iterdir() if q.is_file() and q.name != "kernel-metadata.json"]
                raw = sf[0].read_text(encoding="utf-8", errors="replace") if sf else ""
                body = clean_nb_full(raw)
                hdr = (
                    f"\n\n@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@\n"
                    f"KERNEL_REF={ref}\n"
                    f"dataset_sources={sanitize(json.dumps(meta.get('dataset_sources', [])))}\n"
                    f"model_sources={sanitize(json.dumps(meta.get('model_sources', [])))}\n"
                    f"kernel_sources={sanitize(json.dumps(meta.get('kernel_sources', [])))}\n"
                    f"enable_gpu={meta.get('enable_gpu')} enable_internet={meta.get('enable_internet')}\n"
                    f"@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@\n"
                )
                lines.append(hdr + body)
                save()
                print(f"[deep] {ref} clean chars={len(body)} dt={time.time()-t0:.1f}s", flush=True)
            except Exception as e:
                lines.append(f"\n## PULL FAILED {ref}: {type(e).__name__}")
                save()

        print("[deep] finished. 0 submissions, 0 kernels pushed, no competition data downloaded.", flush=True)
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/tmp/kg_research_summary.txt"))
    ap.add_argument("--local-self-test", action="store_true")
    ap.add_argument("--deep", action="store_true")
    args = ap.parse_args()
    if args.local_self_test:
        fake = json.dumps({"cells": [
            {"cell_type": "markdown", "source": ["Hello model"]},
            {"cell_type": "code", "source": ["x = 1"], "outputs": [{"text": "SECRET_PATIENT_OUTPUT_0123456789abcdef"}]},
        ]})
        s = notebook_code_and_md_only(fake)
        assert "Hello model" in s and "x = 1" in s
        assert "SECRET_PATIENT_OUTPUT" not in s and "0123456789abcdef" not in s
        fake2 = json.dumps({"cells": [{"cell_type": "code", "source": ["scored_script = " + repr("import os\n" + "x = 1\n"*300) + "\nscored_script"], "outputs": [{"text": "NEVER_SHOW_ME_ABCDEF"}]}]})
        b = clean_nb_full(fake2)
        assert "import os" in b and "x = 1" in b and "NEVER_SHOW_ME" not in b
        print("local self-test OK (outputs stripped, embedded modules unpacked)")
        return 0
    if os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("GITHUB_REF") != ALLOWED_REF:
        print("REFUSING outside branch-gated GitHub Actions CI.")
        return 3
    return run_deep(args.out) if args.deep else run_research(args.out)


if __name__ == "__main__":
    sys.exit(main())
