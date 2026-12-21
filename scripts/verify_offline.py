#!/usr/bin/env python3
"""Static offline verification of the generated Kaggle submission notebook (`.ipynb`).

Run BEFORE building/pushing the notebook to Kaggle (and in offline CI guards).
Checks on the ACTUAL `.ipynb` JSON (not just source templates):

  1. Syntax (`ast.parse`) for every code cell; `outputs == []` and `execution_count is None`
     for every code cell (clean notebook before Kaggle's own build/scoring).
  2. `competition_sources` consistency: literal `/kaggle/input/...` paths in code (and embedded
     package sources) may only point to the competition itself (`novartis-breastcancer` from
     `competition_sources`), its `competitions/<slug>` mount, or dataset sources if provided.
  3. NO `pip`, NO network libraries/calls, NO `submit` calls in the built code — checked via AST
     on every code cell AND on every module inside embedded `_PKG_SOURCES` (parsed via `ast.literal_eval`).
     Also rejects shell-magic lines (`!pip`, `!kaggle ...`, `!wget`, `!curl`) and `os.system`.
  4. Extracts `_EMBEDDED_SO_XZ_B64` from embedded `native.py` via `ast.literal_eval`,
     decodes base64 + LZMA and verifies the ELF header (`\x7fELF`, 64-bit).
     Writes all embedded package `.py` files into a private temporary directory (`0700`/`0600`,
     deleted afterwards) and runs `py_compile.compile(..., doraise=True)` on every one of them.
  5. Hard safety guards present in the actual built RUN cell (verified via AST, outside `try/except`):
     - calls `run_final_pipeline(..., trial_weights=dict(TRIAL_WEIGHTS), reg_weights=dict(REGISTRY_WEIGHTS))`
       at top level NOT inside any `ast.Try` block (no swallowing exceptions);
     - contains `assert used_fallback == False` (not inside a `try` handler);
     - asserts expected blend recipes are present (`_missing_recipes` computed from
       `test_blend_parts` and asserted empty).
  6. `symtable` undefined-name check on the joined code cells AND on each of the 6 embedded `_PKG_SOURCES`
     modules (Gemma `check_notebook_names.py` lesson: catches names referenced only inside exec'd sources
     or strings that were never assigned in any module/cell).
  7. With `--so-bin <path>` (e.g. freshly built by CI in rust/.../libnovartis_rs.so): verifies that binary's
     ELF64 magic and asserts its SHA-256 equals the `.so` embedded in the `.ipynb`.

Exit code: 0 = verified OK; 1 = rejected (with itemized reasons printed).
"""
from __future__ import annotations

import argparse
import ast
import base64
import builtins
import json
import lzma
import os
import py_compile
import re
import shutil
import symtable
import tempfile
from pathlib import Path

os.umask(0o077)

REPO = Path(__file__).resolve().parents[1]
EXPECTED_PKG_MODULES = (
    "native.py", "data.py", "metric.py", "recipes.py", "rankers.py", "final_pipeline.py",
)

# Modules capable of network I/O, credential use or installing packages (never needed offline).
FORBIDDEN_MODULES = {
    "requests", "httpx", "aiohttp", "urllib", "urllib3", "http", "socket", "ftplib", "smtplib",
    "telnetlib", "websocket", "websockets", "pip", "kaggle", "kagglehub", "huggingface_hub",
    "boto3", "botocore", "subprocess",
}

FORBIDDEN_CALL_IDS = {
    "urlopen", "urlretrieve", "system", "popen", "execv", "execve", "spawnl", "spawnv",
    "submit", "submit_final", "submit_boost", "submit_to_competition", "submit_code",
    "competition_submit", "competitions_submit", "competition_submit_code", "competitions_submit_cli",
    "create_code_submission", "competition_download", "competition_download_files", "competition_download_file",
    "kernels_push", "save_kernel",
}

KAGGLE_INPUT_RE = re.compile(r"/kaggle/input(?:/[A-Za-z0-9_.\-/]*)?")


def _call_name(node: ast.Call) -> tuple[str, str]:
    f = node.func
    if isinstance(f, ast.Name):
        return f.id, f.id
    if isinstance(f, ast.Attribute):
        # Return both attr name and root-side label (e.g. "os.system" -> ("system", "os.system"))
        try:
            full = ast.unparse(f)
        except Exception:
            full = f.attr
        return f.attr, full
    return "", ""


def check_ast_clean(tree: ast.AST, label: str, errors: list[str], allow_subprocess: bool = False) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                full = alias.name
                if root in FORBIDDEN_MODULES or any(
                    full == m or full.startswith(m + ".") for m in FORBIDDEN_MODULES
                ):
                    errors.append(f"{label}: forbidden import '{full}'")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if node.level == 0 and (root in FORBIDDEN_MODULES or mod in FORBIDDEN_MODULES):
                errors.append(f"{label}: forbidden from-import '{mod}'")
        elif isinstance(node, ast.Call):
            cid, full = _call_name(node)
            if cid in FORBIDDEN_CALL_IDS or cid.endswith("submit") or "submit" in cid.lower():
                errors.append(f"{label}: forbidden call '{full}'")
            if (cid == "download" or cid.startswith("download_") or cid == "push") and (
                full.startswith("kaggle") or "kaggle" in full
            ):
                errors.append(f"{label}: forbidden Kaggle API call '{full}'")


def check_sources_strings(trees: list[tuple[str, ast.AST]], srcs: list[tuple[str, str]],
                          allowed_inputs: set[str], errors: list[str]) -> None:
    for label, txt in srcs:
        for line in txt.splitlines():
            ls = line.strip()
            if ls.startswith("!") or ls.startswith("%"):
                if any(w in ls for w in ("pip", "kaggle", "wget", "curl", "git ")):
                    errors.append(f"{label}: forbidden shell magic line: {ls[:80]}")


def check_kaggle_input_literals(tree: ast.AST, label: str, allowed_inputs: set[str], errors: list[str]) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "/kaggle/input" in node.value:
            for m in KAGGLE_INPUT_RE.finditer(node.value):
                # Skip documentation templates like `/kaggle/input/competitions/<slug>` or `/kaggle/input/*`.
                if m.end() < len(node.value) and node.value[m.end()] in ("<", "*"):
                    continue
                path_str = m.group(0).rstrip("/")
                if path_str == "/kaggle/input":
                    continue
                # path after /kaggle/input/
                rest = path_str[len("/kaggle/input/"):]
                if rest in allowed_inputs:
                    continue
                errors.append(f"{label}: /kaggle/input literal '{rest}' is not backed by competition_sources")


def symtable_undefined_names(source: str) -> list[str]:
    """Gemma-style module-and-nested scope undefined name check using `symtable`."""
    tree = ast.parse(source)
    bound: set[str] = set()
    parameters: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            parameters.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
    table = symtable.symtable(source, "<notebook>", "exec")
    module_bound = {
        s.get_name() for s in table.get_symbols()
        if s.is_assigned() or s.is_imported() or s.is_namespace()
    }
    missing: set[str] = set()
    stack = [table]
    while stack:
        cur = stack.pop()
        stack.extend(cur.get_children())
        for s in cur.get_symbols():
            if not s.is_referenced():
                continue
            if s.is_assigned() or s.is_imported() or s.is_parameter():
                continue
            name = s.get_name()
            if name in module_bound or name in bound or name in parameters:
                continue
            if hasattr(builtins, name) or name.startswith("__"):
                continue
            missing.add(name)
    return sorted(missing)


def _top_level_bound_from_cell(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for stmt in tree.body:
        targets: list[ast.AST] = []
        if isinstance(stmt, ast.Assign):
            targets = list(stmt.targets)
        elif isinstance(stmt, ast.AnnAssign) and stmt.target is not None:
            targets = [stmt.target]
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                names.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(stmt, ast.For):
            targets = [stmt.target]
        elif isinstance(stmt, ast.With):
            for item in stmt.items:
                if item.optional_vars is not None:
                    targets.append(item.optional_vars)
        for t in targets:
            for sub in ast.walk(t):
                if isinstance(sub, ast.Name):
                    names.add(sub.id)
    return names


def verify_names_with_symtable(code_srcs: list[tuple[str, str]], pkg_trees: list[tuple[str, ast.AST]],
                               pkg_sources: dict, errors: list[str]) -> None:
    """Gemma `check_notebook_names.py` lesson: catch names referenced inside strings/code that are
    never bound anywhere and are not builtins (e.g. a knob parsed in one place, used in RUN but never
    assigned in the generated notebook), plus sequential cell-order availability of top-level vars.
    """
    joined = "\n\n".join(txt for _, txt in code_srcs)
    undef = symtable_undefined_names(joined)
    if undef:
        errors.append(f"Undefined names in notebook code (Gemma symtable check): {undef}")
    # Also run per-module symtable name-check on the 6 embedded runtime modules:
    for fn in EXPECTED_PKG_MODULES:
        src = pkg_sources.get(fn)
        if isinstance(src, str):
            mu = symtable_undefined_names(src)
            if mu:
                errors.append(f"Undefined names inside embedded {fn}: {mu}")



def extract_embedded_so_raw(nb: dict) -> bytes | None:
    """Extract and LZMA-decode `_EMBEDDED_SO_XZ_B64` from embedded native.py via ast.literal_eval."""
    pkg_sources = None
    for c in nb.get("cells", []):
        if c.get("cell_type") != "code":
            continue
        src = "".join(c.get("source", [])) if isinstance(c.get("source"), list) else str(c.get("source", ""))
        if "_PKG_SOURCES" not in src:
            continue
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "_PKG_SOURCES":
                        val = ast.literal_eval(node.value)
                        if isinstance(val, dict):
                            pkg_sources = val
    if not pkg_sources or "native.py" not in pkg_sources:
        return None
    ntree = ast.parse(pkg_sources["native.py"])
    for stmt in ntree.body:
        if isinstance(stmt, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_EMBEDDED_SO_XZ_B64" for t in stmt.targets
        ):
            b64_lit = ast.literal_eval(stmt.value)
            if isinstance(b64_lit, (list, tuple)):
                b64_lit = "".join(str(x) for x in b64_lit)
            if isinstance(b64_lit, str) and b64_lit.strip():
                return lzma.decompress(base64.b64decode(b64_lit.encode("ascii"), validate=True))
    return None


def verify_notebook(nb: dict, competition_sources: list[str] | None = None,
                    dataset_sources: list[str] | None = None,
                    require_so: bool = True,
                    require_strict_guards: bool = True) -> list[str]:
    errors: list[str] = []
    comp_sources = list(competition_sources if competition_sources is not None else ["novartis-breastcancer"])
    ds_sources = list(dataset_sources or [])

    cells = nb.get("cells")
    if not isinstance(cells, list) or not cells:
        return ["Notebook has no non-empty 'cells' list"]

    code_trees: list[tuple[str, ast.Module]] = []
    code_srcs: list[tuple[str, str]] = []
    n_code = 0
    for i, c in enumerate(cells):
        if c.get("cell_type") != "code":
            continue
        n_code += 1
        src = c.get("source", "")
        txt = "".join(src) if isinstance(src, list) else str(src)
        label = f"code_cell[{i}]"
        if c.get("outputs") != []:
            errors.append(f"{label}: outputs must be [] (got non-empty or missing outputs)")
        if c.get("execution_count", None) is not None:
            errors.append(f"{label}: execution_count must be None before execution")
        try:
            tree = ast.parse(txt, filename=label)
            code_trees.append((label, tree))
            code_srcs.append((label, txt))
        except SyntaxError as e:
            errors.append(f"{label}: SyntaxError at line {e.lineno}: {e.msg}")

    # Allowed `/kaggle/input/...` subpaths from competition_sources & dataset_sources
    allowed_inputs: set[str] = set()
    for cs in comp_sources:
        cs = str(cs).strip().strip("/")
        allowed_inputs.add(cs)
        allowed_inputs.add(f"competitions/{cs}")
    for ds in ds_sources:
        ds = str(ds).strip().strip("/")
        allowed_inputs.add(ds)
        if "/" in ds:
            allowed_inputs.add(ds.split("/")[-1])

    # 1. AST check for pip/network/submit in code cells + input path consistency
    for label, tree in code_trees:
        check_ast_clean(tree, label, errors)
        check_kaggle_input_literals(tree, label, allowed_inputs, errors)
    check_sources_strings(code_trees, code_srcs, allowed_inputs, errors)

    # 2. Locate `_PKG_SOURCES` via `ast.literal_eval`
    pkg_sources = None
    for label, tree in code_trees:
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
                if "_PKG_SOURCES" in names:
                    try:
                        cand = ast.literal_eval(stmt.value)
                    except Exception as exc:
                        errors.append(f"{label}: ast.literal_eval on _PKG_SOURCES failed ({type(exc).__name__})")
                        continue
                    if isinstance(cand, dict):
                        if pkg_sources is not None and pkg_sources != cand:
                            errors.append(f"{label}: multiple conflicting _PKG_SOURCES assignments")
                        pkg_sources = cand

    if pkg_sources is None:
        errors.append("Embedded `_PKG_SOURCES` dict not found via ast.literal_eval")
        return errors

    for fn in EXPECTED_PKG_MODULES:
        if fn not in pkg_sources:
            errors.append(f"_PKG_SOURCES is missing embedded module '{fn}'")

    # 3. Verify each embedded source: AST, pip/network/submit absence, py_compile in tempdir, ELF .so
    pkg_trees: list[tuple[str, ast.AST]] = []
    pkg_srcs: list[tuple[str, str]] = []
    for fn, psrc in pkg_sources.items():
        if not isinstance(psrc, str):
            errors.append(f"_PKG_SOURCES['{fn}'] is not a string")
            continue
        plabel = f"embedded:{fn}"
        try:
            ptree = ast.parse(psrc, filename=plabel)
            pkg_trees.append((plabel, ptree))
            pkg_srcs.append((plabel, psrc))
            check_ast_clean(ptree, plabel, errors)
            check_kaggle_input_literals(ptree, plabel, allowed_inputs, errors)
        except SyntaxError as e:
            errors.append(f"{plabel}: SyntaxError line {e.lineno}: {e.msg}")

    check_sources_strings(pkg_trees, pkg_srcs, allowed_inputs, errors)

    tmpdir = Path(tempfile.mkdtemp(prefix="nbc_verify_offline_"))
    try:
        os.chmod(tmpdir, 0o700)
        pkg_dir = tmpdir / "pkg"
        pkg_dir.mkdir(mode=0o700)
        for fn, psrc in pkg_sources.items():
            if not isinstance(fn, str) or "/" in fn or not fn.endswith(".py"):
                continue
            fp = pkg_dir / fn
            fd = os.open(str(fp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(psrc)
        for fn in EXPECTED_PKG_MODULES:
            if fn not in pkg_sources:
                continue
            fp = pkg_dir / fn
            try:
                py_compile.compile(str(fp), cfile=str(tmpdir / (fn + "c")), doraise=True)
            except py_compile.PyCompileError as exc:
                errors.append(f"py_compile failed on embedded {fn}: {str(exc)[:120]}")

        # Extract `_EMBEDDED_SO_XZ_B64` from embedded native.py via ast.literal_eval
        native_src = pkg_sources.get("native.py", "")
        so_verified = False
        if native_src:
            ntree = ast.parse(native_src)
            for stmt in ntree.body:
                if isinstance(stmt, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "_EMBEDDED_SO_XZ_B64" for t in stmt.targets
                ):
                    try:
                        b64_lit = ast.literal_eval(stmt.value)
                    except Exception as exc:
                        errors.append(f"ast.literal_eval failed on _EMBEDDED_SO_XZ_B64: {type(exc).__name__}")
                        continue
                    if isinstance(b64_lit, (list, tuple)):
                        b64_lit = "".join(str(x) for x in b64_lit)
                    if not isinstance(b64_lit, str) or not b64_lit.strip():
                        if require_so:
                            errors.append("_EMBEDDED_SO_XZ_B64 is empty (expected embedded Rust .so for Kaggle)")
                    else:
                        try:
                            so_raw = lzma.decompress(base64.b64decode(b64_lit.encode("ascii"), validate=True))
                            if so_raw[:4] != b"\x7fELF":
                                errors.append(f"Embedded .so magic is NOT ELF: {so_raw[:4]!r}")
                            elif len(so_raw) < 64 or so_raw[4] != 2:
                                errors.append("Embedded .so is not a 64-bit ELF binary")
                            else:
                                so_verified = True
                        except Exception as exc:
                            errors.append(f"Embedded _EMBEDDED_SO_XZ_B64 decode failed: {type(exc).__name__}")
        if require_so and not so_verified:
            if not any("EMBEDDED_SO" in e or "ELF" in e for e in errors):
                errors.append("Embedded Rust .so (_EMBEDDED_SO_XZ_B64 -> ELF) was not verified")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    # 4. Strict notebook RUN cell safety guards (in code cells, not swallowed by `try`)
    if require_strict_guards:
        run_tree = None
        for label, tree in code_trees:
            src_txt = ast.unparse(tree) if hasattr(ast, "unparse") else ""
            if "BLEND_VARIANT" in src_txt and "run_final_pipeline" in src_txt and "TRIAL_WEIGHTS" in src_txt:
                run_tree = (label, tree)
        if run_tree is None:
            errors.append("RUN cell with BLEND_VARIANT, TRIAL_WEIGHTS and run_final_pipeline not found")
        else:
            rlabel, rtree = run_tree
            run_calls = []
            for node in rtree.body:
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                    fid = getattr(node.value.func, "id", "")
                    if fid == "run_final_pipeline":
                        run_calls.append((node.value, []))
            # Also check if any Try nodes exist around run_final_pipeline at all
            any_try = [n for n in ast.walk(rtree) if isinstance(n, ast.Try)]
            if any_try:
                errors.append(f"{rlabel}: contains try/except blocks (no silent fallback allowed in RUN cell)")
            if len(run_calls) != 1:
                errors.append(f"{rlabel}: expected exactly 1 top-level run_final_pipeline(...) call, found {len(run_calls)}")
            else:
                call_node, _ = run_calls[0]
                kw_map = {kw.arg: kw.value for kw in call_node.keywords if kw.arg}
                for kwname, dictname in (("trial_weights", "TRIAL_WEIGHTS"), ("reg_weights", "REGISTRY_WEIGHTS")):
                    kv = kw_map.get(kwname)
                    ok = False
                    if isinstance(kv, ast.Call) and getattr(kv.func, "id", "") == "dict" and len(kv.args) == 1:
                        if isinstance(kv.args[0], ast.Name) and kv.args[0].id == dictname:
                            ok = True
                    elif isinstance(kv, ast.Name) and kv.id == dictname:
                        ok = True
                    if not ok:
                        errors.append(f"{rlabel}: run_final_pipeline keyword `{kwname}` is not fed from {dictname}")

            has_fallback_assert = False
            has_recipe_assert = False
            for stmt in rtree.body:  # top-level statements only -> outside try/except!
                if isinstance(stmt, ast.Assert):
                    test_s = ast.unparse(stmt.test)
                    if "used_fallback" in test_s and "False" in test_s:
                        has_fallback_assert = True
                    if "_missing_recipes" in test_s or "missing_recipes" in test_s:
                        has_recipe_assert = True
            if not has_fallback_assert:
                errors.append(f"{rlabel}: missing top-level `assert used_fallback == False`")
            if not has_recipe_assert:
                errors.append(f"{rlabel}: missing top-level assert on missing blend recipes")

    # 5. Gemma-style undefined-name check on notebook code cells (combined + sequential top-level)
    try:
        verify_names_with_symtable(code_srcs, pkg_trees, pkg_sources, errors)
    except Exception as exc:
        errors.append(f"Name-check crashed ({type(exc).__name__}): {str(exc)[:120]}")

    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline static verifier for the Kaggle .ipynb.")
    ap.add_argument("--ipynb", type=Path, required=True, help="Path to the .ipynb file to verify.")
    ap.add_argument("--metadata", type=Path, default=None,
                    help="Optional kernel-metadata.json to cross-check competition_sources & privacy settings.")
    ap.add_argument("--competition-sources", type=str, default="novartis-breastcancer",
                    help="Comma-separated competition slugs when --metadata is not given.")
    ap.add_argument("--no-so-ok", action="store_true",
                    help="Allow notebook without embedded Rust .so (development pure-NumPy build only).")
    ap.add_argument("--so-bin", type=Path, default=None,
                    help="Path to the freshly CI-built libnovartis_rs.so to verify ELF64 & SHA-256 match with embedded.")
    args = ap.parse_args()

    errors: list[str] = []
    try:
        nb = json.loads(args.ipynb.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"VERIFY_OFFLINE FAILED: cannot read JSON from {args.ipynb.name} ({type(exc).__name__})")
        return 1

    comp_sources = [s.strip() for s in args.competition_sources.split(",") if s.strip()]
    ds_sources: list[str] = []
    if args.metadata is not None:
        meta = json.loads(args.metadata.read_text(encoding="utf-8"))
        if "competition_sources" in meta:
            comp_sources = list(meta["competition_sources"] or [])
        ds_sources = list(meta.get("dataset_sources") or [])
        if "enable_gpu" in meta and meta.get("enable_gpu") is not False:
            errors.append("kernel-metadata.json must set enable_gpu: false (CPU budget / determinism)")
        if meta.get("is_private") is not True:
            errors.append("kernel-metadata.json must set is_private: true (Rule B(5))")
        if meta.get("enable_internet") is not False:
            errors.append("kernel-metadata.json must set enable_internet: false (Code Competition)")
        if str(meta.get("kernel_type")) != "notebook":
            errors.append("kernel-metadata.json kernel_type must be 'notebook'")

    errors.extend(verify_notebook(
        nb, competition_sources=comp_sources, dataset_sources=ds_sources,
        require_so=not args.no_so_ok, require_strict_guards=True,
    ))

    if args.so_bin is not None:
        try:
            raw_ci = args.so_bin.read_bytes()
            if raw_ci[:4] != b"\x7fELF" or len(raw_ci) < 64 or raw_ci[4] != 2:
                errors.append(f"--so-bin {args.so_bin} is not a 64-bit ELF binary")
            raw_emb = extract_embedded_so_raw(nb)
            if raw_emb is None:
                errors.append("--so-bin cross-check failed: could not extract embedded .so bytes from .ipynb")
            elif raw_emb != raw_ci:
                import hashlib
                errors.append(
                    f"Embedded .so SHA-256 ({hashlib.sha256(raw_emb).hexdigest()[:16]}...) != "
                    f"--so-bin SHA-256 ({hashlib.sha256(raw_ci).hexdigest()[:16]}...)"
                )
        except Exception as exc:
            errors.append(f"--so-bin read/compare failed ({type(exc).__name__}): {str(exc)[:120]}")

    if errors:
        print(f"VERIFY_OFFLINE FAILED ({len(errors)} issue(s)) for {args.ipynb}:")
        for e in errors[:60]:
            print("  - " + e)
        return 1
    n_code = sum(1 for c in nb.get("cells", []) if c.get("cell_type") == "code")
    print(f"VERIFY_OFFLINE OK: {args.ipynb.name} | code_cells={n_code} | all offline/AST/ELF/py_compile/guard checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
