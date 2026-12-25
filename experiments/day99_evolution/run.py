"""Fetch authorized inputs into a private directory and publish aggregates only."""
import ast,hashlib,json,os,re,subprocess,sys,tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent/"codex_day99"
sys.path.insert(0,str(PROJECT))
from actions_compare import fetch

def main():
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="day99-evolution-") as tmp:
        tmp=Path(tmp)
        runtime=tmp/"runtime";runtime.mkdir()
        nb=(PROJECT/"day99_unified.ipynb").read_bytes()
        assert hashlib.sha256(nb).hexdigest()=="3c51d60a53bcd5e93513b0ca656768f401bc259b71e38f23be96479956ed7370"
        code="\n".join("".join(c["source"]) for c in json.loads(nb)["cells"] if c["cell_type"]=="code")
        src=ast.literal_eval(ast.parse(code).body[0].value)
        assert set(src)=={"own_inference.py","unified_engine.py","novartis/__init__.py","novartis/native.py","novartis/data.py","novartis/recipes.py","novartis/rankers.py"}
        for name,value in src.items():
            f=runtime/name;f.parent.mkdir(exist_ok=True,parents=True);f.write_text(value)
        env=os.environ.copy()
        for key in ("KAGGLEBREAST","DAY99_KAGGLE_SECRET","KAGGLE_KEY","KAGGLE_USERNAME","KAGGLE_API_TOKEN"):
            env.pop(key,None)
        env["PYTHONPATH"]=os.pathsep.join(map(str,[runtime,HERE.parent/"day99_vnext",HERE.parent/"day99_pair_audit"]))
        test=subprocess.run([sys.executable,str(HERE/"test_evolution.py")],env=env,capture_output=True,text=True,timeout=120)
        if test.returncode:raise RuntimeError("Synthetic gate failed")
        print("Evolution synthetic native and trajectory tests passed",flush=True)
        data_dir=tmp/"download";data_dir.mkdir()
        root=fetch(data_dir)
        pat=re.compile(r"(RESULT [a-z0-9_]+ C=\d+\.\d+ delta=[+-]\d+\.\d+ wins=\d+/\d+|ELAPSED \d+\.\d+s|Completed \d+/\d+)")
        for flags in ([],["--grouped"]):
            print("Grouped holdouts" if flags else "Fresh 10-fold repeated CV",flush=True)
            result=subprocess.run([sys.executable,str(HERE/"evolution.py"),str(root),"--workers","2",*flags],env=env,capture_output=True,text=True,timeout=4200)
            rows=[line for line in result.stdout.splitlines() if pat.fullmatch(line)]
            if result.returncode or sum(r.startswith("RESULT ") for r in rows)!=23:
                raise RuntimeError("Protected validation failed")
            print("\n".join(rows),flush=True)

if __name__=="__main__":
    try:main()
    except Exception:
        print("Read-only validation halted; private diagnostics omitted",flush=True)
        sys.exit(1)
