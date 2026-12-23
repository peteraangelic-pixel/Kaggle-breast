"""One private offline Day99 Unified code submission, manually dispatched only.

Reuses the reviewed peer's isolated Kaggle authentication. Fails closed on
missing limits, missing exact kernel version, or ambiguous submission response.
No automatic retry of any mutating API request. No patient data or predictions
in logs; only fixed status and public aggregate score.
"""
import argparse
import ast
import base64
import hashlib
import json
import lzma
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

COMP="novartis-breastcancer"
BRANCH="refs/heads/codex/day99-survival"
SLUG="novartis-day99-unified"
MESSAGE="Day99 Unified | BIO/MOH + native boost | registry BIO bagging"
NOTEBOOK_SHA256="3c51d60a53bcd5e93513b0ca656768f401bc259b71e38f23be96479956ed7370"

def verify_notebook(path):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=NOTEBOOK_SHA256:
        raise ValueError("Unexpected notebook SHA256")
    nb=json.loads(raw)
    if nb["nbformat"]!=4:raise ValueError("Invalid notebook format")
    code="\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code")
    compile(code,"day99_unified.ipynb","exec")
    if any(c.get("outputs") for c in nb["cells"] if c["cell_type"]=="code"):
        raise ValueError("Notebook contains outputs")
    values={}
    for n in ast.parse(code).body:
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ("SOURCES","NATIVE","DIGEST"):
            values[n.targets[0].id]=ast.literal_eval(n.value)
    lib=lzma.decompress(base64.b64decode(values["NATIVE"]))
    if not lib.startswith(b"\x7fELF") or hashlib.sha256(lib).hexdigest()!=values["DIGEST"]:
        raise ValueError("Native library failed integrity check")
    for name,source in values["SOURCES"].items():compile(source,name,"exec")
    return True

def allowance(api):
    """Missing, unavailable, or malformed allowance prohibits submission."""
    lim=api.competition_get_submission_limits(COMP)
    value=getattr(lim,"num_allowed_now",None)
    if value is None or isinstance(value,bool):raise RuntimeError("Unavailable Kaggle limit")
    value=int(value)
    if value<0:raise RuntimeError("Invalid Kaggle limit")
    return value

def status(x):
    value=getattr(x,"status",None)
    if value is None:return "UNKNOWN"
    return str(getattr(value,"name",value)).split(".")[-1].upper()

def wait_status(check,minutes,sleep=time.sleep):
    deadline=time.monotonic()+minutes*60
    while time.monotonic()<deadline:
        result=check()
        state=status(result)
        if state=="COMPLETE":return result
        if state in ("ERROR","FAILED","CANCELLED","CANCELED"):
            raise RuntimeError("Kaggle run failed")
        if state not in ("PENDING","QUEUED","RUNNING","SCORING","UNKNOWN"):
            raise RuntimeError("Unrecognized Kaggle run status")
        sleep(30)
    raise RuntimeError("Kaggle run still pending; no automatic retry")

def submit_once(api,owner,notebook,root,sleep=time.sleep):
    if allowance(api)<1:raise RuntimeError("No available Kaggle submissions")
    folder=Path(root)/"kernel"
    folder.mkdir(mode=0o700)
    code=folder/"day99_unified.ipynb"
    shutil.copyfile(notebook,code)
    slug=f"{owner}/{SLUG}"
    meta={"id":slug,"title":"Novartis Day99 Unified","code_file":code.name,
          "language":"python","kernel_type":"notebook","is_private":True,
          "enable_internet":False,"enable_gpu":False,"dataset_sources":[],
          "competition_sources":[COMP],"kernel_sources":[]}
    (folder/"kernel-metadata.json").write_text(json.dumps(meta))
    # Exactly one kernel push, private and internet disabled.
    pushed=api.kernels_push(folder=str(folder),timeout=None,acc=None,no_run=False)
    if getattr(pushed,"error",None) or getattr(pushed,"invalid_competition_sources",None):
        raise RuntimeError("Kernel push rejected")
    version=int(getattr(pushed,"version_number",0) or 0)
    if version<1:raise RuntimeError("Missing exact kernel version: refusing submission")
    print(f"Private notebook version {version} pushed; waiting for successful execution",flush=True)
    wait_status(lambda:api.kernels_status(f"{slug}/{version}"),85,sleep)
    print("Private notebook COMPLETE",flush=True)
    # Recheck shared account budget directly before single irreversible call.
    if allowance(api)<1:raise RuntimeError("No remaining Kaggle submissions")
    try:
        submitted=api.competition_submit_code(file_name="submission.csv",
            message=MESSAGE,competition=COMP,kernel=slug,kernel_version=version,quiet=True)
    except Exception:
        raise RuntimeError("Submission response uncertain: inspect Kaggle before retrying") from None
    ref=int(getattr(submitted,"ref",0) or 0)
    if ref<1:raise RuntimeError("Submission response uncertain: do not retry")
    print(f"Submission accepted, reference={ref}",flush=True)
    # No more irreversible actions after this point. A pending result is retained.
    try:
        done=wait_status(lambda:api.get_submission(ref),220,sleep)
        score=float(getattr(done,"public_score"))
        if not math.isfinite(score):raise ValueError("Invalid score")
        print(f"Public score: {score}",flush=True)
        return ref,score
    except Exception:
        print("Submission already accepted; final score unavailable in this run",flush=True)
        return ref,None

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--peer",type=Path,required=True)
    p.add_argument("--notebook",type=Path,default=Path(__file__).with_name("day99_unified.ipynb"))
    p.add_argument("--mode",choices=("probe","submit"),default="probe")
    p.add_argument("--verify-only",action="store_true")
    args=p.parse_args()
    verify_notebook(args.notebook)
    print("Exact tested notebook verified",flush=True)
    if args.verify_only:return 0
    if os.environ.get("GITHUB_ACTIONS")!="true" or os.environ.get("GITHUB_REF")!=BRANCH:
        raise RuntimeError("Network modes require the authorized GitHub branch")
    if args.mode=="submit" and os.environ.get("GITHUB_RUN_ATTEMPT","1")!="1":
        raise RuntimeError("Reruns cannot submit again")
    os.umask(0o077)
    sys.path.insert(0,str(args.peer.resolve()/"scripts"))
    from kaggle_gh_pipeline import setup_kaggle_api_from_secret
    with tempfile.TemporaryDirectory(prefix="day99-kaggle-") as root:
        stage = "authentication"
        print("Kaggle secret available:", bool(os.environ.get("KAGGLEBREAST")), flush=True)
        try:
            api,owner,_=setup_kaggle_api_from_secret(Path(root))
            stage = "allowance"
            print("Remaining submission allowance:",allowance(api),flush=True)
            if args.mode=="submit":
                stage = "duplicate check"
                recent = api.competition_submissions(COMP, page_number=1, page_size=20) or []
                if any(MESSAGE in str(getattr(item, "description", "")) for item in recent):
                    raise RuntimeError("Matching existing submission; refusing duplicate")
                print("No matching existing submissions among recent results", flush=True)
                stage = "submission pipeline"
                submit_once(api,owner,args.notebook,root)
        except Exception as exc:
            # Never include service responses, credentials or patient-level diagnostics.
            response = getattr(exc, "response", None)
            http_status = getattr(response, "status_code", None)
            http_status = http_status if isinstance(http_status, int) else None
            print(f"Kaggle action halted: stage={stage}; exception={type(exc).__name__}; http_status={http_status}", flush=True)
            return 1
    return 0

if __name__=="__main__":
    sys.exit(main())
