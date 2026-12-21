"""Build a 100% self-contained Kaggle notebook from src/novartis modules.

The produced notebook:
  * requires NO `pip install` (uses only numpy, pandas, scipy, scikit-learn, xgboost, catboost,
    all preinstalled on the standard Kaggle CPU/GPU image — Internet can stay OFF),
  * computes features ONLY from treatment days <= 99 and baseline columns,
  * predicts separate blends for STUDYTYPE == 1 (trial) and STUDYTYPE == 2 (registry),
  * writes a valid `submission.csv` in `/kaggle/working` immediately (constant 0.5 fallback),
    then refines it with a ridge-Cox checkpoint and finally with the bagged ensemble,
  * never prints USUBJID or individual patient rows (aggregate statistics only).
"""
from __future__ import annotations

import argparse
import base64
import json
import lzma
import re
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parent.parent
SRC_DIR = REPO / "src" / "novartis"
OUT_PATH = REPO / "notebooks" / "novartis_submission.ipynb"
DEFAULT_SO = REPO / "rust" / "novartis_rs" / "target" / "release" / "libnovartis_rs.so"

MODULE_ORDER = ("native.py", "data.py", "metric.py", "recipes.py", "rankers.py", "final_pipeline.py")


def native_notebook_cell(native_src: str, so_bytes: bytes | None) -> str:
    """Return a self-contained notebook cell defining global `native` (ModuleType).

    `metric.py`, `rankers.py` and `final_pipeline.py` are inlined after this cell in the
    notebook's global namespace; `clean_module_source` removes their `from . import native`
    lines so they resolve this exact `native` object. If `native` fails to load the
    embedded `.so` (wrong platform, glibc mismatch, `NBC_DISABLE_NATIVE=1`, etc.), it
    exposes `available() -> False` and every caller uses pure NumPy/SciPy immediately.
    """
    b64_literal = '""'
    if so_bytes is not None:
        comp = lzma.compress(so_bytes, preset=6)
        b64 = base64.b64encode(comp).decode("ascii")
        lines = [b64[i:i + 96] for i in range(0, len(b64), 96)]
        b64_literal = "(\n" + "\n".join(f'        "{s}"' for s in lines) + "\n    )"
    src_literal = json.dumps(native_src)
    return (
        "# =====================================================================\n"
        "# Embedded runtime bridge `native` (ctypes to optional Rust/Rayon .so)\n"
        "# The .so is unpacked ONLY to a private temp dir in /tmp (never /kaggle/working).\n"
        "# Set NBC_DISABLE_NATIVE=1 or use fallback to force pure NumPy.\n"
        "# =====================================================================\n"
        "import sys as _sys\n"
        "import types as _types\n\n"
        f"_EMB_SO_B64 = {b64_literal}\n\n"
        "native = _types.ModuleType(\"novartis_native_runtime\")\n"
        "native.__file__ = \"<embedded native.py>\"\n"
        "if _EMB_SO_B64:\n"
        "    native._EMBEDDED_SO_XZ_B64 = _EMB_SO_B64\n"
        "_sys.modules[\"novartis_native_runtime\"] = native\n"
        f"_native_code = {src_literal}\n"
        "exec(compile(_native_code, \"<src/novartis/native.py>\", \"exec\"), native.__dict__)\n"
        "print(f\"[native] Rust FFI backend available: {bool(native.available())} "
        "(pure NumPy fallback is automatic)\")\n"
    )


def clean_module_source(path: Path) -> str:
    src = path.read_text(encoding="utf-8")
    # Drop `from __future__ import annotations` (each notebook cell compiles on its own).
    src = re.sub(r"^[ \t]*from\s+__future__\s+import\s+annotations[^\n]*\n", "", src, flags=re.M)
    # Drop intra-package imports (all referenced symbols are already defined in the notebook globals).
    src = re.sub(
        r"^[ \t]*from\s+\.[A-Za-z0-9_.]*\s+import\s+(?:\([^)]*\)|[^\n]*)\n?",
        "",
        src,
        flags=re.M,
    )
    assert "from ." not in src, f"Unstripped relative import in {path.name}"
    return src.strip("\n")


MD_INTRO = """# Novartis — Breast Cancer Progression Prediction (PFS)
## Gotowy, samodzielny notebook do Code Competition (działa z wyłączonym Internetem, bez `pip install`)

### Co dokładnie przewidujemy i czym jest metryka
- Ryzyko progresji choroby **po 99. dniu** leczenia, wykorzystując wyłącznie historię sprzed badania oraz dane z **pierwszych 99 dni** (tabela `base` i tabele długie z dniem `<= 99`).
- Plik wyjściowy: **`submission.csv`** w `/kaggle/working` z dokładnie dwiema kolumnami `USUBJID` oraz `prediction`.
- Metryka konkursu to **Domain-Stratified Harrell's C-index**:
  `Score = 0.5 * C(STUDYTYPE == 1) + 0.5 * C(STUDYTYPE == 2)` (liczone jak `concordance_index(PROGRESSDAY, -prediction, PROGRESS)`).
  - Wyższa wartość `prediction` = **wyższe ryzyko wcześniejszej progresji**.
  - Każda z dwóch grup `STUDYTYPE` (`1` = badania kliniczne, `2` = rejestry real-world) ma **dokładnie połowę wagi**, więc łączymy rangi/probity **wewnątrz każdej grupy osobno**.

### Reguły i limity konkursu (sprawdzone na stronie Rules / Overview)
- **Reguła B(5) (`COMPETITION USE ONLY`)**: danych konkursu wolno używać **wyłącznie dla udziału w konkursie i na Kaggle.com**; nie wolno ich publikować, przekazywać, duplikować ani udostępniać osobom spoza konkursu (osobom, które nie zaakceptowały reguł). Dlatego:
  - ten notebook przetwarza dane **w 100% w środowisku Kaggle**;
  - w logach drukowane są **tylko statystyki zbiorcze** (nigdy `USUBJID` ani wiersze pojedynczych pacjentów);
  - nie wysyłaj ZIP-a z danymi konkursu na GitHub ani na publiczne dyski chmurowe.
- **Code Requirements**: submisja tylko przez Notebooks, limit **CPU ≤ 9 h** lub **GPU ≤ 9 h**, **Internet OFF** (nasz kod nie robi żadnych `pip install` ani pobierania modeli — używa standardowych pakietów z obrazu Kaggle: `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `catboost`).
- **Limity submisji**: maks. **3 submisje na dzień**, maks. **2 Final Submissions** (zaznaczane ręcznie na końcu konkursu!). Public Leaderboard liczony jest na **35%** testu (prywatny na **65%**) — przy ok. 120 pacjentach trial na publicznym LB błąd losowy wynosi ok. ±0.02–0.03 (zaokrąglenie do dwóch miejsc po przecinku dodatkowo daje ±0.005).
- **Terminy (23:59 UTC)**: Entry & Team Merger Deadline **11 marca 2027**, Final Submission Deadline **18 marca 2027**. Czas pracy w przyszłości można sprawdzić na `Overview → Timeline`.

### Jak uruchomić na Kaggle (5 kroków)
1. Na stronie konkursu kliknij **Join Competition / Accept Rules** (musisz być zarejestrowany na liście uczestników, aby notebook mógł czytać dane podczas submisji).
2. W Kaggle wybierz **Code → New Notebook → File → Import Notebook** i wskaż plik `novartis_submission.ipynb`.
3. W prawym panelu notebooka upewnij się, że:
   - w **Data** jest dodane źródło danych tego konkursu (*Add Data → Competition Data* — katalog z `train.csv` i `test.csv`),
   - **Internet** jest **Off** (domyślnie dla submisji konkursowej; nasz kod nie potrzebuje Internetu),
   - accelerator: **CPU** (nasz kod jest zoptymalizowany na CPU i nie wymaga GPU).
4. Kliknij **Save Version → Save & Run All (Commit)** — poczekaj na zakończenie pełnego przebiegu (szacunkowo **~10–30 minut na CPU**, czyli wielokrotnie poniżej limitu 9 h). Po zakończeniu sprawdź w zakładce *Output*, że powstał plik `submission.csv`.
5. Na stronie konkursu przejdź do **Submissions → Submit Predictions**, wybierz zapisaną wersję swojego notebooka i kliknij **Submit**.
"""

MD_METHOD = """### Skąd pochodzą receptury i dlaczego używamy różnych modeli dla różnych grup `STUDYTYPE`

Wszystkie 1,146 osób w `train.csv` pochodzą ze **studiów rejestrowych (`STUDYTYPE = 2`)**. Zestaw testowy zawiera dodatkowo pacjentów **z badań klinicznych (`STUDYTYPE = 1`)**, których nie ma w treningu. Metryka waży obie grupy po 50%. Prowadzi to do dwóch wniosków:

1. **Lokalne CV na `train.csv` mierzy wyłącznie połowę registry** — jest pomocne do kontroli zdrowego sensu modelu, ale **nie** przewiduje dokładnie wyniku na pacjentach z badań klinicznych (`STUDYTYPE=1`).
2. **Cechy zależne od intensywności rejestrowania w protokole** (liczby wizyt w tabelach długich `n_*`, sumy raportowanych zdarzeń `SAECOUNT`, `CTCCOUNT`, `MHCOUNT`, `CMCOUNT`, liczby kodów MedDRA/ATC, flagi tych kodów `SAESOC_*` itd.) mogą mieć inny sens lub rozkład w grupie trial niż w registry. Dodatkowo **`QRSINTERV` i `PRINTERV` w EKG są w badaniach klinicznych (`STUDYTYPE=1`) praktycznie całkowicie puste** (jak zanotowali twórcy publicznych rozwiązań) — dlatego **w ogóle nie liczymy cech QRS/PR**.

W notebooku budujemy i łączymy cztery publicznie udokumentowane receptury (własna, samodzielna implementacja na czystym numpy/scipy/sklearn/xgboost/catboost; dziękujemy autorom poniższych publicznych materiałów):
- **`bio`** — 6 modeli typu *probit-rank ensemble* w stylu notebooka **[Novartis BC V1 Probit Ensemble](https://www.kaggle.com/code/caoyupeng/novartis-bc-v1-probit-ensemble)** (`caoyupeng` / SpeedSci, licencja Apache 2.0, public LB **0.71**):
  - cechy `COMPACT_V3` (155 nazw czysto biologicznych i behawioralno-klinicznych: stadium, czas od rozpoznania, przerzuty do narządów, odbiór steroidowy/receptorowy, wcześniejsze leczenie i **recency** `1/(1+dni/τ)` wraz z wyrażeniami `liver × ...`, sumaryczne parametry czynnościowe VS (ciśnienie, *shock index*), ECOG, jakość życia i oczyszczone QTcF Fridericia — **zero liczników wizyt, zero sum SAE/CTC/MH/CM, zero flag kodów `SOC/HLGT/ATC`, zero QRS/PR**).
  - członkowie i stałe wagi: `Poly2KernelPairwise` (0.26), `GapPoly2` (0.16), `SplinePair` (0.10), `PairElasticNet` (0.08), `CoxRidge` (0.10), wieloskalowy `CatBoost SurvivalAft` (0.30, cztery skale szumu Normal).
  - Raportowane przez autora CV 5×5 na realnym train: ok. **0.650–0.653** dla pojedynczych członków liniowo-jądrowych i ok. **0.646** dla CatBoost AFT. Publiczny wynik całego notebooka na Kaggle: **0.71**.
- **`moh`** — 6-modelowy blend **`v5`** w stylu publicznego repozytorium Mohsena Alihosseiniego **[github.com/mohsen-alihosseini/Kaggle_NB](https://github.com/mohsen-alihosseini/Kaggle_NB)** (plik `config.py` i opis w `EXPERIMENTS.md`; nasza własna implementacja modeli, tabela cech o 536 kolumnach zweryfikowana z jego formułami):
  - korzysta **wyłącznie** z zestawów pozbawionych liczników AE/conmed/mh i liczników harmonogramu (`dom_nocount`, `noschedcore_dom`, `curated_nocount`), cech recency i iloczynów wątrobowych `D_*`.
  - Członkowie: elastic-net Cox (`alpha=0.03, l1_ratio=0.9` na `dom_nocount` i `alpha=0.04` na `noschedcore_dom`), XGBoost stumps (`max_depth=1`, 5 ziaren na `curated_nocount`), liniowy pairwise ranker (`l2=0.75`), ExtraTrees na rezyduum martingale i kernelowy pairwise ranker poly-2 (`l2=0.015`). Wagi równe (unikanie *greedy* doboru wag na OOF, który się przeucza).
  - Z publicznej sondy testowej zautora (`t1`, predykcja tej receptury na grupie trial i stała wartość na registry) wynika wynik na publicznej części pacjentów trial ok. **C ≈ 0.74** (szum zaokrąglenia i próbki ok. ±0.01–0.02).
- **`core3`** — pierwotne trio z **[Breasts and Hope.](https://www.kaggle.com/code/prvsiyan/breasts-and-hope)** (`prvsiyan`, licencja Apache 2.0, public LB **0.71**): połączenie rang `CoxRidge` na `CORE1` + `XGBCox` na `NOSCHED1` + `ExtraTrees` na rezyduum martingale na `CORE1`, na cechach `fe_v1_plain` (żadnych liczników `n_*` w `CORE1` ani `NOSCHED1`, żadnych flag `SPARSE` w `CORE1`, brak QRS/PR). Autor publicznego notebooka oraz zespół Mohsena podawali dla tego trio wynik ok. **trial C ≈ 0.76** na publicznej połowie pacjentów trial (szum próbkowania ~120 osób wynosi ±0.02–0.03).
- **`fork`** — receptura **`ForkClinical`** z forków `kalidenaiarys` (**LB 0.71**, [link](https://www.kaggle.com/code/kalidenaiarys/novartis-lb-0-71-clinical-cox-domain-ranks)) odtworzona w opisie `prvsiyan`: oparta na `CORE1`/`NOSCHED1` i wąskich boosterach klinicznych (`p_`, `m_`, `r_`, `s_`, `e_`, `q_`). Głównie na połowę registry (`STUDYTYPE=2`), która jest dokładnie tą domeną, na której trenujemy (`train.csv`).

#### Dwie sensowne wersje pod limit 2 Final Submissions (`BLEND_VARIANT` w `CONFIG`):
- **`BLEND_VARIANT = 1` (domyślny)**:
  - **Trial (`STUDYTYPE=1`)**: `0.45 * bio + 0.35 * core3 + 0.20 * moh` — połowa wag na cechy w 100% wolne od sum zdarzeń niepożądanych/liczników (`bio` i `moh`), a `core3` wnosi trio o najwyższym publicznie zgłoszonym wyniku na trialu.
  - **Registry (`STUDYTYPE=2`)**: `0.40 * fork + 0.35 * bio + 0.25 * core3`.
- **`BLEND_VARIANT = 2` (u standby na drugą Final Submission — trial w 100% bez sum SAE/CTC/MH/CM)**:
  - **Trial**: `0.65 * bio + 0.35 * moh` (oba zbiory cech nie używają w ogóle sum `SAECOUNT/CTCCOUNT/MHCOUNT/CMCOUNT` ani flag kodów `SPARSE`).
  - **Registry**: `0.50 * fork + 0.50 * bio` (dwie receptury o publicznym LB 0.71).

#### Ważna uczciwa uwaga o walidacji lokalnej w tym repo
Ten notebook na Kaggle trenuje się na **oficjalnych danych konkursu wewnątrz Kaggle**. Sam skrypt został wcześniej sprawdzony technicznie (kształty, kolejność ID, brak NaN, poprawne formaty, kierunek wskaźnika Harrell's C na wzorcu kontrolnym z silnym sygnałem, działanie fallbacków oraz zachowanie na pustych tabelach długich i na 6-wierszowym zbiorze testowym) na **syntetycznych danych zastępczych**. Wskaźniki C liczone na danych syntetycznych mają charakter jedynie techniczny (test dymny kodu), natomiast **wspomniane wyżej wyniki LB 0.71 i trial C 0.74–0.76 to wyniki autorów publicznych receptur mierzone na prawdziwych danych Kaggle**, nie gwarancja naszego blendu. Z drugiej strony, dobieranie modeli poprzez *sztuczny trial stress-test* z doklejaniem liczb Poissona do `SAECOUNT` na trainie publicznie okazało się **mylące** (receptury zoptymalizowane pod tę symulację straciły na prawdziwych pacjentach `STUDYTYPE=1`) — dlatego poniżej traktujemy te metryki tylko jako informacyjny kontekst registry, a stałe wagi ustalamy a priori.

#### Mechanika trenowania i bezpieczeństwa
- Selekcja użytecznych kolumn oraz wszystkie imputacje i skalowania są liczone **tylko na wierszach treningowych danego foldu** (zero wycieku z walidacji lub testu).
- Bagging: `SEEDS` (domyślnie 3 powtórzenia) × `N_SPLITS` (domyślnie 5 foldów, stratyfikowanych po zdarzeniu progresji i kwartylu czasu `PROGRESSDAY`) plus trening refit na 100% danych treningowych; predykcja testowa dla receptury to kombinacja 50/50 ranków probitowych średniej z baggingu i modelu z pełnego refitu (obliczane osobno dla grup trial i registry). Z każdej receptury model trenujemy na wszystkich 1,146 pacjentach registry i **stosujemy ją tylko do tej połowy testu, dla której jest przeznaczona** (`test.STUDYTYPE` czytane z tabeli `test.csv`, nigdy zgadywane z pozycji wierszy).
- Potrójny fallback: od razu zapisujemy poprawny `submission.csv` z wartościami `0.5`, następnie szybki ridge-Cox na cechach kompaktowych, a na końcu pełny ensemble (jeśli jakaś pojedyncza receptura lub fold się nie powiedzie, pozostałe działające receptury nadal tworzą blend z przenormalizowanymi wagami).
"""

CONFIG_CELL = '''from __future__ import annotations

import os
import re
import time
import warnings
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

# Keep thread counts conservative and predictable on Kaggle's CPU/GPU runners.
# MP_WORKERS parallelizes independent fold/full-recipe fits via multiprocessing (1 thread each).
# When MP_WORKERS == 1, fits run sequentially in one process using N_THREADS for BLAS/Rayon.
N_THREADS = min(4, max(1, (os.cpu_count() or 2)))
MP_WORKERS = int(os.environ.get("NBC_MP_WORKERS", str(min(4, max(1, os.cpu_count() or 1)))))
os.environ.setdefault("NBC_THREADS", str(N_THREADS))
os.environ.setdefault("OMP_NUM_THREADS", str(N_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(N_THREADS))

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================================
# CONFIG — ustawienia użytkownika (na prawdziwy Submit zostaw QUICK = False!)
# ============================================================================
NBC_DATA_DIR = None        # np. "/kaggle/input/novartis-breastcancer" lub None (automatyczne wykrywanie /kaggle/input)
BLEND_VARIANT = 1          # 1 = domyślny wzbogacony blend; 2 = trial w 100% bez sum SAE/CTC/MH/CM (dla 2. Final Submission)
SEEDS = (2026, 2027, 2028) # 3 powtórzenia CV do baggingu (domyślnie ~10–30 min na CPU Kaggle)
N_SPLITS = 5               # liczba foldów w każdym powtórzeniu
QUICK = False              # True tylko do szybkiego testu dymnego (mniejsze iteracje XGB/CatBoost)! NIE na submisję.
RUN_CV = True              # True = bagging po foldach + metryki OOF; False = same treningi na pełnym train (5x szybciej)

# Folder wyjściowy: na Kaggle zawsze /kaggle/working (stąd konkurs bierze submission.csv).
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("novartis_working")
OUT_DIR = Path(os.environ.get("NBC_OUT", str(WORK_DIR)))
OUT_DIR.mkdir(parents=True, exist_ok=True)
os.environ["NBC_THREADS"] = str(N_THREADS)

print(f"Config ready: BLEND_VARIANT={BLEND_VARIANT}, SEEDS={SEEDS}, N_SPLITS={N_SPLITS}, QUICK={QUICK}, RUN_CV={RUN_CV}")
print(f"Threads per seq run={N_THREADS}, MP_WORKERS={MP_WORKERS}, logical CPUs={os.cpu_count()}, OUT_DIR={OUT_DIR}")
'''


def package_bootstrap_cell(module_sources: dict[str, str], so_bytes: bytes | None) -> str:
    """Self-contained bootstrap cell writing a real Python package into a private /tmp dir.

    Why a real on-disk package in /tmp (never in `OUT_DIR` / `/kaggle/working`):
    `multiprocessing` with the `spawn` start method pickles worker entry points by
    qualified module name and imports them in fresh interpreters. Functions defined in a
    Jupyter cell live in `__main__` (`__file__` is None inside ipykernel) and cannot be
    unpickled by `spawn` children. Writing the original package modules to
    `tempfile.mkdtemp(prefix="nbc_rt_pkg_")` (0700, outside `OUT_DIR`) and importing them as
    `nbc_rt_pkg.*` makes `spawn` pools work identically in Jupyter and plain Python.

    The Rust `.so` (when built & embedded) is xz/lzma-compressed + base64-encoded inside
    `nbc_rt_pkg/native.py` (module-level `_EMBEDDED_SO_XZ_B64` global, read by `native.py`).
    Loading it uses memory -> `/tmp` private dir via `native.py`'s own logic, with instant
    pure NumPy fallback when unavailable or when `NBC_DISABLE_NATIVE=1`.
    """
    if so_bytes is not None:
        comp = lzma.compress(so_bytes, preset=6)
        b64 = base64.b64encode(comp).decode("ascii")
        chunks = [b64[i:i + 96] for i in range(0, len(b64), 96)]
        lit = "(\n" + "\n".join(f'    "{s}"' for s in chunks) + "\n)\n"
        module_sources = dict(module_sources)
        emb_block = "_EMBEDDED_SO_XZ_B64 = " + lit.rstrip("\n") + "\n\n"
        base_src = module_sources["native.py"]
        m_fut = re.search(r"^from __future__ import annotations[^\n]*\n", base_src, flags=re.M)
        if m_fut:
            pos = m_fut.end()
            module_sources["native.py"] = base_src[:pos] + "\n" + emb_block + base_src[pos:]
        else:
            module_sources["native.py"] = emb_block + base_src
        compile(module_sources["native.py"], "nbc_rt_pkg/native.py", "exec")

    lines = ["_PKG_SOURCES = {"]
    for k in MODULE_ORDER:
        lines.append(f"    {k!r}: {module_sources[k]!r},")
    lines.append("}")
    dict_literal = "\n".join(lines)

    code = rf'''from __future__ import annotations

import os as _os
import sys as _sys
import tempfile as _tempfile
from pathlib import Path as _Path

# Private temp dir in the OS temp directory (typically /tmp on Kaggle; NEVER /kaggle/working
# or OUT_DIR). It holds pure Python source files (plus only the public-repo Rust .so that was
# embedded as code — never competition data, patient IDs or predictions).
{dict_literal}

_PKG_ROOT = _Path(_tempfile.mkdtemp(prefix="nbc_rt_pkg_"))
try:
    _os.chmod(_PKG_ROOT, 0o700)
except Exception:
    pass
_PKG_DIR = _PKG_ROOT / "nbc_rt_pkg"
_PKG_DIR.mkdir(mode=0o700)
(_PKG_DIR / "__init__.py").write_text(
    '"""Self-contained Novartis survival runtime package (written to private /tmp)."""\n',
    encoding="utf-8",
)
for _fn, _src in _PKG_SOURCES.items():
    (_PKG_DIR / _fn).write_text(_src, encoding="utf-8")
# Ensure spawned `spawn` workers inherit this directory via `sys.path` in preparation data.
_sys.path.insert(0, str(_PKG_ROOT))

import nbc_rt_pkg.native as native  # noqa: E402
import nbc_rt_pkg.data as _m_data  # noqa: E402
import nbc_rt_pkg.metric as _m_metric  # noqa: E402
import nbc_rt_pkg.recipes as _m_recipes  # noqa: E402
import nbc_rt_pkg.rankers as _m_rankers  # noqa: E402
import nbc_rt_pkg.final_pipeline as _m_fp  # noqa: E402

# Bind module-level globals used by the EDA, RUN and VERIFY cells below.
ID = _m_data.ID
TABLES = _m_data.TABLES
find_data_root = _m_data.find_data_root
load_split = _m_data.load_split
validate_train_labels = _m_data.validate_train_labels
run_final_pipeline = _m_fp.run_final_pipeline

# When Rust loaded on the parent, point `NBC_RUST_LIB` at the already-extracted .so so
# spawned workers load the exact same shared library immediately (still honoring
# `NBC_DISABLE_NATIVE=1`, which `native.available()` checks dynamically).
if native.available() and getattr(native, "_LIB_PATH", None):
    _os.environ["NBC_RUST_LIB"] = str(native._LIB_PATH)
else:
    _os.environ.pop("NBC_RUST_LIB", None)

print(f"[native] Rust FFI backend available: {{bool(native.available())}} (pure NumPy fallback is automatic)")
print(f"[runtime] Self-contained package 'nbc_rt_pkg' ready for multiprocessing spawn (temp outside OUT_DIR)")
'''
    compile(code, "<pkg_bootstrap_cell>", "exec")
    return code


def build(nb_out: Path = OUT_PATH, so_path: Path | None = None, embed_so: bool = True) -> Path:
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(MD_INTRO), nbf.v4.new_markdown_cell(MD_METHOD)]
    cells.append(nbf.v4.new_code_cell(CONFIG_CELL))

    so_bytes = None
    if embed_so:
        cand = Path(so_path) if so_path is not None else DEFAULT_SO
        if cand.is_file():
            so_bytes = cand.read_bytes()
            print(f"[build] Embedding Rust .so from {cand} ({len(so_bytes)} bytes raw)")

    module_sources = {fname: (SRC_DIR / fname).read_text(encoding="utf-8") for fname in MODULE_ORDER}
    for fname, src in module_sources.items():
        compile(src, f"src/novartis/{fname}", "exec")
    cells.append(nbf.v4.new_code_cell(package_bootstrap_cell(module_sources, so_bytes)))

    cells.append(nbf.v4.new_markdown_cell(
        "## Podgląd danych (tylko statystyki zbiorcze)\n"
        "Poniższa komórka ładuje oficjalne pliki konkursu w środowisku Kaggle i drukuje wyłącznie liczebności, kształty tabel "
        "oraz rozkład progresji — bez wypisywania identyfikatorów pacjentów lub wierszy pacjentów (Reguła B(5))."
    ))

    EDA_CELL = '''from __future__ import annotations

data_root = find_data_root(str(NBC_DATA_DIR) if NBC_DATA_DIR else None)
train_base, train_tabs = load_split(data_root, "train")
test_base, test_tabs = load_split(data_root, "test")
validate_train_labels(train_base)

print(f"Data root: {data_root}")
print(f"train.csv shape: {train_base.shape} | test.csv shape: {test_base.shape}")
print(f"train STUDYTYPE counts: {train_base['STUDYTYPE'].value_counts().to_dict()}")
print(f"test  STUDYTYPE counts: {test_base['STUDYTYPE'].value_counts().to_dict()}")
print(f"train progression rate (PROGRESS=1): {train_base['PROGRESS'].mean():.4f}")
_q = np.quantile(train_base["PROGRESSDAY"].to_numpy(float), [0, 0.25, 0.5, 0.75, 1])
print(f"train PROGRESSDAY min/q25/median/q75/max: {np.round(_q, 1).tolist()}")
print("Long tables (row counts in train / test, patients with >=1 row in day <=99 window):")
for _t in TABLES:
    _df_tr, _df_te = train_tabs.get(_t), test_tabs.get(_t)
    print(f"  {_t:10s}: {_df_tr.shape} / {_df_te.shape}")
'''
    compile(EDA_CELL, "<eda_cell>", "exec")
    cells.append(nbf.v4.new_code_cell(EDA_CELL))

    RUN_CELL = '''from __future__ import annotations

# Variant 1: balanced hybrid (public trial evidence + pure biological compact recipes).
# Variant 2: trial blend with ZERO AE/CTC/CM/MH count sums (only `bio` and `moh` count-free sets).
OUT_DIR = Path(OUT_DIR)
OUT_DIR.mkdir(parents=True, exist_ok=True)
BLEND_VARIANT_NUM = int(str(BLEND_VARIANT).strip().upper().lstrip("V"))
if BLEND_VARIANT_NUM == 2:
    TRIAL_WEIGHTS = {"bio": 0.65, "moh": 0.35}
    REGISTRY_WEIGHTS = {"fork": 0.50, "bio": 0.50}
else:
    TRIAL_WEIGHTS = {"bio": 0.45, "core3": 0.35, "moh": 0.20}
    REGISTRY_WEIGHTS = {"fork": 0.40, "bio": 0.35, "core3": 0.25}

EXPECTED_BLEND_KEYS = tuple(sorted(
    {k for k, w in TRIAL_WEIGHTS.items() if float(w) > 0}
    | {k for k, w in REGISTRY_WEIGHTS.items() if float(w) > 0}
))
assert EXPECTED_BLEND_KEYS in (("bio", "core3", "fork", "moh"), ("bio", "fork", "moh")), (
    f"Unexpected blend recipes for BLEND_VARIANT={BLEND_VARIANT}: {EXPECTED_BLEND_KEYS}"
)

# Immediate format-only fallback file written ONCE at the very start (never re-adopted on failure).
# `test.csv` IDs are the source of truth because Kaggle replaces test.csv for hidden scoring.
_te_ids_init = pd.read_csv(Path(data_root) / "test.csv", usecols=[ID], dtype={ID: str})[ID].astype(str).values
_ss_path_init = Path(data_root) / "sample_submission.csv"
if _ss_path_init.is_file():
    _ss_init = pd.read_csv(_ss_path_init, dtype={ID: str})
    if ID in _ss_init.columns:
        _ss_ids_init = _ss_init[ID].astype(str).values
        if len(_ss_ids_init) == len(_te_ids_init) and set(_ss_ids_init) == set(_te_ids_init):
            _te_ids_init = _ss_ids_init
pd.DataFrame({ID: _te_ids_init, "prediction": np.full(len(_te_ids_init), 0.5, dtype=float)}).to_csv(
    OUT_DIR / "submission.csv", index=False
)
print(f"Initial format-only file written ({len(_te_ids_init)} rows); running strict pipeline (fail loud).")

t_run0 = time.perf_counter()
# Deliberately NO swallowing try/except here: a real training error must fail the notebook run.
results = run_final_pipeline(
    data_root=str(data_root),
    out_dir=OUT_DIR,
    seeds=tuple(int(s) for s in SEEDS),
    n_splits=int(N_SPLITS),
    quick=bool(QUICK),
    run_cv=bool(RUN_CV),
    save_summary_csv=False,          # keep /kaggle/working clean: only submission.csv
    trial_weights=dict(TRIAL_WEIGHTS),
    reg_weights=dict(REGISTRY_WEIGHTS),
    mp_workers=int(MP_WORKERS),
    rayon_threads=int(N_THREADS),
)
used_fallback = bool(results.get("used_fallback", True)) if isinstance(results, dict) else True
assert used_fallback == False, "run_final_pipeline reported used_fallback=True — refusing silent fallback!"

_test_parts = (results.get("test_blend_parts") or {}) if isinstance(results, dict) else {}
_missing_recipes = [k for k in EXPECTED_BLEND_KEYS if k not in _test_parts]
assert not _missing_recipes, (
    f"Expected blend recipes missing from test_blend_parts: {_missing_recipes} (have {sorted(_test_parts)})"
)
print(f"Pipeline finished cleanly in {time.perf_counter() - t_run0:.1f}s with recipes {list(EXPECTED_BLEND_KEYS)}.")
'''
    compile(RUN_CELL, "<run_cell>", "exec")
    cells.append(nbf.v4.new_code_cell(RUN_CELL))

    cells.append(nbf.v4.new_markdown_cell(
        "## Końcowa kontrola pliku `submission.csv`\n"
        "Sprawdzamy plik wczytany ponownie z dysku: dokładne nazwy kolumn (`USUBJID`, `prediction`), komplet unikalnych "
        "identyfikatorów zgodnych z `sample_submission.csv`, wartości skończone (brak `NaN`/`Inf`) oraz brak zbędnych plików "
        "w folderze wyjściowym `/kaggle/working`."
    ))

    VERIFY_CELL = '''from __future__ import annotations

# ID truth is test.csv (Kaggle replaces it with hidden patients at scoring time).
_te_ids_v = pd.read_csv(Path(data_root) / "test.csv", usecols=[ID], dtype={ID: str})[ID].astype(str).values
_te_ids_order = list(_te_ids_v)
sample_sub_check = None
_ss_path_v = Path(data_root) / "sample_submission.csv"
if _ss_path_v.is_file():
    sample_sub_check = pd.read_csv(_ss_path_v, dtype={ID: str})
    if ID in sample_sub_check.columns:
        _ss_v = sample_sub_check[ID].astype(str).values
        if len(_ss_v) == len(_te_ids_v) and set(_ss_v) == set(_te_ids_v):
            _te_ids_order = list(_ss_v)

sub_final = pd.read_csv(OUT_DIR / "submission.csv", dtype={ID: str})
assert list(sub_final.columns) == [ID, "prediction"], f"Wrong columns: {list(sub_final.columns)}"
assert len(sub_final) == len(_te_ids_v), f"Wrong length vs test.csv: {len(sub_final)} vs {len(_te_ids_v)}"
assert sub_final[ID].is_unique, "Duplicate IDs"
assert set(sub_final[ID].values) == set(_te_ids_v), "ID set mismatch with test.csv"
sub_final = sub_final.set_index(ID).loc[_te_ids_order].reset_index()
sub_final.to_csv(OUT_DIR / "submission.csv", index=False)

_pred_vals = sub_final["prediction"].to_numpy(dtype=float)
assert np.isfinite(_pred_vals).all(), "NaN/Inf found in predictions!"

# Only submission.csv should remain in /kaggle/working on Kaggle.
if Path("/kaggle/working").is_dir() and OUT_DIR.resolve() == Path("/kaggle/working").resolve():
    for _extra in OUT_DIR.iterdir():
        if _extra.is_file() and _extra.name != "submission.csv":
            _extra.unlink()

print("SUBMISSION VERIFIED OK")
print(f"File: {OUT_DIR / 'submission.csv'} | rows={len(sub_final)} | columns={list(sub_final.columns)}")
print(f"prediction min/mean/median/max: {_pred_vals.min():.4f} / {_pred_vals.mean():.4f} / {np.median(_pred_vals):.4f} / {_pred_vals.max():.4f}")
'''
    compile(VERIFY_CELL, "<verify_cell>", "exec")
    cells.append(nbf.v4.new_code_cell(VERIFY_CELL))

    nb.cells = cells
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    nb_out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(nb_out))
    return nb_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build self-contained Kaggle submission notebook.")
    ap.add_argument("--so", type=Path, default=None, help="Path to libnovartis_rs.so to embed (base64+xz).")
    ap.add_argument("--no-so", action="store_true", help="Build pure-Python fallback notebook without embedded .so.")
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()
    p = build(args.out, so_path=args.so, embed_so=not args.no_so)
    # Enforce clean metadata: no executed outputs, no execution_count.
    nb_chk = nbf.read(str(p), as_version=4)
    for c in nb_chk.cells:
        if c.cell_type == "code":
            c["outputs"] = []
            c["execution_count"] = None
    nbf.write(nb_chk, str(p))
    print(f"Notebook written: {p} ({p.stat().st_size / 1024:.1f} KB)")
