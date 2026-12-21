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

import re
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parent.parent
SRC_DIR = REPO / "src" / "novartis"
OUT_PATH = REPO / "notebooks" / "novartis_submission.ipynb"

MODULE_ORDER = ("data.py", "metric.py", "recipes.py", "rankers.py", "final_pipeline.py")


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
N_THREADS = min(4, max(1, (os.cpu_count() or 2)))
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
print(f"Threads={N_THREADS}, OUT_DIR={OUT_DIR}")
'''


def build(nb_out: Path = OUT_PATH) -> Path:
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(MD_INTRO), nbf.v4.new_markdown_cell(MD_METHOD)]
    cells.append(nbf.v4.new_code_cell(CONFIG_CELL))

    for fname in MODULE_ORDER:
        p = SRC_DIR / fname
        body = clean_module_source(p)
        cell_src = f"# =====================================================================\n# Inlined from src/novartis/{fname} (no external repo needed at runtime)\n# =====================================================================\nfrom __future__ import annotations\n\n{body}\n"
        compile(cell_src, f"<{fname}>", "exec")
        cells.append(nbf.v4.new_code_cell(cell_src))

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
if int(BLEND_VARIANT) == 2:
    TRIAL_WEIGHTS = {"bio": 0.65, "moh": 0.35}
    REGISTRY_WEIGHTS = {"fork": 0.50, "bio": 0.50}
else:
    TRIAL_WEIGHTS = {"bio": 0.45, "core3": 0.35, "moh": 0.20}
    REGISTRY_WEIGHTS = {"fork": 0.40, "bio": 0.35, "core3": 0.25}

# Immediate valid fallback file before fitting any ensemble model.
_ss = pd.read_csv(Path(data_root) / "sample_submission.csv", dtype={ID: str})
_ss[ID] = _ss[ID].astype(str)
pd.DataFrame({ID: _ss[ID].values, "prediction": np.full(len(_ss), 0.5, dtype=float)}).to_csv(
    OUT_DIR / "submission.csv", index=False
)
print(f"Immediate fallback written to {OUT_DIR / 'submission.csv'} ({len(_ss)} rows).")

t_run0 = time.perf_counter()
try:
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
    )
    print(f"Pipeline finished cleanly in {time.perf_counter() - t_run0:.1f}s.")
except Exception as exc:
    print("UNEXPECTED pipeline error — keeping safe fallback submission.csv if valid.")
    traceback.print_exc(limit=6)
    # Keep any already-saved checkpoint (baseline ridge-Cox or constant 0.5). If broken, write constant 0.5.
    _ok = False
    try:
        _sub = pd.read_csv(OUT_DIR / "submission.csv", dtype={ID: str})
        assert list(_sub.columns) == [ID, "prediction"] and len(_sub) == len(_ss)
        assert np.isfinite(_sub["prediction"].to_numpy(dtype=float)).all()
        _ok = True
    except Exception:
        _ok = False
    if not _ok:
        pd.DataFrame({ID: _ss[ID].values, "prediction": np.full(len(_ss), 0.5, dtype=float)}).to_csv(
            OUT_DIR / "submission.csv", index=False
        )
        print("Rewrote constant 0.5 fallback submission.csv.")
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

sample_sub_check = pd.read_csv(Path(data_root) / "sample_submission.csv", dtype={ID: str})
sample_sub_check[ID] = sample_sub_check[ID].astype(str)

sub_final = pd.read_csv(OUT_DIR / "submission.csv", dtype={ID: str})
assert list(sub_final.columns) == [ID, "prediction"], f"Wrong columns: {list(sub_final.columns)}"
assert len(sub_final) == len(sample_sub_check), f"Wrong length: {len(sub_final)} vs {len(sample_sub_check)}"
assert sub_final[ID].is_unique, "Duplicate IDs"
# Align exact order to sample_submission.csv and verify identical ID set.
assert set(sub_final[ID].values) == set(sample_sub_check[ID].values), "ID set mismatch with sample_submission"
sub_final = sub_final.set_index(ID).loc[sample_sub_check[ID].values].reset_index()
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
    p = build(OUT_PATH)
    print(f"Notebook written: {p} ({p.stat().st_size / 1024:.1f} KB)")
