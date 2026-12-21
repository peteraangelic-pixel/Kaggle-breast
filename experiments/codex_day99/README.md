# Day 99 | niezależny model ryzyka progresji

Eksperyment do [konkursu Novartis](https://www.kaggle.com/competitions/novartis-breastcancer). Kod do badań konkursowych. Wynik jest względną pozycją w rankingu i nie służy do podejmowania decyzji klinicznych.

## Uruchomienie na Kaggle

1. Sprawdź [regulamin](https://www.kaggle.com/competitions/novartis-breastcancer/rules) i status uczestnictwa na swoim koncie.
2. W prywatnym notebooku konkursowym zaimportuj `day99.ipynb`. Sprawdź, czy źródłem danych jest `novartis-breastcancer`. Wybierz CPU, wyłącz internet.
3. Uruchom wszystkie komórki. Sprawdź tabelę walidacji i komunikat o zapisie `submission.csv`. W sesji interaktywnej plik testowy zawiera wyłącznie przykłady syntetyczne. Kaggle podmienia go podczas oceny.
4. Zapisz wersję z pełnym uruchomieniem. Przed wysłaniem uzgodnij wykorzystanie wspólnego limitu trzech zgłoszeń dziennie. Można wskazać dwa rozwiązania finałowe.

## Co porównać

- Model Coxa z regularyzacją L2 na 36 cechach oraz wariant z 86 cechami wykorzystują m.in. historię leczenia, pomiary i kwestionariusze. Trzeci model dopasowuje płytkie drzewa do ujemnego gradientu straty Coxa. Remisy czasów zdarzeń obsługuje przybliżenie Breslowa.
- Każdy model szereguje pacjentów wewnątrz danego typu badania. Wagi 45%, 30% i 25% są hipotezą startową. Nie dostrajano ich do tablicy wyników.
- Walidacja obejmuje dwie serie po pięć podziałów, ze stratyfikacją względem zdarzenia. W każdym podziale przycinanie, skalowanie i imputacja korzystają wyłącznie z części treningowej. `mean_C` oznacza średni C-index, a `fold_sd` odchylenie wyników między podziałami.
- `no_QS_C` pokazuje wrażliwość na usunięcie pomiarów z obu kwestionariuszy w części walidacyjnej. Trening obejmuje tylko rejestr. Wynik dla badania interwencyjnego, czyli połowa punktacji, pozostaje nieznany. Przy kolejnym eksperymencie porównaj warianty na tych samych podziałach.
- Do publicznego Git nie dodawaj danych, identyfikatorów pacjentów, predykcji, wytrenowanych modeli ani notebooków z wynikami. Nie udostępniaj prywatnie kodu innym zespołom.

## Odtworzenie

W tym katalogu uruchom `python notebook.py`, aby odtworzyć notebook z `model.py`, oraz `python -m unittest -v`, aby sprawdzić metrykę, gradient, zgodność notebooka i przebieg na fikcyjnych danych. Wymagane pakiety to NumPy, pandas, SciPy, scikit-learn oraz threadpoolctl. Przy lokalnym uruchomieniu `python model.py` oczekuje katalogu `data/` o oryginalnej strukturze Kaggle. Nie zawiera danych konkursowych.

## Wersja 2 do zgłoszenia

Do oceny użyj `day99_rank.ipynb`. Notebook trenuje od nowa na całym rejestrze. Łączy rangi czterech modeli (dwa modele Coxa, drzewa z gradientem Coxa, Extra Trees dla reszt martyngałowych) z rankingiem wyuczonym na porównywalnych parach. Oba rankingi mają po 50% wagi. Wewnątrz pierwszego wagi wynoszą kolejno 25%, 35%, 20%, 20%. Wersja pierwsza pozostaje punktem odniesienia do walidacji.

Lokalne testy pod Linuksem wymagają dodatkowo kompilatora C (`cc`). Python komunikuje się z biblioteką przez ctypes. Podziały wykonuje siedem procesów, każdy z jednym wątkiem BLAS. Kompilacja dotyczy tylko lokalnego pomiaru metryki. Notebook konkursowy korzysta z pakietów dołączonych do Kaggle.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python notebook.py
python make_final.py
python -m unittest -v
python benchmark.py /sciezka/do/prywatnych/danych
python sensitivity.py /sciezka/do/prywatnych/danych
```

Pierwszy skrypt porównuje 77 konfiguracji i kombinacji na 5 × 5 podziałach (ziarna 299–303). Drugi porównuje cztery warianty na innych 5 × 5 podziałach (421–425). Scenariusz no_QS ukrywa kwestionariusze, a limited również wybrane cechy tętna, zmian masy ciała i ECOG w walidacji. Kontrole te dotyczą tych samych osób z rejestru. Nie stanowią walidacji na niezależnym badaniu. Do publicznego CI nadaje się wyłącznie zestaw testów na danych syntetycznych.
