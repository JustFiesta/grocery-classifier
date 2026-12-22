# Stan prac

Ostatnia aktualizacja: 2026-12-22. Ten plik czytaj na początku każdej sesji, żeby wiedzieć, gdzie skończyliśmy.

## Harmonogram (z `docs/WYMAGANIA.md`)
| Termin | Co | Status |
|---|---|---|
| 22.12.2026 | Deklaracja (A9) + link do repo | wysłane przez autora |
| 06.01.2027 | PDF prezentacji 1 do prowadzącego | do zrobienia |
| 07.01.2027 | Checkpoint 1: kod, wagi PyTorch, metryki, raport z treningu + prezentacja (4 min) | **gotowe w repo** |
| 13.01.2027 | PDF prezentacji 2 | – |
| 14.01.2027 | Checkpoint 2: eksport ONNX, test zgodności, model INT8, benchmark + prezentacja (ONNX vs PyTorch) | następny etap |
| 21.01.2027 | Ukończony projekt w repo + informacja na Teams | – |

## Zrobione (checkpoint 1)
- Środowisko uv (`pyproject.toml`): PyTorch cu128 na Windows/Linux, PyPI na macOS; grupa `train` (nie trafi do Dockera).
- Pipeline etapów 1–2 wymagań: `src/preprocess.py`, `data.py`, `eda.py`, `train.py`, `evaluate.py`.
- Wyniki: `models/finetune.pt` (wybrany), `models/frozen.pt`, `models/model_info.json` (klasy, próg 0,51, metryki testu).
- Raporty: `reports/EDA.md`, `TRENING.md`, `ANALIZA_BLEDOW.md`, `experiments.csv`, wykresy.
- `DECISIONS.md`: 8 wpisów (minimum spełnione; dopisujemy dalej).
- Poza repo (folder nadrzędny `AiPO/`): `prezentacje/` (pptx + pdf + `build_deck_0701.py`), `powtorka-7-01.md`.

Kluczowe liczby: finetune test acc 0,846 / macro-F1 0,779; frozen 0,709 / 0,614; baseline 0,111 / 0,005; publikacja 0,852.

## Otwarte sprawy po stronie autora
- Imię i nazwisko na slajdzie 1 + eksport PDF + wysyłka 06.01.
- Commit `reports/TRENING.md` i `reports/ANALIZA_BLEDOW.md` (jeśli jeszcze nie).
- Własne słowa w komentarzach do 10 najgorszych przykładów.

## Następne kroki (checkpoint 2, wymagania 3–6)
1. `src/export_onnx.py`: `torch.onnx.export` z dynamicznym batchem; opset i typ eksportera do raportu; `onnx.checker`; zrzut z Netron (wejście/wyjście) robi autor.
2. Test zgodności PyTorch ↔ ONNX Runtime na **całym teście**: max i średnia różnica, `np.testing.assert_allclose(rtol=1e-3, atol=1e-5)`, odsetek zgodnych predykcji, analiza rozbieżności (różnica top-1 vs top-2).
3. `src/quantize.py`: `quantize_static` (kalibracja 100–500 próbek z train) + `quantize_dynamic`; metryka przed/po; spadek > 2 pkt proc. → analiza i próba naprawy (per-channel, wykluczenie węzłów).
4. `src/benchmark.py`: PyTorch CPU (`eval` + `inference_mode`) vs ORT FP32 vs ORT INT8; warm-up ≥ 10, ≥ 100 pomiarów, mediana i p95 [ms], batch 1 i 8, jawna liczba wątków; tabela: CPU, RAM, rozmiar plików [MB].
5. Zależności: `onnx`, `onnxruntime` (główne, bo potrzebne też w API) – dodać przez `uv add` po zgodzie autora.
6. Prezentacja 2 (4–5 slajdów: eksport ONNX i porównanie z PyTorch); skrypt wzorcowy w `AiPO/prezentacje/build_deck_0701.py`; potem `powtorka-14-01.md` poza repo.

## Później (do 21.01, wymagania 7–10)
- `api/main.py` (FastAPI: `POST /predict` top-k + `unknown`, `GET /health`, `GET /model-info`; walidacja 4xx; preprocessing z `src/preprocess.py`).
- Dockerfile + docker-compose (onnxruntime bez torch, rozmiar obrazu do raportu, wariant FP32/INT8 ze zmiennej środowiskowej).
- `tests/` (pytest: zgodność ONNX, preprocessing API vs trening, `/predict` na 2–3 przykładach w repo).
- README od zera na czystej maszynie; raport 6–10 stron; `AI_USAGE.md` z przykładem pomyłki AI (np. AI dodało niewymaganą instrukcję treningu na Kaggle – wyłapane przez autora; wcześniej commit z trailerem Co-Authored-By).

## Zasady współpracy (ustalone z autorem)
- Robimy wyłącznie to, co wynika z `docs/WYMAGANIA.md`.
- Claude nie commituje ani nie pushuje; proponuje podział na commity i komunikaty.
- Kod maksymalnie prosty (KISS) – autor broni każdej linii bez AI.
