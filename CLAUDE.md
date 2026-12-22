# Projekt AiPO – klasyfikacja produktów spożywczych (A9 Grocery Store)

Projekt zaliczeniowy (kategoria A, klasyfikacja obrazów). Pełne wymagania: `docs/WYMAGANIA.md`.
**Na początku sesji przeczytaj `docs/STAN_PRAC.md`** (co zrobione, co dalej). Aktualizuj go na koniec sesji.
Pipeline: transfer learning → ONNX → INT8 → FastAPI w Dockerze.

## NAJWAŻNIEJSZA ZASADA
Autor musi umieć wyjaśnić **każdą linię kodu** na obronie bez pomocy AI.
Dlatego kod ma być maksymalnie prosty. To NIE jest kod produkcyjny.

## Zasady pisania kodu (KISS)
- Najkrótsze działające rozwiązanie. Zero abstrakcji „na zapas”.
- Bez klas, jeśli wystarczy funkcja. Bez dekoratorów, metaklas, generyków, dataclass-ów, typowania na siłę.
- Bez configów YAML, CLI z argparse, loggerów, fabryk, rejestrów. Stałe na górze pliku.
- Jeden skrypt = jeden etap pipeline'u, uruchamiany `python src/xxx.py`, czytany od góry do dołu.
- Tylko standardowe biblioteki ML: torch, torchvision, numpy, pillow, onnx, onnxruntime, fastapi, pytest, scikit-learn, matplotlib.
- Żadnej obsługi błędów, której nie wymagają wymagania (wyjątek: walidacja wejścia w API → 4xx).
- Komentarze tylko tam, gdzie „dlaczego” nie jest oczywiste. Po polsku.
- Plik do ~150 linii. Dłuższy = podziel albo uprość.
- Zanim dodasz zależność lub nowy plik – zapytaj.

## Sposób pracy
- Małe kroki: jeden etap / jeden plik naraz. Po każdym kroku krótko wyjaśnij, co robi kod.
- **Claude NIE robi `git commit`/`push`/`amend`.** Commituje wyłącznie autor (inaczej Claude staje się contributorem).
  Po każdym działającym kroku Claude proponuje komunikat commita – historia commitów jest oceniana.
- Decyzje projektowe dopisuj do `DECISIONS.md` (data, decyzja, alternatywy, uzasadnienie, odnośnik).
- Użycie AI dopisuj do `AI_USAGE.md`, w tym przypadki, gdy AI się pomyliło.
- Środowisko: **uv** (`uv sync`, `uv run python src/xxx.py`). Zależności dodaje się `uv add` / `uv add --group train`.
  Grupa `train` = PyTorch i reszta do treningu; nie trafia do Dockera. Lokalnie torch w wersji CPU.
- **Robimy TYLKO to, czego wymagają `docs/WYMAGANIA.md`.** Żadnych dodatkowych instrukcji, funkcji, plików, opcji.
  Jeśli coś nie wynika z wymagań – nie dodawaj; w razie wątpliwości zapytaj.
- Skrypty uruchamia się z katalogu głównego repo (ścieżki względne, np. `data/`, `models/`).
- API i Docker: **bez torch/torchvision** – preprocessing w NumPy + Pillow (`src/preprocess.py`).

## Planowana struktura (nie dodawaj nic ponad to bez pytania)
```
src/preprocess.py   # wczytanie + resize + normalizacja (NumPy/Pillow) – wspólne dla API i testów
src/data.py         # wczytanie list plików z oficjalnego podziału, Dataset dla PyTorch
src/eda.py          # EDA: rozkład klas, przykłady, duplikaty
src/train.py        # 2 strategie (frozen vs fine-tuning), zapis wag, log CSV, krzywe uczenia
src/evaluate.py     # baseline, metryki na teście, macierz pomyłek, próg 'unknown', 10 najgorszych przykładów
src/export_onnx.py  # eksport + onnx.checker + test zgodności PyTorch vs ONNX
src/quantize.py     # INT8 static (kalibracja) + dynamic, metryki przed/po
src/benchmark.py    # PyTorch vs ORT FP32 vs ORT INT8, batch 1/8, mediana/p95
api/main.py         # FastAPI: /predict, /health, /model-info
tests/              # pytest: zgodność ONNX, preprocessing, /predict
Dockerfile, docker-compose.yml
```

## Przydatne skille / agenci
- `/wyjasnij <plik>` – wyjaśnienie pliku linia po linii (przygotowanie do obrony).
- `/obrona <plik|etap>` – pytania jak od prowadzącego.
- agent `kiss-reviewer` – sprawdza, czy kod da się uprościć.
