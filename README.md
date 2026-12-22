# Grocery Store – klasyfikacja produktów spożywczych (AiPO, kategoria A9)

Klasyfikacja zdjęć produktów spożywczych (43 klasy ogólne) ze zbioru
[Grocery Store Dataset](https://github.com/marcusklasson/GroceryStoreDataset) (licencja MIT).
Pipeline: transfer learning (PyTorch, `mobilenet_v3_small`) → ONNX → INT8 → FastAPI w Dockerze.

## Przygotowanie (lokalnie, Windows/Linux)
Wymagane: [uv](https://docs.astral.sh/uv/), git.
```
uv sync
git clone --depth 1 https://github.com/marcusklasson/GroceryStoreDataset.git data/GroceryStoreDataset
```

## Checkpoint 1: EDA, trening, ewaluacja
```
uv run python src/eda.py        # wykresy w reports/eda/
uv run python src/train.py      # trening obu strategii, wagi w models/
uv run python src/evaluate.py   # metryki, macierz pomyłek, 10 najgorszych przykładów
```

### GPU / CPU
Te same polecenia działają z kartą NVIDIA i bez niej. `train.py` sam używa GPU (CUDA), jeśli jest dostępne,
a w przeciwnym razie liczy na CPU. Nic nie trzeba zmieniać.
- z GPU (RTX 3060): kilka minut,
- tylko CPU: ok. 30 min (ok. 1 min na epokę fine-tuningu).

Wytrenowane wagi są w repozytorium (`models/*.pt`), więc `evaluate.py` można uruchomić bez ponownego treningu.
