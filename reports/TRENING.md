# Raport z treningu (checkpoint 1)

## Ustawienia
| | |
|---|---|
| Model bazowy | `mobilenet_v3_small`, wagi ImageNet (torchvision `IMAGENET1K_V1`) |
| Nowa warstwa końcowa | `classifier[3]`: Linear 1024 → 43 |
| Dane | oficjalny podział: train 2640, val 296, test 2485; 43 klasy ogólne |
| Wejście | 224×224, normalizacja ImageNet, augmentacja: losowe odbicie lustrzane (p=0,5) |
| Funkcja straty / optymalizator | cross-entropy / Adam |
| Batch / epoki | 32 / 15 |
| Strategia `frozen` | zamrożony backbone (`model.features`), uczony tylko klasyfikator, lr = 1e-3 |
| Strategia `finetune` | uczona cała sieć, lr = 1e-4 |
| Wybór checkpointu | epoka z najwyższym val macro-F1 (test nieużywany do wyboru) |
| Ziarno | `torch.manual_seed(0)`, `random.seed(0)` |
| Sprzęt | NVIDIA RTX 3060; oba treningi razem ok. 8 min |

Log wszystkich epok: `reports/experiments.csv`. Krzywe uczenia: `reports/curves.png`.

## Wyniki
| Model | Najlepsza epoka | val macro-F1 | test accuracy | test macro-F1 |
|---|---|---|---|---|
| Baseline: zawsze najczęstsza klasa (Apple) | – | – | 0,111 | 0,005 |
| `frozen` | 14 | 0,544 | 0,709 | 0,614 |
| **`finetune`** | 13 | **0,639** | **0,846** | **0,779** |
| Referencja: DenseNet-169 + SVM (Klasson i in. 2019) | – | – | 0,852 | – |

Próg `unknown` (dobrany na val): 0,51. Odrzuca 5,4% obrazów testowych; na zaakceptowanych accuracy = 0,876.

![Krzywe uczenia](curves.png)

## Wnioski
1. **Fine-tuning jest wyraźnie lepszy** od zamrożonego backbone'u (+0,165 macro-F1 na teście). Cechy z ImageNet nie wystarczają do rozróżnienia podobnych produktów (np. cytrusów), trzeba je dostosować.
2. **Zamrożony backbone przeucza się od ok. 4. epoki:** strata train spada prawie do zera, strata val rośnie z 1,09 do 1,37. Uczy się tylko klasyfikator (~635 tys. parametrów), który zapamiętuje zbiór treningowy.
3. **Fine-tuning też ma lukę train/val** (train loss 0,02 vs val loss ~0,7), ale strata val stabilizuje się po 6. epoce zamiast rosnąć.
4. **Wynik jest bliski referencji** (0,846 vs 0,852 accuracy) przy modelu ok. 10× mniejszym (6 MB vs DenseNet-169 ~57 MB). Porównanie jest przybliżone: publikacja podaje 46 klas ogólnych, obecny zbiór ma 43.
5. **Macro-F1 (0,779) jest niższe od accuracy (0,846)**, bo słabiej rozpoznawane są małe klasy, np. Red-Grapefruit F1 0,35, Lemon 0,41, Ginger 0,48. Najlepiej rozpoznawane są produkty w kartonach z wyraźnym nadrukiem (Juice, Soy-Milk, Soyghurt: F1 ≥ 0,99).
6. **Val jest mały (296 obrazów) i nie zawiera 6 klas**, więc metryki na val są zaszumione (np. frozen skacze między 0,46 a 0,55 macro-F1 z epoki na epokę). Wybór epoki i progu jest przez to mniej pewny.
7. **Wartości na val różnią się minimalnie między GPU a CPU** (frozen: 0,549 w treningu na GPU, 0,544 w ewaluacji na CPU). Wynika to z drobnych różnic numerycznych obliczeń zmiennoprzecinkowych.

Analiza błędów: `reports/ANALIZA_BLEDOW.md`.
