# EDA – Grocery Store Dataset (43 klasy ogólne)

Wyniki z `src/eda.py`; wykresy w `reports/eda/`.

## Cechy danych
| Podział | Obrazy | Klasy | Min/max obrazów na klasę |
|---|---|---|---|
| train | 2640 | 43 | 16 / 278 |
| val | 296 | 37 | 3 / 29 |
| test | 2485 | 43 | 14 / 276 |

- **Niezbalansowanie:** najliczniejsza klasa (Apple) ma ~17× więcej obrazów niż najmniej liczna → metryka główna macro-F1, nie tylko accuracy. Baseline „zawsze Apple” ma accuracy 0,111 i macro-F1 0,005.
- **Rozdzielczość:** 348×348 (4958 obr.), 348×464 (426), 464×348 (37). Wszystkie skalowane do 224×224.
- **Duplikaty:** brak identycznych plików (MD5), brak wycieków między podziałami.
- **Val jest mały i niepełny:** brak 6 klas (Nectarine, Papaya, Plum, Sour-Milk, Soy-Milk, Garlic). Dobór epoki i progu `unknown` na val nie widzi tych klas.

## Wynik referencyjny
Klasson i in., *A Hierarchical Grocery Store Image Dataset with Visual and Semantic Labels*, WACV 2019 ([arXiv:1901.00711](https://arxiv.org/abs/1901.00711)), Tabela 2:
klasyfikacja ogólna, **accuracy 85,2%**, cechy z DenseNet-169 (pretrenowany na ImageNet) + liniowy SVM, oficjalny podział train/test.
Uwaga: publikacja podaje 46 klas ogólnych, obecna wersja repozytorium ma 43 – porównanie przybliżone.
(Dla 81 klas szczegółowych: fine-tuning DenseNet-169 = 84,0%, Tabela 3.)

## Oficjalny podział
Autorzy udostępniają train/val/test z etykietami (także testu). Zbiór val dodano później (292 obrazy wg README; w pliku 296).

## Konieczność podziału specyficznego
Tak – podział **po sklepie**: wszystkie zdjęcia danej klasy z danego sklepu trafiły albo do train, albo do test (publikacja, sekcja 3).
Zdjęcia z jednej wizyty mają to samo tło i oświetlenie, więc losowy podział zawyżyłby wynik. Używamy oficjalnego podziału bez zmian.
