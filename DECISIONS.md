# Dziennik decyzji

| # | Data | Decyzja | Rozważone alternatywy | Uzasadnienie | Odnośnik |
|---|------|---------|-----------------------|--------------|----------|
| 1 | 2026-12-22 | Kategoria A (klasyfikacja obrazów) | B, C, D, E, F | Najprostszy pipeline: softmax + próg, bez postprocessingu (NMS, maski, spektrogramy) | `docs/WYMAGANIA.md` |
| 2 | 2026-12-22 | Zbiór A9 Grocery Store | A7 ELPV, A8 AID, A1 PlantDoc | Licencja MIT, mały rozmiar, oficjalny podział train/val/test, łatwo o własne zdjęcia testowe na obronie | – |
| 3 | 2026-12-22 | 43 klasy ogólne zamiast 81 szczegółowych | 81 klas szczegółowych | Mniej klas o bardzo małej liczności; odmiany jabłek/kartony tej samej marki są trudne do odróżnienia i nieistotne dla celu; łatwiejsza interpretacja na obronie | `src/data.py` |
| 4 | 2026-12-22 | Oficjalny podział autorów, bez własnego losowania | losowy podział stratyfikowany | Autorzy dzielili po sklepie (wszystkie zdjęcia klasy z danego sklepu w jednym podziale); losowy podział dałby wyciek tła/oświetlenia i zawyżony wynik; porównywalność z publikacją | `src/eda.py` |
| 5 | 2026-12-22 | Model `mobilenet_v3_small` | resnet18, efficientnet_b0 | Mały plik wag (~6 MB, mieści się w repo), szybka inferencja na CPU, szybki trening | `src/train.py` |
| 6 | 2026-12-22 | Preprocessing w NumPy/Pillow także w treningu | torchvision.transforms w treningu + osobny w API | Jedna funkcja = gwarancja zgodności treningu i API; resize bez przycinania (zdjęcia 348×348 i 348×464, lekka deformacja akceptowalna) | `src/preprocess.py` |
| 7 | 2026-12-22 | Próg `unknown` = 5. percentyl pewności poprawnych predykcji na val | stały próg 0.5; maksymalizacja F1 po progu | Prosty i dobierany na val (nie na teście); 95% poprawnych odpowiedzi na val zostaje zaakceptowanych | `src/evaluate.py` |
| 8 | 2026-12-22 | Do dalszych etapów (ONNX, INT8, API) model z fine-tuningu | zamrożony backbone | Wyższe val macro-F1 (0,639 vs 0,544); frozen przeucza się od ~4. epoki (val loss rośnie, train loss spada) | `reports/experiments.csv`, `reports/curves.png` |
