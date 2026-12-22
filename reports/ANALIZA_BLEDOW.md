# Analiza błędów: 10 najgorszych przykładów z testu

Model: `finetune`. „Najgorsze” = najmniejsze prawdopodobieństwo przypisane prawdziwej klasie.
Obrazy: `reports/worst_10.png`; macierz pomyłek: `reports/confusion_matrix.png`.

![10 najgorszych](worst_10.png)

| # | Plik (test/…) | Prawda | Model (pewność) | Komentarz |
|---|---|---|---|---|
| 1 | Vegetables/Ginger/Ginger_004.jpg | Ginger | Asparagus (0,88) | Imbir zajmuje tylko górną połowę kadru; dolna połowa to plastikowe opakowania z zielonymi winogronami i etykietami. Model zareagował na zielone, zapakowane produkty, a nie na imbir. Zdjęcie zawiera kilka produktów, a etykieta opisuje tylko jeden. |
| 2–8 | Fruit/Satsumas/Satsumas_001, 007, 010, 027, 032, 052, 054.jpg | Satsumas | Orange (1,00) | 7 zdjęć tej samej skrzynki (to samo niebieskie pudełko w tle), czyli jedna sesja zdjęciowa w jednym sklepie. Satsumy i pomarańcze mają ten sam kolor i kształt; różnią się głównie wielkością, której na zdjęciu stosu owoców nie widać (brak punktu odniesienia). Model myli tak połowę satsum (34 z 68). |
| 9–10 | Fruit/Pear/Anjou/Anjou_023, 032.jpg | Pear | Apple (1,00) | Gruszki Anjou są okrągławe, zielone z czerwonym rumieńcem i mają naklejki, jak jabłka. W stosie widać głównie górną, okrągłą część owocu, a nie typowy kształt gruszki. Apple to najliczniejsza klasa w treningu (278 obrazów), więc model ma do niej skłonność. |

## Wnioski ogólne
- **Model jest pewny siebie nawet przy błędach.** 9 z 10 najgorszych błędów ma pewność 1,00, więc próg `unknown` (0,51) ich nie wyłapie. Próg pomaga przy niepewnych zdjęciach, ale nie przy systematycznych pomyłkach między podobnymi klasami.
- **Błędy są skorelowane w obrębie jednej sesji zdjęciowej:** podobne zdjęcia tej samej skrzynki są błędnie klasyfikowane razem. To skutek podziału po sklepie: ta skrzynka satsum wygląda jak pomarańcze, które model widział w treningu.
- **Klasa Apple przyciąga błędy:** 88 z 382 błędów na teście to predykcja „Apple”. W macierzy pomyłek kolumna Apple ma wpisy m.in. dla Lime, Mango, Nectarine, Pear i Pepper.
- **Grupy podobnych klas:** cytrusy (Lemon, Orange, Red-Grapefruit, Satsumas, Lime) mają najniższe F1 (0,35–0,56); produkty owsiane (Oatghurt ↔ Oat-Milk) mylą się między sobą.
