# Projekt AiPO – wymagania i kategorie tematów


## Zasady ogólne

Każdy student samodzielnie realizuje ten sam obowiązkowy pipeline (transfer learning → ONNX → INT8 → API w Dockerze), ale na kategorii i zbiorze wybranych z listy, bez tematów spoza niej.

- **Forma:** projekt indywidualny: jeden student, jeden zbiór, obowiązkowa obrona projektu.
- **Wybór tematu:** student sam wybiera kategorię i zbiór z listy (zbiory udostępnione do 11.12 do końca dnia) i deklaruje wybór do 22.12. Jeden zbiór = jeden student w grupie; przy konflikcie decyduje kolejność deklaracji (plik Excel będzie udostępniony wraz z listą zbiorów).
- **Model bazowy:** wybór spośród modeli dopuszczonych dla kategorii (lista w tabeli kategorii). Inny model tylko po zgodzie prowadzącego.
- **Sprzęt:** trening mieści się w darmowym GPU Kaggle/Colab (łącznie kilka godzin). Wszystkie pomiary czasu inferencji na CPU.
- **Narzędzia AI:** dozwolone. Student deklaruje w raporcie, do czego ich użył, i odpowiada za każdą linię kodu na obronie. Zakaz byłby nieegzekwowalny, więc weryfikacja przenosi się na obronę.
- **Repozytorium:** Git z historią commitów od deklaracji (22.12). Jeden commit z całym projektem tuż przed terminem oznacza pogłębioną obronę.

Harmonogram (zajęcia P1–P5):

| Termin | Zajęcia | Do oddania |
| --- | --- | --- |
| 10.12.2026 (P1) | Wprowadzenie, zasady i tematy projektów | – |
| 22.12.2026 (P2: 17.12 bez zajęć) | – | Deklaracja wyboru kategorii i zbioru + link do repozytorium, wysłane do prowadzącego |
| 07.01.2027 (P3) | Checkpoint 1 | W repozytorium: kod, wytrenowany model PyTorch (checkpoint wag), metryki, raport z treningu z własnymi wnioskami |
| 14.01.2027 (P4) | Checkpoint 2 | W repozytorium: eksport ONNX, test zgodności, model INT8, benchmark |
| 21.01.2027 | – | Warunek obrony w 1. terminie: ukończony projekt w repozytorium + informacja do prowadzącego na Teams |
| Sesja (P5) | Obrona, termin 1. | – |

Na zajęcia 07.01.2027 należy przygotować krótką prezentację (4-5 slajdów) z rezultatami analizy danych oraz uczenia modelu w pytorch i uzyskanymi wynikami. 

Na zajęcia 14.01.2027 należy przygotować krótką prezentację (4-5 slajdów) z rezultatami eksportu modelu do ONNX i porównaniem z pytorch.

Prezentacje należy przesłać dzień wcześniej w formacie PDF do prowadzącego (2026_AiPO_Projekt_0701_Imie_Nazwisko.pdf lub 2026_AiPO_Projekt_1401_Imie_Nazwisko.pdf).

Na zajęciach KAŻDY student prezentuje oba tematy, 4 min. na osobę. 

## Obowiązkowy pipeline

Każdy etap ma wymóg minimalny, który ma dać się sprawdzić w repozytorium albo na obronie. Oznacza to, że ma być zaimplementowany i mechanizm jego działania ZROZUMIANY przez studenta, jeśli z jakiegoś powodu dla danego problemu nie udało się tego zrealizować, to należy przygotować umocowane wynikami uzasadnienie.

1. **Dane.** Podział train/val/test ze stałym ziarnem; test nieużywany do doboru hiperparametrów. Krótka EDA (eksploracyjna analiza danych, ang. exploratory data analysis): rozkład klas lub targetu, przykłady, problemy (niezbalansowanie, duplikaty, wycieki między podziałami).
2. **Transfer learning.** **Porównanie dwóch strategii:** zamrożony backbone + nowa warstwa końcowa vs fine-tuning ostatnich bloków lub całości. **Baseline** bez uczenia głębokiego (klasa większościowa, średnia z train lub model bez pretrenowania). Krzywe uczenia i metryka kategorii na teście.
3. **Eksport do ONNX.** `torch.onnx.export` z dynamicznym rozmiarem batcha; wersja opset i typ eksportera podane w raporcie. Walidacja `onnx.checker`, zrzut z Netron pokazujący wejście i wyjście modelu.
4. **Zgodność PyTorch ↔ ONNX Runtime.** Test na całym zbiorze testowym, nie na jednym przykładzie: maksymalna i średnia różnica wyjść (`np.testing.assert_allclose`, rtol=1e-3, atol=1e-5) oraz odsetek zgodnych predykcji końcowych. Jeśli pojawią się rozbieżne predykcje, krótka analiza zbiorcza: czy dotyczą przykładów na granicy decyzji (np. mała różnica między dwiema najlepszymi klasami). Wiele rozbieżności lub różnice wyjść powyżej tolerancji oznaczają błąd eksportu albo preprocessingu do naprawy.
5. **Benchmark CPU.** Jeden skrypt, te same wejścia dla trzech wariantów: PyTorch CPU (`eval` + `torch.inference_mode`), ONNX Runtime FP32, ONNX Runtime INT8. **Warm-up ≥ 10 iteracji, ≥ 100 pomiarów, mediana i p95 w ms, batch 1 i batch 8, jawnie ustawiona liczba wątków.** Model CPU, RAM i rozmiar plików modeli (MB) w tabeli. **Porównanie trzech wariantów wykonuje się na komputerze (PC/laptop); w ścieżce embedded/mobilnej dodatkowo czas inferencji na urządzeniu docelowym.**
6. **Kwantyzacja INT8.** **Statyczna (`quantize_static`) z kalibracją na 100–500 próbkach z train**, dla porównania dynamiczna (`quantize_dynamic`). Metryka przed i po kwantyzacji. Spadek > 2 pkt proc. wymaga analizy i próby naprawy (np. per-channel, wykluczenie wrażliwych węzłów itd.).
7. **API.** FastAPI lub równoważne: `POST /predict` realizujący cel modelu, `GET /health`, `GET /model-info` (wariant FP32/INT8, wersja, metryki z testu). Walidacja wejścia: zły format lub za duży plik zwraca 4xx. **Preprocessing w API bez PyTorch/torchvision** (NumPy, Pillow, OpenCV), z testem zgodności z preprocessingiem treningowym.

    - **tutaj możliwe jest odejście od webowego API, na rzecz indywidualnych preferencji studenta, tzn. jeśli ktoś interesuje się technologiami embedded, może pokazać działanie i interfejs na platformach wbudowanych (jeśli posiada) takich jak Raspberry Pi czy ESP. Jeśli ktoś preferuje technologie mobilne, może być to prosta aplikacja mobilna. Na urządzeniu docelowym model musi działać w formacie ONNX przez ONNX Runtime (np. Raspberry Pi, Android, iOS). Mikrokontrolery (np. ESP32), na których ONNX Runtime nie działa i potrzebny jest inny format modelu, tylko po indywidualnym uzgodnieniu z prowadzącym. Sprzęt zapewnia student.**

8. **Docker.** Uruchomienie jednym poleceniem `docker compose up`. **Obraz zawiera onnxruntime, bez PyTorch i CUDA; rozmiar obrazu w raporcie.** Model ładowany raz przy starcie, wariant wybierany zmienną środowiskową.

    - **jeśli ktoś wybrał w punkcie 7. ścieżkę embedded/mobilną to Docker nie ma zastosowania, ale należy dostarczyć release projektu i instrukcję uruchomienia tak, aby na "czystej" platformie można było przetestować działanie projektu.**

9. **Testy.** pytest: test zgodności ONNX oraz test `/predict` na 2–3 przykładowych wejściach dołączonych do repozytorium. **W ścieżce embedded/mobilnej zamiast testu `/predict`: test funkcji inferencji na tych samych przykładowych wejściach.**
10. **Raport i README.** README z instrukcją uruchomienia od zera na czystej maszynie. Raport 6–10 stron wg szablonu: dane, model, eksperymenty, tabela benchmarku, analiza kwantyzacji, **decyzje projektowe z uzasadnieniem, deklaracja użycia AI**.

Dodatkowo w repozytorium:

- **`DECISIONS.md`** – dziennik decyzji, min. 8 wpisów: data, decyzja, rozważone alternatywy, uzasadnienie, odnośnik do eksperymentu.
- **Log eksperymentów** – CSV lub MLflow ze wszystkimi uruchomieniami, także nieudanymi.
- **Analiza błędów** – 10 najgorszych przykładów z testu z własnym komentarzem, dlaczego model się pomylił.
- **`AI_USAGE.md`** – narzędzia AI, do których części projektu ich użyto, oraz co najmniej jeden przykład, gdy AI się pomyliło i jak to wykryto.

## Kategorie projektów

Sześć kategorii o wspólnym pipeline; różnią się modelem bazowym, metryką, zachowaniem endpointu i jednym wymogiem specyficznym.

| Kategoria | Dopuszczalne modele bazowe (torchvision, chyba że zaznaczono) | Metryka główna | Wynik predykcji (np. `POST /predict`) | Wymóg specyficzny |
| --- | --- | --- | --- | --- |
| A. Klasyfikacja obrazów | `mobilenet_v2`, `mobilenet_v3_small`, `mobilenet_v3_large`, `resnet18`, `resnet34`, `resnet50`, `efficientnet_b0`–`b2`, `regnet_y_400mf`, `shufflenet_v2_x1_0`, `densenet121`, `convnext_tiny` | macro-F1, accuracy | top-k klas z prawdopodobieństwami | Odrzucanie „nieznanych”: próg pewności dobrany na val, odpowiedź `unknown` poniżej progu; macierz pomyłek |
| B. Detekcja obiektów | `ssdlite320_mobilenet_v3_large`, `ssd300_vgg16`, `fasterrcnn_mobilenet_v3_large_320_fpn`, `fasterrcnn_mobilenet_v3_large_fpn`, `fasterrcnn_resnet50_fpn_v2`, `retinanet_resnet50_fpn_v2`, `fcos_resnet50_fpn` | mAP@0.5 i mAP@0.5:0.95 | lista ramek (klasa, score, bbox) w JSON, opcjonalnie obraz z ramkami | Progi score i IoU NMS konfigurowalne (parametr zapytania lub ustawienie w aplikacji); postprocessing poza grafem opisany w raporcie. INT8 może objąć tylko backbone (`op_types_to_quantize`) |
| C. Segmentacja semantyczna | `lraspp_mobilenet_v3_large`, `deeplabv3_mobilenet_v3_large`, `deeplabv3_resnet50`, `fcn_resnet50`; z `segmentation_models_pytorch`: U-Net, FPN lub DeepLabV3+ z enkoderem ResNet18/34, MobileNetV2 albo EfficientNet-B0 | mIoU, Dice per klasa | maska PNG + udział powierzchni klas w % | IoU per klasa przed i po INT8; analiza, które klasy tracą najwięcej |
| D. Regresja z obrazu | dowolny backbone z kategorii A z regresyjną warstwą końcową | MAE, RMSE (w jednostkach targetu) | wartość liczbowa (lub współrzędne punktów) | Błąd kwantyzacji wyrażony w jednostkach targetu; normalizacja targetu i jej odwrócenie w API |
| E. Wideo (rozpoznawanie akcji) | `r3d_18`, `mc3_18`, `r2plus1d_18`, `s3d` (Kinetics-400) lub dowolny backbone z kategorii A na klatkach + agregacja czasowa (średnia, GRU/LSTM) | accuracy, macro-F1 na klipach | klasa akcji dla klipu; dla dłuższego nagrania predykcje w oknach czasowych | Strategia próbkowania klatek opisana i uzasadniona; sprawdzenie, czy Conv3D faktycznie skwantyzowano i czy INT8 przyspiesza |
| F. Audio / sygnały | dowolny backbone z kategorii A na log-mel spektrogramach; PANNs CNN6/CNN10/CNN14 (AudioSet) | macro-F1, accuracy | klasa dźwięku; dla dłuższego nagrania predykcje w oknach | Spektrogram w API liczony bez torchaudio (NumPy/librosa) i test zgodności z wersją treningową |

Detekcja i wideo są trudniejsze, więc mają złagodzenia: w B dopuszczalna częściowa kwantyzacja, w E benchmark tylko dla batch 1 i klipów 16×112×112. Ultralytics/YOLO tylko po zgodzie prowadzącego i z własnym postprocessingiem w NumPy, bo `model.export(int8=True)` automatyzuje etapy 3–6.

## Obrona projektu

Obrona trwa ok. 15–20 minut na studenta i daje współczynnik, przez który mnożone są punkty za projekt. Podczas obrony nie wolno używać asystentów AI; dokumentacja bibliotek jest dozwolona.

1. **Uruchomienie od zera (3 min).** Prowadzący klonuje repozytorium na swojej maszynie i uruchamia `docker compose up` według README. W ścieżce embedded/mobilnej student uruchamia projekt na własnym urządzeniu z release'u, według README. Brak działania = obrona przerwana i przełożona.
2. **Predykcja na danych prowadzącego (2 min).** Prowadzący wysyła do `/predict` własne próbki spoza zbioru (nowe zdjęcie, nagranie, klip); w ścieżce embedded/mobilnej przez kamerę, mikrofon lub wczytanie pliku na urządzeniu. Student interpretuje wynik i ocenia, czy jest wiarygodny.
3. **Prezentacja (4 min, maks. 5 slajdów).** Zbiór i jego pułapka, kluczowe decyzje, tabela benchmarku, wynik kwantyzacji.
4. **Pytania (6 min).** Prowadzący otwiera wybrany przez siebie plik i prosi o wyjaśnienie fragmentu linia po linii, potem zadaje pytania z dowolnego etapu projektu.


## Źródła

- [ONNX Runtime – dokumentacja](https://onnxruntime.ai/docs/)
