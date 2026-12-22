# Ewaluacja na teście: baseline, metryki obu strategii, próg 'unknown', macierz pomyłek, 10 najgorszych przykładów.
# Uruchomienie: python src/evaluate.py  (po train.py)
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from torchvision import models

from data import GroceryDataset, class_names, read_split

NUM_CLASSES = 43
names = class_names()


def load_model(strategy):
    model = models.mobilenet_v3_small()
    model.classifier[3] = torch.nn.Linear(1024, NUM_CLASSES)
    model.load_state_dict(torch.load(f"models/{strategy}.pt", map_location="cpu"))
    return model.eval()


def predict_probs(model, split):
    """Zwraca (prawdopodobieństwa N x 43, prawdziwe etykiety N)."""
    loader = torch.utils.data.DataLoader(GroceryDataset(split), batch_size=64)
    probs, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            probs.append(torch.softmax(model(x), dim=1).numpy())
            labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


# 1. Baseline bez uczenia głębokiego: zawsze przewiduj najczęstszą klasę z train
train_labels = [label for _, label in read_split("train")]
majority = max(set(train_labels), key=train_labels.count)
test_labels = np.array([label for _, label in read_split("test")])
base = np.full_like(test_labels, majority)
print(f"Baseline (zawsze '{names[majority]}'): acc {accuracy_score(test_labels, base):.3f} "
      f"macro-F1 {f1_score(test_labels, base, average='macro'):.3f}")

# 2. Obie strategie na val i teście; do dalszych etapów wybieramy lepszą wg val macro-F1
results = {}
for strategy in ["frozen", "finetune"]:
    model = load_model(strategy)
    val_probs, val_y = predict_probs(model, "val")
    test_probs, test_y = predict_probs(model, "test")
    val_f1 = f1_score(val_y, val_probs.argmax(1), average="macro")
    test_pred = test_probs.argmax(1)
    results[strategy] = (val_f1, val_probs, val_y, test_probs, test_y)
    print(f"{strategy}: val macro-F1 {val_f1:.3f} | test acc {accuracy_score(test_y, test_pred):.3f} "
          f"macro-F1 {f1_score(test_y, test_pred, average='macro'):.3f}")

best = max(results, key=lambda s: results[s][0])
val_f1, val_probs, val_y, test_probs, test_y = results[best]
test_pred = test_probs.argmax(1)
print("Wybrany model:", best)

# 3. Próg 'unknown' dobrany na val: 5. percentyl pewności poprawnych predykcji,
#    czyli 95% poprawnych odpowiedzi na val ma pewność powyżej progu.
val_conf = val_probs.max(1)
threshold = float(np.percentile(val_conf[val_probs.argmax(1) == val_y], 5))
test_conf = test_probs.max(1)
accepted = test_conf >= threshold
print(f"Próg unknown: {threshold:.3f} | odrzucono {1 - accepted.mean():.1%} testu | "
      f"acc na zaakceptowanych {accuracy_score(test_y[accepted], test_pred[accepted]):.3f}")

# 4. Zapis informacji o modelu (później dla /model-info w API)
info = {"model": "mobilenet_v3_small", "strategy": best, "classes": names, "threshold": threshold,
        "test_accuracy": float(accuracy_score(test_y, test_pred)),
        "test_macro_f1": float(f1_score(test_y, test_pred, average="macro"))}
json.dump(info, open("models/model_info.json", "w"), indent=2, ensure_ascii=False)

# 5. Macierz pomyłek
fig, ax = plt.subplots(figsize=(16, 16))
ConfusionMatrixDisplay.from_predictions(test_y, test_pred, labels=range(NUM_CLASSES), display_labels=names,
                                        xticks_rotation="vertical", include_values=False, ax=ax)
plt.tight_layout()
plt.savefig("reports/confusion_matrix.png")

# 6. 10 najgorszych przykładów: najmniejsze prawdopodobieństwo prawdziwej klasy
paths = [p for p, _ in read_split("test")]
true_prob = test_probs[np.arange(len(test_y)), test_y]
worst = np.argsort(true_prob)[:10]
plt.figure(figsize=(15, 7))
for i, idx in enumerate(worst):
    plt.subplot(2, 5, i + 1)
    plt.imshow(Image.open(paths[idx]))
    plt.title(f"prawda: {names[test_y[idx]]}\nmodel: {names[test_pred[idx]]} ({test_conf[idx]:.2f})", fontsize=9)
    plt.axis("off")
    print(f"najgorszy {i + 1}: {paths[idx]} prawda={names[test_y[idx]]} model={names[test_pred[idx]]}")
plt.tight_layout()
plt.savefig("reports/worst_10.png")
