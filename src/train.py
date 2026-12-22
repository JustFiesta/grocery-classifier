# Trening: porównanie dwóch strategii transfer learningu na mobilenet_v3_small.
#   frozen   – zamrożony backbone (model.features), uczymy tylko klasyfikator
#   finetune – uczymy całą sieć z mniejszym learning rate
# Uruchomienie: uv run python src/train.py
# Wyniki: models/<strategia>.pt (najlepsza epoka wg val macro-F1), reports/experiments.csv, reports/curves.png
import csv
import os
import random
import time

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import f1_score
from torchvision import models

from data import GroceryDataset

NUM_CLASSES = 43
EPOCHS = 15
BATCH_SIZE = 32
STRATEGIES = {"frozen": 1e-3, "finetune": 1e-4}  # strategia -> learning rate
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

random.seed(0)
torch.manual_seed(0)  # stałe ziarno -> powtarzalne wyniki
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

train_loader = torch.utils.data.DataLoader(GroceryDataset("train", train=True), batch_size=BATCH_SIZE,
                                           shuffle=True)
val_loader = torch.utils.data.DataLoader(GroceryDataset("val"), batch_size=BATCH_SIZE)


def build_model(strategy):
    model = models.mobilenet_v3_small(weights="IMAGENET1K_V1")  # wagi pretrenowane na ImageNet
    if strategy == "frozen":
        for p in model.features.parameters():
            p.requires_grad = False  # backbone się nie uczy
    # ostatnia warstwa: 1024 -> 1000 klas ImageNet zamieniona na 1024 -> 43 nasze klasy
    model.classifier[3] = torch.nn.Linear(1024, NUM_CLASSES)
    return model.to(DEVICE)


def evaluate(model, loader):
    """Zwraca (średnia strata, accuracy, macro-F1) na danym zbiorze."""
    model.eval()
    losses, preds, labels = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            losses.append(torch.nn.functional.cross_entropy(out, y).item())
            preds += out.argmax(1).tolist()
            labels += y.tolist()
    acc = sum(p == t for p, t in zip(preds, labels)) / len(labels)
    return sum(losses) / len(losses), acc, f1_score(labels, preds, average="macro")


history = {}
new_log = not os.path.exists("reports/experiments.csv")
log = open("reports/experiments.csv", "a", newline="")  # "a" = dopisujemy, log zawiera WSZYSTKIE uruchomienia
writer = csv.writer(log)
if new_log:
    writer.writerow(["run_id", "strategy", "lr", "batch_size", "epoch", "train_loss",
                     "val_loss", "val_acc", "val_macro_f1"])
run_id = time.strftime("%Y%m%d-%H%M%S")

for strategy, lr in STRATEGIES.items():
    model = build_model(strategy)
    # optymalizujemy tylko parametry, które mają się uczyć
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best_f1 = -1
    history[strategy] = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = torch.nn.functional.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        train_loss = sum(train_losses) / len(train_losses)
        val_loss, val_acc, val_f1 = evaluate(model, val_loader)
        history[strategy].append((train_loss, val_loss))
        writer.writerow([run_id, strategy, lr, BATCH_SIZE, epoch, round(train_loss, 4),
                         round(val_loss, 4), round(val_acc, 4), round(val_f1, 4)])
        log.flush()
        print(f"{strategy} epoka {epoch}: train_loss {train_loss:.3f} val_loss {val_loss:.3f} "
              f"val_acc {val_acc:.3f} val_f1 {val_f1:.3f}")
        if val_f1 > best_f1:  # zapisujemy tylko najlepszą epokę (wybór na val, nie na teście!)
            best_f1 = val_f1
            torch.save(model.state_dict(), f"models/{strategy}.pt")

# Krzywe uczenia: strata train i val dla obu strategii
for strategy, h in history.items():
    plt.plot([t for t, _ in h], label=f"{strategy} train")
    plt.plot([v for _, v in h], "--", label=f"{strategy} val")
plt.xlabel("epoka")
plt.ylabel("cross-entropy")
plt.legend()
plt.savefig("reports/curves.png")
