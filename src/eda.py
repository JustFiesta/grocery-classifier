# EDA: liczność klas w podziałach, przykładowe obrazy, rozdzielczości, duplikaty i wycieki między podziałami.
# Uruchomienie: python src/eda.py  -> wykresy w reports/eda/
import hashlib
import os
from collections import Counter

import matplotlib.pyplot as plt
from PIL import Image

from data import class_names, read_split

OUT = "reports/eda/"
os.makedirs(OUT, exist_ok=True)
names = class_names()
splits = {s: read_split(s) for s in ["train", "val", "test"]}

# 1. Liczba obrazów i klas w każdym podziale
for s, items in splits.items():
    counts = Counter(label for _, label in items)
    print(f"{s}: {len(items)} obrazów, {len(counts)} klas, "
          f"min {min(counts.values())} / max {max(counts.values())} obrazów na klasę")

missing = set(range(len(names))) - {label for _, label in splits["val"]}
print("Klasy nieobecne w val:", [names[i] for i in sorted(missing)])

# 2. Wykres rozkładu klas (train i test)
plt.figure(figsize=(14, 5))
for s in ["train", "test"]:
    counts = Counter(label for _, label in splits[s])
    plt.bar(names, [counts[i] for i in range(len(names))], alpha=0.6, label=s)
plt.xticks(rotation=90)
plt.ylabel("liczba obrazów")
plt.legend()
plt.tight_layout()
plt.savefig(OUT + "class_distribution.png")

# 3. Przykładowe obrazy: po jednym z 16 pierwszych klas
plt.figure(figsize=(12, 12))
shown = {}
for path, label in splits["train"]:
    if label not in shown and len(shown) < 16:
        shown[label] = path
for i, (label, path) in enumerate(shown.items()):
    plt.subplot(4, 4, i + 1)
    plt.imshow(Image.open(path))
    plt.title(names[label])
    plt.axis("off")
plt.tight_layout()
plt.savefig(OUT + "examples.png")

# 4. Rozdzielczości obrazów
sizes = Counter(Image.open(p).size for items in splits.values() for p, _ in items)
print("Rozdzielczości (szer., wys.):", sizes.most_common(5))

# 5. Duplikaty: identyczne pliki (ten sam hash MD5) w obrębie i pomiędzy podziałami
hashes = {}
for s, items in splits.items():
    for path, _ in items:
        h = hashlib.md5(open(path, "rb").read()).hexdigest()
        hashes.setdefault(h, []).append((s, path))
dups = [v for v in hashes.values() if len(v) > 1]
leaks = [v for v in dups if len({s for s, _ in v}) > 1]
print(f"Grup duplikatów: {len(dups)}, w tym między podziałami (wyciek): {len(leaks)}")
for v in leaks[:5]:
    print("  ", v)
