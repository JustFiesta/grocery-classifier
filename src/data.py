# Wczytywanie oficjalnego podziału zbioru Grocery Store (klasy ogólne, 43 klasy).
import random

import torch
from PIL import Image

from preprocess import preprocess

ROOT = "data/GroceryStoreDataset/dataset/"


def read_split(name):
    """Zwraca listę (ścieżka_do_obrazu, klasa_ogólna) z pliku train.txt / val.txt / test.txt."""
    items = []
    for line in open(ROOT + name + ".txt"):
        path, fine, coarse = line.strip().split(", ")  # linia: "train/Fruit/Apple/.../x.jpg, 0, 0"
        items.append((ROOT + path, int(coarse)))       # klasę szczegółową (fine) pomijamy
    return items


def class_names():
    """Lista nazw 43 klas ogólnych; indeks listy = numer klasy."""
    names = {}
    for line in open(ROOT + "classes.csv").readlines()[1:]:  # [1:] pomija nagłówek
        cols = line.strip().split(",")
        names[int(cols[3])] = cols[2]  # kolumny: 2 = nazwa klasy ogólnej, 3 = jej numer
    return [names[i] for i in range(len(names))]


class GroceryDataset(torch.utils.data.Dataset):
    """Dataset dla DataLoadera: zwraca (tensor 3x224x224, numer klasy)."""

    def __init__(self, split, train=False):
        self.items = read_split(split)
        self.train = train  # augmentacja tylko na zbiorze treningowym

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        image = Image.open(path)
        if self.train and random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)  # jedyna augmentacja: odbicie lustrzane
        return torch.from_numpy(preprocess(image)), label
