# Preprocessing obrazu BEZ PyTorch (tylko NumPy + Pillow).
# Ta sama funkcja jest używana w treningu, w API i w testach – dzięki temu wejście modelu jest zawsze identyczne.
import numpy as np
from PIL import Image

SIZE = 224  # rozmiar wejścia, na którym trenowano modele z torchvision (ImageNet)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # średnie kanałów RGB z ImageNet
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)   # odchylenia kanałów RGB z ImageNet


def preprocess(image):
    """PIL.Image -> tablica float32 o kształcie (3, 224, 224)."""
    image = image.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    x = np.asarray(image, dtype=np.float32) / 255.0  # (224, 224, 3), wartości 0..1
    x = (x - MEAN) / STD                              # normalizacja jak przy pretrenowaniu
    return x.transpose(2, 0, 1)                       # (3, 224, 224) – PyTorch/ONNX chcą kanałów na początku
