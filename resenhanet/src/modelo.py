"""CNN de classificação (com/sem resenha) e predição em lote."""
import numpy as np
import torch
import torch.nn as nn

from .dados import para_tensor


class CNNResenha(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classificador = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classificador(self.features(x))


@torch.no_grad()
def prever(modelo, imgs_u8, bs=256):
    modelo.eval()
    device = next(modelo.parameters()).device
    preds = []
    for i in range(0, len(imgs_u8), bs):
        preds.append(modelo(para_tensor(imgs_u8[i:i + bs]).to(device)).argmax(1).cpu().numpy())
    return np.concatenate(preds)
