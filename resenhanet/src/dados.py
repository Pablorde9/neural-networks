"""Leitura do dataset (train/val/test, cada um com sem_resenha/ e com_resenha/)."""
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import CLASSES, EXTENSOES, IMG_SIZE


def listar(raiz: Path, split: str):
    itens = []
    for rotulo, cls in enumerate(CLASSES):
        arqs = sorted(p for p in (raiz / split / cls).rglob("*") if p.suffix.lower() in EXTENSOES)
        itens += [(p, rotulo) for p in arqs]
    return itens


def carregar_rgb(caminho):
    img = cv2.imread(str(caminho), cv2.IMREAD_COLOR)
    assert img is not None, f"Falha ao ler {caminho}"
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def carregar_split(raiz: Path, split: str, limite: int | None = None):
    """Imagens uint8 (N,128,128,3) e rótulos. `limite` pega só as primeiras de cada classe (teste rápido)."""
    if not (raiz / split).is_dir():
        raise SystemExit(f"Não achei {raiz / split}. Veja a seção 'Dados' do README.")
    itens = listar(raiz, split)
    if limite:
        itens = [it for r in range(len(CLASSES)) for it in [i for i in itens if i[1] == r][:limite]]
    return np.stack([carregar_rgb(p) for p, _ in itens]), np.array([r for _, r in itens])


def para_tensor(imgs_u8):
    """(N,H,W,3) uint8 -> (N,3,H,W) float em [-1, 1], mesma normalização do notebook original."""
    t = torch.from_numpy(np.ascontiguousarray(imgs_u8)).permute(0, 3, 1, 2).float() / 255.0
    return (t - 0.5) / 0.5


class DatasetCache(Dataset):
    def __init__(self, imgs, rotulos, augment=False):
        self.imgs, self.rotulos, self.augment = imgs, rotulos, augment

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        img = self.imgs[i]
        if self.augment and random.random() < 0.5:
            img = img[:, ::-1]
        return para_tensor(img[None])[0], int(self.rotulos[i])
