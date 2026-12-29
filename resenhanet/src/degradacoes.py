"""Degradações sintéticas: uma por imagem, com intensidade e gerador aleatório explícitos."""
import cv2
import numpy as np


def deg_sal_pimenta(img, dens, rng):
    h, w = img.shape[:2]
    atingido = rng.random((h, w)) < dens
    sal = rng.random((h, w)) < 0.5
    out = img.copy()
    out[atingido & sal] = 255
    out[atingido & ~sal] = 0
    return out


def deg_ruido_gaussiano(img, sigma, rng):
    ruido = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + ruido, 0, 255).astype(np.uint8)


def deg_blur(img, sigma, rng):
    ks = int(2 * np.ceil(3 * sigma) + 1)
    return cv2.GaussianBlur(img, (ks, ks), sigmaX=sigma)


def deg_cor(img, forca, rng):
    # um canal ganha (1+forca), outro perde (1-forca), um fica igual; a ordem é sorteada
    ganhos = rng.permutation(np.array([1 + forca, 1.0, 1 - forca], np.float32))
    return np.clip(img.astype(np.float32) * ganhos, 0, 255).astype(np.uint8)


def deg_corpos(img, raio, rng):
    # corpos sólidos de cor aleatória espalhados pela imagem (manchas de sujeira)
    out = img.copy()
    h, w = img.shape[:2]
    for _ in range(int(rng.integers(15, 26))):
        centro = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        eixos = (int(raio), int(rng.integers(raio, int(raio * 1.5) + 1)))
        cor = [int(c) for c in rng.integers(0, 256, 3)]
        cv2.ellipse(out, centro, eixos, float(rng.uniform(0, 180)), 0, 360, cor, -1)
    return out


DEG_FN = {"sal_pimenta": deg_sal_pimenta, "ruido_gaussiano": deg_ruido_gaussiano, "blur": deg_blur,
          "cor": deg_cor, "corpos": deg_corpos}


def degradar(img, nome, nivel, rng):
    return DEG_FN[nome](img, nivel, rng)
