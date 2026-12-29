"""Filtros clássicos, um casado com cada degradação."""
import cv2
import numpy as np

from .estatisticas import abertura_fechamento, estatisticas, sigma_ruido


def _psf_gaussiana(shape, sigma):
    h, w = shape
    y = np.arange(h) - h // 2
    x = np.arange(w) - w // 2
    g = np.exp(-(x[None, :] ** 2 + y[:, None] ** 2) / (2 * sigma ** 2))
    return np.fft.ifftshift(g / g.sum())


def wiener_gauss(img, sigma, nsr=0.005):
    """Deconvolução de Wiener no domínio da frequência, assumindo PSF gaussiana de desvio `sigma`."""
    H = np.fft.fft2(_psf_gaussiana(img.shape[:2], sigma))
    W = np.conj(H) / (np.abs(H) ** 2 + nsr)
    out = np.empty(img.shape, np.float32)
    for c in range(3):
        out[:, :, c] = np.real(np.fft.ifft2(np.fft.fft2(img[:, :, c].astype(np.float32)) * W))
    return np.clip(out, 0, 255).astype(np.uint8)


def gray_world(img):
    f = img.astype(np.float32)
    medias = f.reshape(-1, 3).mean(0)
    f = f * (medias.mean() / np.maximum(medias, 1e-3))
    return np.clip(f, 0, 255).astype(np.uint8)


# --- Ajuste v2 (ruído gaussiano): bilateral adaptativo no lugar da Gaussiana 5x5 ---
# A Gaussiana borra tudo, inclusive o contorno dos olhos, e a CNN errava mesmo com ruído leve (99% -> 78% no nível 1).
# O bilateral só faz média entre vizinhos de COR parecida, então suaviza o ruído sem cruzar bordas.
# A força (sigmaColor) acompanha o ruído estimado: 4 × σ. Medido com k = 2 / 3 / 4 no nível 3 (σ=35): 81% / 93% / 99%.
def bilateral_adaptativo(img):
    return cv2.bilateralFilter(img, 9, max(10.0, 4 * sigma_ruido(img)), 5)


# --- Ajuste v2 (corpos): morfologia só ONDE há mancha + inpainting, no lugar de abertura+fechamento na imagem toda ---
# Na imagem toda, o fechamento apaga o contorno preto fino dos olhos e a CNN deixa de ver a resenha
# (até imagem limpa caía para ~85%). Agora a morfologia só DETECTA as manchas:
#   1. resíduo = |img − abertura+fechamento(img)|: acende em tudo que é menor que o elemento 5x5 (manchas e contornos finos);
#   2. abertura 3x3 na MÁSCARA: apaga as linhas finas (contorno dos olhos) e mantém só as regiões "cheias" (manchas);
#   3. dilatação 3x3 para cobrir a borda da mancha;
#   4. cv2.inpaint (Telea) preenche a máscara a partir dos vizinhos; o resto da imagem fica intacto.
# Limite: manchas maiores que ~3 px de raio não acendem no resíduo e passam direto (por isso os níveis vão até 4 px).
def remover_corpos(img, limiar=60):
    residuo = np.abs(img.astype(np.int16) - abertura_fechamento(img)).max(2)
    mascara = (residuo > limiar).astype(np.uint8)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mascara = cv2.dilate(mascara, np.ones((3, 3), np.uint8))
    return cv2.inpaint(img, mascara * 255, 3, cv2.INPAINT_TELEA)


def criar_filtros(estimador_sigma_blur):
    """Filtro casado de cada degradação. O Wiener usa o σ do blur previsto por `estimador_sigma_blur`
    (nsr = 0,005: menor deconvolui mais forte, mas amplifica artefatos)."""
    def wiener_sigma_estimado(img):
        sigma = float(np.clip(estimador_sigma_blur.predict(estatisticas(img)[None])[0], 0.5, 5.0))
        return wiener_gauss(img, sigma)

    return {
        "limpa": lambda im: im,
        "sal_pimenta": lambda im: cv2.medianBlur(im, 3),
        "ruido_gaussiano": bilateral_adaptativo,
        "blur": wiener_sigma_estimado,
        "cor": gray_world,
        "corpos": remover_corpos,
    }


NOME_FILTRO = {"limpa": "nenhum", "sal_pimenta": "mediana 3x3", "ruido_gaussiano": "bilateral adaptativo",
               "blur": "Wiener σ estimado", "cor": "gray-world", "corpos": "máscara morf. + inpaint"}
