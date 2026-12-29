"""Estatísticas clássicas da imagem, usadas pelo seletor de filtro e pelo estimador do blur."""
import cv2
import numpy as np

from .config import IMG_SIZE

KERNEL_MORF = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def abertura_fechamento(img):
    return cv2.morphologyEx(cv2.morphologyEx(img, cv2.MORPH_OPEN, KERNEL_MORF), cv2.MORPH_CLOSE, KERNEL_MORF)


_M_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def sigma_ruido(img):
    """Estimativa do σ do ruído gaussiano (método de Immerkær, 1996): a máscara M anula bordas e regiões lisas,
    sobrando quase só o ruído; a média do |resultado| é proporcional ao σ."""
    cinza = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = cinza.shape
    return float(np.sqrt(np.pi / 2) / (6 * (w - 2) * (h - 2)) * np.abs(cv2.filter2D(cinza, -1, _M_IMMERKAER)[1:-1, 1:-1]).sum())


NOMES_ESTAT = ["frac_impulso", "frac_extremos", "sigma_ruido", "log_var_laplaciano", "energia_alta_freq",
               "espalhamento_rgb", "residuo_morf", "n_comp_residuo"]
_yy, _xx = np.indices((IMG_SIZE, IMG_SIZE))
_MASCARA_ALTA = np.hypot(_yy - IMG_SIZE / 2, _xx - IMG_SIZE / 2) > IMG_SIZE / 8


def estatisticas(img):
    cinza = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    cinza_f = cinza.astype(np.float32)
    frac_impulso = float((np.abs(cinza.astype(np.int16) - cv2.medianBlur(cinza, 3)) > 64).mean())
    frac_extremos = float((img.min(2) == 255).mean() + (img.max(2) == 0).mean())
    sigma = sigma_ruido(img)
    lap = float(np.log1p(cv2.Laplacian(cinza, cv2.CV_32F).var()))
    esp = np.abs(np.fft.fftshift(np.fft.fft2(cinza_f - cinza_f.mean()))) ** 2
    alta = float(esp[_MASCARA_ALTA].sum() / max(esp.sum(), 1e-9))
    medias = img.reshape(-1, 3).mean(0)
    espalhamento = float((medias.max() - medias.min()) / max(medias.mean(), 1.0))
    residuo = np.abs(img.astype(np.int16) - abertura_fechamento(img)).max(2)
    res_bin = (residuo > 60).astype(np.uint8)
    n_comp = float(np.log1p(cv2.connectedComponents(res_bin)[0] - 1))
    return np.array([frac_impulso, frac_extremos, sigma, lap, alta, espalhamento, float(residuo.mean()), n_comp], np.float32)
