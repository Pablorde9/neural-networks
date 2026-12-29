"""Hiperparâmetros, níveis de degradação e utilidades de ambiente."""
import random
from pathlib import Path

import numpy as np
import torch

IMG_SIZE = 128
BATCH_SIZE = 64
EPOCHS = 12
LR = 1e-3
EXTENSOES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLASSES = ["sem_resenha", "com_resenha"]  # 0 = sem, 1 = com

# Intensidades de cada degradação (nível 1 = leve ... nível 4 = forte)
NIVEIS = {
    "sal_pimenta": [0.02, 0.05, 0.10, 0.20],     # fração de pixels atingidos
    "ruido_gaussiano": [10, 20, 35, 50],         # desvio padrão (0-255)
    "blur": [1.0, 2.0, 3.0, 4.0],                # sigma do blur gaussiano (px)
    "cor": [0.20, 0.35, 0.50, 0.65],             # desvio de ganho por canal (±)
    # v2: era [1, 2, 4, 6]; com raio 6 nenhum filtro que preserve os olhos (~15 px de raio) remove a mancha
    "corpos": [1, 2, 3, 4],                      # raio dos corpos (px)
}
DEGRADACOES = list(NIVEIS)
OPCOES_FILTRO = ["limpa"] + DEGRADACOES          # classes do seletor dinâmico

RAIZ = Path(__file__).resolve().parent.parent
PASTA_DADOS = RAIZ / "dataset_resenha"
PASTA_SAIDA = RAIZ / "saida"          # pesos e seletor treinados (fora do git)
PASTA_RESULTADOS = RAIZ / "resultados"


def definir_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def escolher_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
