"""Seletor dinâmico: uma MLP olha as estatísticas da imagem e escolhe o filtro."""
import numpy as np
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import NIVEIS, OPCOES_FILTRO
from .degradacoes import deg_blur, degradar
from .estatisticas import estatisticas


def amostras_seletor(imgs, n, seed):
    """Sorteia n imagens; cada uma vira limpa ou recebe uma degradação em um nível sorteado."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for i in rng.choice(len(imgs), n, replace=False):
        k = int(rng.integers(len(OPCOES_FILTRO)))
        nome = OPCOES_FILTRO[k]
        img = imgs[i] if nome == "limpa" else degradar(imgs[i], nome, NIVEIS[nome][int(rng.integers(4))], rng)
        X.append(estatisticas(img))
        y.append(k)
    return np.stack(X), np.array(y)


def treinar_seletor(imgs_treino, n=6000):
    X, y = amostras_seletor(imgs_treino, min(n, len(imgs_treino)), seed=1)
    seletor = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32,), max_iter=2000, random_state=0))
    return seletor.fit(X, y)


def treinar_estimador_blur(imgs_treino, n=2000):
    """MLP de regressão que estima o σ do blur, treinada com σ sorteado em [0,5; 4,5]."""
    rng = np.random.default_rng(3)
    X, y = [], []
    for i in rng.choice(len(imgs_treino), min(n, len(imgs_treino)), replace=False):
        s = float(rng.uniform(0.5, 4.5))
        X.append(estatisticas(deg_blur(imgs_treino[i], s, None)))
        y.append(s)
    estimador = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32,), max_iter=2000, random_state=0))
    return estimador.fit(np.stack(X), y)


def filtro_dinamico(imgs, seletor, filtros):
    """Devolve as imagens filtradas e o índice (em OPCOES_FILTRO) do filtro escolhido para cada uma."""
    escolhas = seletor.predict(np.stack([estatisticas(im) for im in imgs]))
    return np.stack([filtros[OPCOES_FILTRO[k]](im) for im, k in zip(imgs, escolhas)]), escolhas
