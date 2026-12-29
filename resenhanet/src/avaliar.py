"""Avalia a CNN treinada em imagens limpas, degradadas e filtradas (filtro casado e dinâmico).

    python -m src.avaliar --dados caminho/para/dataset_resenha
"""
import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .config import DEGRADACOES, NIVEIS, PASTA_DADOS, PASTA_SAIDA, escolher_device
from .dados import carregar_split
from .degradacoes import degradar
from .filtros import NOME_FILTRO, criar_filtros
from .modelo import CNNResenha, prever
from .seletor import filtro_dinamico


def avaliar(modelo, imgs, y, seletor, filtros):
    def acc(x):
        return float((prever(modelo, x) == y).mean())

    dinamicas, escolhas = filtro_dinamico(imgs, seletor, filtros)
    limpa = acc(imgs)
    print(f"LIMPO: {limpa:.4f} | LIMPO + filtro dinâmico: {acc(dinamicas):.4f} "
          f"(seletor deixou {np.mean(escolhas == 0):.1%} sem filtro)")
    linhas = []
    for d, nome in enumerate(DEGRADACOES):
        for n, nivel in enumerate(NIVEIS[nome]):
            # semente por imagem: degradada, casada e dinâmica partem exatamente da mesma imagem
            deg = np.stack([degradar(im, nome, nivel, np.random.default_rng([7, d, n, i])) for i, im in enumerate(imgs)])
            dinamicas, escolhas = filtro_dinamico(deg, seletor, filtros)
            linhas.append(dict(degradacao=nome, nivel=n + 1, intensidade=nivel, degradada=acc(deg),
                               filtro_casado=acc(np.stack([filtros[nome](im) for im in deg])),
                               filtro_dinamico=acc(dinamicas), seletor_acertou=float(np.mean(escolhas == d + 1))))
    return limpa, pd.DataFrame(linhas)


def grafico(res, limpa, caminho):
    fig, axes = plt.subplots(1, len(DEGRADACOES), figsize=(4 * len(DEGRADACOES), 3.8), sharey=True)
    for ax, nome in zip(axes, DEGRADACOES):
        r = res[res.degradacao == nome]
        ax.axhline(limpa, color="gray", ls="--", label="limpa (referência)")
        ax.plot(r.nivel, r.degradada, "o-", color="tab:red", label="degradada")
        ax.plot(r.nivel, r.filtro_casado, "s-", color="tab:green", label="filtro casado")
        ax.plot(r.nivel, r.filtro_dinamico, "^-", color="tab:blue", label="filtro dinâmico")
        ax.set_xticks(r.nivel, [str(v) for v in r.intensidade])
        ax.set_title(f"{nome}\nfiltro: {NOME_FILTRO[nome]}", fontsize=10)
        ax.set_xlabel("intensidade")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("acurácia no teste")
    axes[0].set_ylim(0.4, 1.02)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(caminho, dpi=130)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dados", type=Path, default=PASTA_DADOS)
    p.add_argument("--saida", type=Path, default=PASTA_SAIDA, help="pasta escrita pelo src.treinar")
    p.add_argument("--limite", type=int, help="imagens por classe (teste rápido)")
    a = p.parse_args()

    device = escolher_device()
    modelo = CNNResenha().to(device)
    modelo.load_state_dict(torch.load(a.saida / "cnn.pt", map_location=device, weights_only=True))
    aux = joblib.load(a.saida / "seletor.joblib")
    imgs, y = carregar_split(a.dados, "test", a.limite)
    limpa, res = avaliar(modelo, imgs, y, aux["seletor"], criar_filtros(aux["estimador_blur"]))
    print(res.round(3).to_string(index=False))
    res.to_csv(a.saida / "resultados_degradacao.csv", index=False)
    grafico(res, limpa, a.saida / "curvas.png")
    print(f"Tabela e gráfico em {a.saida}")


if __name__ == "__main__":
    main()
