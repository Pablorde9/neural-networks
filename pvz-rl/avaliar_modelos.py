"""Põe os cinco modelos PPO finais para jogar as combinações de horda e mostra a taxa de vitória.

    python avaliar_modelos.py                      # 6 combinações inéditas, 5 partidas cada
    python avaliar_modelos.py --conjunto conhecidas --partidas 3

As sementes são as da avaliação final (a partir de 10100). Roda na CPU.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from pvz.agentes import Econ, Guloso
from pvz.divisao import FASES_TESTE, FASES_TREINO
from rl.avaliar import avaliar_agente, avaliar_rede
from rl.ppo import Gulosa, criar_politica

LOGS = Path(__file__).parent / "rl" / "logs"
SEMENTES_MODELOS = (1, 2, 3, 4, 6)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--conjunto", choices=("ineditas", "conhecidas"), default="ineditas")
    p.add_argument("--partidas", type=int, default=5, help="partidas por combinação (a avaliação final usou 50)")
    a = p.parse_args()

    fases = FASES_TESTE if a.conjunto == "ineditas" else FASES_TREINO
    jogos = [(f, s) for f in fases for s in range(10100, 10100 + a.partidas)]
    print(f"{a.conjunto}: {len(fases)} combinações, {len(jogos)} partidas por agente")

    taxas = []
    for s in SEMENTES_MODELOS:
        pol = criar_politica("cnn1d")
        pol.load_state_dict(torch.load(LOGS / f"lab-f1-v2a-s{s}" / "modelo.pt", map_location="cpu", weights_only=True))
        taxas.append(avaliar_rede(Gulosa(pol), jogos, "cpu", k=20, formato="v2")["vitorias"])
        print(f"  PPO semente {s}: {taxas[-1]:.1%}", flush=True)
    print(f"  PPO média:     {np.mean(taxas):.1%}")
    for nome, agente in (("Econ5", Econ(5)), ("Guloso", Guloso())):
        print(f"  {nome}: {avaliar_agente(agente, jogos, k=20)['vitorias']:.1%}", flush=True)


if __name__ == "__main__":
    main()
