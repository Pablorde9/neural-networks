# Um agente que aprende a jogar tower defense

Simulador próprio de um jogo inspirado em *Plants vs. Zombies* e um agente treinado com **PPO** que decide o que plantar,
onde e quando esperar. Trabalho de Inteligência Computacional (GBC073, FACOM/UFU).

**Autores:** Gustavo Luis de Siqueira Nascimento e Pablo Rodrigues Cardoso Araújo.
Esta é uma versão enxuta; o histórico e todos os logs estão no
[repositório original](https://github.com/GustavoFlickerLuis/pvz).

## Resultado

Cada fase combina três segmentos de horda. O agente treinou em 21 combinações, e 6 ficaram reservadas até o fim.

| Agente | Conhecidas | **Inéditas** |
|---|---:|---:|
| **PPO** (média ± desvio de 5 treinos) | 95,5% ± 1,6 | **96,2% ± 1,3** |
| Econ5 (heurística: economia primeiro) | 63,0% | 60,3% |
| Guloso (heurística) | 48,7% | 49,3% |

São 9.450 partidas, com pesos e protocolo congelados antes de abrir as combinações reservadas.
O resultado vale para este simulador e estas regras, e as combinações inéditas são só seis. Detalhes no
[relatório](resultados/relatorio.md).

![Vitórias por conjunto](resultados/figuras/comparacao_conjuntos.png)

## O caminho até aqui

1. **Otimizadores** ([`desafio3/`](desafio3/tabelas.md)): comparação de otimizadores, incluindo um Muon próprio, num
   problema supervisionado tirado do jogo.
2. **DQN não aprendeu:** 9,2% de vitórias no primeiro lote de treinos ([relatório](rl/RELATORIO.md)).
3. **Diagnóstico** ([`rl/diag/`](rl/diag/RELATORIO.md)): a rede consegue ordenar as jogadas, mas a diferença entre elas é
   cerca de 1% da variação do retorno.
4. **PPO funcionou** ([relatório](rl/ppo_RELATORIO.md)), e depois foi refinado e testado com várias arquiteturas
   ([diário](docs/LAB.md)).

## Rodar

```
pip install -r requirements.txt
python avaliar_modelos.py                            # os 5 modelos treinados nas combinações inéditas, na CPU
python -m pvz assistir --agente guloso --fase calmo,misto,blindados
python -m pvz jogar --fase calmo,misto,blindados     # você joga
python -m rl.ppo --help                              # treinar
python -m pytest tests
```

## Organização

| Caminho | Conteúdo |
|---|---|
| `pvz/` | simulador determinístico, hordas, heurísticas e linha de comando |
| `rl/` | PPO, DQN, avaliação e diagnóstico; os 5 modelos finais em `rl/logs/lab-f1-v2a-s*/modelo.pt` |
| `desafio3/` | arquiteturas das redes, otimizadores e treino supervisionado |
| `resultados/` | avaliação final: relatório, tabelas e figuras |
| `docs/` | [conceito do trabalho](docs/CONCEITO.md) e diário dos experimentos |
| `tests/` | testes do simulador, das redes e dos treinos |

Os scripts que refazem tabelas e figuras a partir dos logs (`desafio3/analise.py`, `rl/relatorio.py` e similares) e alguns
arquivos citados nos relatórios precisam do repositório original.
