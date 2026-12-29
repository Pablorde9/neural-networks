# RESenhaNET: degradação × filtros clássicos

**Filtros clássicos de imagem devolvem a uma CNN a capacidade de classificar uma imagem degradada?**

A CNN decide se um rosto está ou não "de resenha". Ela é treinada uma vez, só com imagens limpas, e testada com a mesma
imagem em quatro versões: limpa, degradada, com o filtro **casado** (sabemos qual degradação foi aplicada) e com o filtro
**dinâmico** (uma MLP olha 8 estatísticas da imagem e escolhe o filtro sozinha).

![Acurácia por degradação e intensidade](resultados/curvas.png)

## Resultados

Acurácia no teste (1.956 imagens). Na imagem limpa: **99,3%**. Chutar daria 50%.

| Degradação | Filtro casado | Nível 1: sem → com filtro | Nível 4: sem → com filtro |
|---|---|---|---|
| sal e pimenta | mediana 3×3 | 83,5% → 97,5% | 52,4% → **97,9%** |
| ruído gaussiano | bilateral adaptativo | 99,3% → 99,3% | 76,1% → **93,4%** |
| cor | gray-world | 84,4% → 92,7% | 51,5% → **88,7%** |
| blur | Wiener com σ estimado | 76,5% → 98,6% | 50,0% → 50,0% |
| corpos espúrios | máscara + inpainting | 99,3% → 97,0% | 77,5% → 72,6% |

- **Funciona** para sal e pimenta, ruído e cor.
- **Blur forte não tem volta:** com σ ≥ 3 o filtro quase não ajuda.
- **O filtro de corpos espúrios piora o resultado em todos os níveis**, porque também apaga detalhes dos olhos.
- **O filtro dinâmico tem um custo:** o seletor acerta 86,7% das vezes e, nas imagens limpas, a acurácia cai para 96,9%.

A tabela completa está em [`resultados/resultados_degradacao.csv`](resultados/resultados_degradacao.csv).

![Exemplos no nível 3](resultados/exemplos.png)

## Dados

O dataset não está no repositório, porque parte das imagens é de rostos de pessoas reais. O código espera:

```
dataset_resenha/
├── train/  com_resenha/  sem_resenha/     4.543 imagens por classe
├── val/    com_resenha/  sem_resenha/       979
└── test/   com_resenha/  sem_resenha/       978
```

## Rodar

```
pip install -r requirements.txt
python -m src.treinar                 # CNN, seletor e estimador do blur → saida/
python -m src.avaliar                 # tabela e gráfico → saida/
```

Use `--dados` se o dataset estiver em outra pasta, e `--limite 60 --epocas 2` para um teste rápido.

## Organização

| Caminho | Conteúdo |
|---|---|
| `notebooks/resenhanet_degradacao.ipynb` | o experimento original, com as saídas; os números acima vêm dele |
| `src/degradacoes.py`, `src/filtros.py` | as cinco degradações e seus filtros |
| `src/estatisticas.py`, `src/seletor.py` | as 8 estatísticas e a MLP que escolhe o filtro |
| `src/modelo.py`, `src/dados.py` | a CNN e a leitura do dataset |
| `src/treinar.py`, `src/avaliar.py` | os dois comandos |
