"""Treina a CNN (só com imagens limpas), o seletor de filtro e o estimador do blur.

    python -m src.treinar --dados caminho/para/dataset_resenha
"""
import argparse
import time
from pathlib import Path

import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import BATCH_SIZE, EPOCHS, LR, PASTA_DADOS, PASTA_SAIDA, definir_seed, escolher_device
from .dados import DatasetCache, carregar_split
from .modelo import CNNResenha, prever
from .seletor import treinar_estimador_blur, treinar_seletor


def treinar_cnn(treino, val, device, epocas=EPOCHS):
    """Fica com os pesos da época de maior acurácia na validação."""
    definir_seed(42)
    loader = DataLoader(DatasetCache(*treino, augment=True), batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=2 if device.type == "cuda" else 0)
    modelo = CNNResenha().to(device)
    criterio = nn.CrossEntropyLoss()
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=LR, weight_decay=1e-4)
    melhor_val, melhores_pesos = -1.0, None
    t0 = time.time()
    for epoca in range(1, epocas + 1):
        modelo.train()
        perda, acertos, total = 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            otimizador.zero_grad()
            logits = modelo(x)
            loss = criterio(logits, y)
            loss.backward()
            otimizador.step()
            perda += loss.item() * len(y)
            acertos += (logits.argmax(1) == y).sum().item()
            total += len(y)
        val_acc = float((prever(modelo, val[0]) == val[1]).mean())
        if val_acc > melhor_val:
            melhor_val = val_acc
            melhores_pesos = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        print(f"época {epoca:02d}/{epocas} | loss {perda / total:.4f} | treino {acertos / total:.4f} | "
              f"val {val_acc:.4f} | {time.time() - t0:.0f}s", flush=True)
    modelo.load_state_dict(melhores_pesos)
    return modelo, melhor_val


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dados", type=Path, default=PASTA_DADOS)
    p.add_argument("--saida", type=Path, default=PASTA_SAIDA)
    p.add_argument("--epocas", type=int, default=EPOCHS)
    p.add_argument("--limite", type=int, help="imagens por classe em cada split (teste rápido)")
    a = p.parse_args()

    device = escolher_device()
    print(f"Dispositivo: {device}")
    treino, val = (carregar_split(a.dados, s, a.limite) for s in ("train", "val"))
    modelo, melhor_val = treinar_cnn(treino, val, device, a.epocas)
    print(f"Melhor val: {melhor_val:.4f}")

    a.saida.mkdir(parents=True, exist_ok=True)
    torch.save(modelo.state_dict(), a.saida / "cnn.pt")
    joblib.dump({"seletor": treinar_seletor(treino[0]), "estimador_blur": treinar_estimador_blur(treino[0])},
                a.saida / "seletor.joblib")
    print(f"Salvo em {a.saida}")


if __name__ == "__main__":
    main()
