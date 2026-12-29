# MNIST do zero

Rede neural de duas camadas (784 → 10 → 10, ReLU e softmax) para reconhecer dígitos. Propagação, backpropagation e
gradiente descendente são escritos à mão com NumPy, sem biblioteca de deep learning.

## Rodar

Baixe o `train.csv` do [Digit Recognizer](https://www.kaggle.com/c/digit-recognizer/data) (Kaggle) para esta pasta e:

```
pip install numpy pandas matplotlib
python main.py
```

O script usa os pesos de `model_weights.npz`. Para treinar de novo, apague esse arquivo.
