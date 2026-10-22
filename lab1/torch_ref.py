"""Еталонна реалізація в PyTorch (autograd) лише для звірки."""

import numpy as np
import torch

from numpy_net import Params


def torch_loss_and_grads(params: Params, X: np.ndarray, y: np.ndarray) -> tuple[float, Params]:
    """Копіює параметри NumPy-мережі в torch.nn.Linear і рахує втрату та градієнти.

    torch.nn.Linear зберігає ваги як (out, in), тому W копіюється транспонованою,
    а градієнт транспонується назад у формат (in, out).
    """
    fc1 = torch.nn.Linear(4, 8, dtype=torch.float64)
    fc2 = torch.nn.Linear(8, 3, dtype=torch.float64)
    with torch.no_grad():
        fc1.weight.copy_(torch.from_numpy(params["W1"].T))
        fc1.bias.copy_(torch.from_numpy(params["b1"]))
        fc2.weight.copy_(torch.from_numpy(params["W2"].T))
        fc2.bias.copy_(torch.from_numpy(params["b2"]))

    model = torch.nn.Sequential(fc1, torch.nn.ReLU(), fc2)
    logits = model(torch.from_numpy(X))
    loss = torch.nn.functional.cross_entropy(logits, torch.from_numpy(y), reduction="mean")
    loss.backward()

    grads = {
        "W1": fc1.weight.grad.numpy().T.copy(),
        "b1": fc1.bias.grad.numpy().copy(),
        "W2": fc2.weight.grad.numpy().T.copy(),
        "b2": fc2.bias.grad.numpy().copy(),
    }
    return loss.item(), grads
