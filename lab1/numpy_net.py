"""Мережа X -> Linear(4, 8) -> ReLU -> Linear(8, 3) у NumPy з ручним зворотним проходом.

Ваги зберігаються у форматі (in, out): z = X @ W + b.
Автоматичне диференціювання тут не використовується.
"""

import numpy as np

Params = dict[str, np.ndarray]


def init_params() -> Params:
    """W1 — He, W2 — Xavier, зсуви — нулі. Один генератор, спочатку W1, потім W2."""
    rng = np.random.default_rng(0)
    W1 = rng.normal(0.0, np.sqrt(2.0 / 4), size=(4, 8))
    W2 = rng.normal(0.0, np.sqrt(2.0 / (8 + 3)), size=(8, 3))
    return {
        "W1": W1,
        "b1": np.zeros(8),
        "W2": W2,
        "b2": np.zeros(3),
    }


def log_softmax(z: np.ndarray) -> np.ndarray:
    """Чисельно стабільний log-softmax зі зсувом на максимум у кожному рядку."""
    shifted = z - z.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def forward(params: Params, X: np.ndarray, y: np.ndarray) -> tuple[float, dict]:
    """Прямий прохід. Повертає середню крос-ентропію та кеш для backward()."""
    z1 = X @ params["W1"] + params["b1"]  # (N, 8)
    a1 = np.maximum(z1, 0.0)  # (N, 8)
    z2 = a1 @ params["W2"] + params["b2"]  # (N, 3) — логіти
    logp = log_softmax(z2)  # (N, 3)
    n = X.shape[0]
    loss = -logp[np.arange(n), y].mean()
    cache = {"X": X, "y": y, "z1": z1, "a1": a1, "logp": logp}
    return float(loss), cache


def backward(params: Params, cache: dict, divide_by_n: bool = True) -> Params:
    """Ручний зворотний прохід.

    divide_by_n=False — навмисна помилка для досліду з пункту 4: у градієнті
    за логітами пропущено ділення на кількість об'єктів.
    """
    X, y, z1, a1, logp = cache["X"], cache["y"], cache["z1"], cache["a1"], cache["logp"]
    n = X.shape[0]

    # dL/dz2 = (softmax(z2) - onehot(y)) / N, (N, 3)
    dz2 = np.exp(logp)
    dz2[np.arange(n), y] -= 1.0
    if divide_by_n:
        dz2 /= n

    dW2 = a1.T @ dz2  # (8, 3)
    db2 = dz2.sum(axis=0)  # (3,)
    da1 = dz2 @ params["W2"].T  # (N, 8)
    dz1 = da1 * (z1 > 0)  # (N, 8); похідна ReLU у нулі вважається 0
    dW1 = X.T @ dz1  # (4, 8)
    db1 = dz1.sum(axis=0)  # (8,)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def loss_only(params: Params, X: np.ndarray, y: np.ndarray) -> float:
    return forward(params, X, y)[0]
