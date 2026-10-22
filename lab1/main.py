"""ЛР1: звірка ручного backprop з PyTorch і чисельним диференціюванням.

    uv run python main.py          # правильна реалізація
    uv run python main.py --bug    # дослід: без ділення на N у градієнті за логітами

Результати друкуються і зберігаються в results/correct.md або results/bug.md.
"""

import argparse
from pathlib import Path

import numpy as np

from data import load_data
from numpy_net import backward, forward, init_params, loss_only
from torch_ref import torch_loss_and_grads

TORCH_TOL = 1e-12
NUM_TOL = 1e-7
EPS = 1e-6
NUM_CHECKS = [("W1", (0, 0), "W1[0, 0]"), ("b1", (0,), "b1[0]"), ("W2", (0, 0), "W2[0, 0]"), ("b2", (0,), "b2[0]")]


def yes_no(ok: bool) -> str:
    return "так" if ok else "ні"


def numerical_grad(params, X, y, name, index) -> float:
    """Центральна різниця для одного елемента параметра."""
    original = params[name][index]
    params[name][index] = original + EPS
    loss_plus = loss_only(params, X, y)
    params[name][index] = original - EPS
    loss_minus = loss_only(params, X, y)
    params[name][index] = original
    return (loss_plus - loss_minus) / (2 * EPS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bug", action="store_true", help="прибрати ділення на N у dL/dz2")
    args = parser.parse_args()

    X, y, X_test, _ = load_data()
    params = init_params()
    lines = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    mode = "НАВМИСНА ПОМИЛКА (без ділення на N)" if args.bug else "правильна реалізація"
    out(f"# ЛР1: {mode}")
    out()
    out(f"Train: {X.shape}, test: {X_test.shape}, класів у train: {np.bincount(y).tolist()}")
    out()

    loss_np, cache = forward(params, X, y)
    grads_np = backward(params, cache, divide_by_n=not args.bug)
    loss_t, grads_t = torch_loss_and_grads(params, X, y)

    shapes = {k: v.shape for k, v in cache.items()} | {f"d{k}": v.shape for k, v in grads_np.items()}
    out("## Розмірності")
    out()
    out(", ".join(f"{k}: {v}" for k, v in shapes.items()))
    out()

    out("## Звірка з PyTorch")
    out()
    out(f"Втрата NumPy:   {loss_np:.17g}")
    out(f"Втрата PyTorch: {loss_t:.17g}")
    out()
    out("| Величина | Максимальна абсолютна різниця NumPy / PyTorch | Перевірку пройдено |")
    out("|---|---|---|")
    rows = [("Втрата", np.array(loss_np), np.array(loss_t))]
    rows += [(f"Градієнт {k}", grads_np[k], grads_t[k]) for k in ("W1", "b1", "W2", "b2")]
    torch_ok = True
    for label, a, b in rows:
        finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
        diff = float(np.max(np.abs(a - b)))
        ok = finite and diff <= TORCH_TOL
        torch_ok &= ok
        out(f"| {label} | {diff:.3e} | {yes_no(ok)} |")
    out()

    out("## Чисельна перевірка (ε = 1e-6)")
    out()
    out("| Параметр | Градієнт backward() | Чисельна похідна | Абсолютна різниця | Перевірку пройдено |")
    out("|---|---|---|---|---|")
    num_ok = True
    for name, index, label in NUM_CHECKS:
        g_manual = float(grads_np[name][index])
        g_num = numerical_grad(params, X, y, name, index)
        diff = abs(g_num - g_manual)
        ok = diff <= NUM_TOL
        num_ok &= ok
        out(f"| {label} | {g_manual:.12e} | {g_num:.12e} | {diff:.3e} | {yes_no(ok)} |")
    out()

    # Додатково для досліду: у скільки разів змінились градієнти відносно еталону.
    if args.bug:
        out("## Відношення ручного градієнта до еталонного PyTorch (ненульові елементи)")
        out()
        for k in ("W1", "b1", "W2", "b2"):
            mask = np.abs(grads_t[k]) > 1e-15
            ratio = grads_np[k][mask] / grads_t[k][mask]
            zeros = int((~mask).sum())
            out(f"- {k}: відношення від {ratio.min():.6f} до {ratio.max():.6f}; нульових елементів: {zeros}")
        out()

    out(f"Підсумок: звірка з PyTorch — {yes_no(torch_ok)}, чисельна перевірка — {yes_no(num_ok)}")

    results = Path(__file__).parent / "results"
    results.mkdir(exist_ok=True)
    path = results / ("bug.md" if args.bug else "correct.md")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nЗбережено: {path}")


if __name__ == "__main__":
    main()
