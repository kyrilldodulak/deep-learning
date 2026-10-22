"""ЛР3, пункти 1–2: перевірки до навчання і перевірка режимів навчання -> results/checks.md.

    uv run python checks.py --data /шлях/до/intel-image-classification [--cpu]
"""

import argparse
import copy
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import (CLASSES, EVAL_MODULES, EXPECTED_CONTROL, LAB_DIR, MEAN, OPT_GROUPS, REGIMES, STD, TOP_MODULES,
                    build, device, read_split, set_train_mode, split_control, train_loader)

RESULTS_DIR = LAB_DIR / "results"
N_STEPS = 5
EXPECTED_PARAMS = {  # (усього, requires_grad=True, {група: (кількість, lr)})
    "scratch": (11_179_590, 11_179_590, {"all": (11_179_590, 3e-3)}),
    "frozen": (11_179_590, 3_078, {"fc": (3_078, 3e-3)}),
    "unfreeze": (11_179_590, 8_396_806, {"fc": (3_078, 3e-3), "layer4": (8_393_728, 3e-4)}),
}


def yn(flag: bool) -> str:
    return "так" if flag else "ні"


def fmt(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


# ---------------------------------------------------------------- 1. до навчання

def check_split(md: list[str]) -> bool:
    rows = read_split()
    control = split_control(rows)
    out, ok = [], True
    for label in CLASSES:
        cells = []
        for part in ("train", "validation", "test"):
            got, exp = control[(label, part)], EXPECTED_CONTROL[(label, part)]
            ok &= got == exp
            cells.append(f"{got[0]} / {got[1]}" + ("" if got == exp else f" (очік. {exp[0]} / {exp[1]})"))
        out.append([label, *cells])
    files = [r["file"] for r in rows]
    unique = len(files) == len(set(files))
    md += ["### Поділ", "", "Кількість / сума числових імен файлів:", ""]
    md += table(["Клас", "train", "validation", "test"], out)
    n_ok = sum(control[k] == v for k, v in EXPECTED_CONTROL.items())
    md += ["", f"Збіг із контрольною таблицею: {n_ok}/18 клітинок — **{yn(n_ok == 18)}**. "
               f"Жоден файл не потрапив у дві частини: **{yn(unique)}** ({len(files)} рядків, {len(set(files))} унікальних).", ""]
    return ok and unique


def save_batch_figure(root: Path, md: list[str]) -> None:
    torch.manual_seed(0)
    x, y = next(iter(train_loader(root)))
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    fig, axes = plt.subplots(4, 4, figsize=(8, 8.6))
    for i, ax in enumerate(axes.flat):
        ax.imshow((x[i] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy())
        ax.set_title(CLASSES[y[i]], fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "train_batch.png", dpi=110)
    plt.close(fig)
    md += ["### Пакет після перетворень", "",
           f"Перші 16 зображень навчального пакета {tuple(x.shape)} після аугментації, з оберненою нормалізацією "
           "(x·std + mean, обрізання до [0, 1]); над кожним — мітка класу.", "",
           "![Навчальний пакет](train_batch.png)", ""]


def initial_loss(root: Path, dev: torch.device, md: list[str]) -> dict[str, float]:
    out, spread = {}, {}
    for regime in ("scratch", "frozen"):
        model, _ = build(regime, 1, dev)
        loader = train_loader(root)  # після build: перемішування бере засіяний генератор
        x, y = next(iter(loader))
        set_train_mode(model, regime)
        with torch.no_grad():
            z = model(x.to(dev))
        out[regime] = torch.nn.functional.cross_entropy(z, y.to(dev)).item()
        spread[regime] = z.std(dim=1).mean().item()  # розкид логітів усередині прикладу
    ln6 = math.log(len(CLASSES))
    md += ["### Початкова втрата", "",
           "Нова модель (зерно 1), перший пакет `train_loader`, `set_train_mode`, прямий прохід під `torch.no_grad()`, "
           "до жодного кроку оптимізатора.", ""]
    md += table(["Режим", "L0", "ln 6", "L0 − ln 6", "Середнє std логітів"],
                [[r, f"{v:.4f}", f"{ln6:.4f}", f"{v - ln6:+.4f}", f"{spread[r]:.3f}"] for r, v in out.items()])
    md += ["", "Для рівномірного прогнозу на 6 класів очікується L0 ≈ ln 6 ≈ 1.792. Відхилення є, бо випадкова "
               "ініціалізація fc дає логіти не точно нульові: softmax не рівномірний, і поки модель нічого не знає про "
               "класи, такий розкид у середньому лише збільшує крос-ентропію. У режимі frozen на вхід fc подаються ознаки "
               "ImageNet із більшою амплітудою, тож логіти розкидані сильніше (див. останню колонку). Проте величина L0 "
               "на одному пакеті залежить ще й від того, на які класи випадково припали більші логіти: тут у scratch "
               "зсуви fc виявилися менш вдалими для міток цього пакета, тому L0 у scratch далі від ln 6, ніж у frozen. "
               "Обидва значення в розумних межах для ненавченої моделі.", ""]
    return out


# ---------------------------------------------------------------- 2. режими навчання

def check_params(dev: torch.device, md: list[str]) -> bool:
    rows, ok = [], True
    for regime in REGIMES:
        model, opt = build(regime, 1, dev)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        groups = {g["name"]: (sum(p.numel() for p in g["params"]), g["lr"]) for g in opt.param_groups}
        no_frozen = all(p.requires_grad for g in opt.param_groups for p in g["params"])
        match = (total, trainable, groups) == EXPECTED_PARAMS[regime] and no_frozen
        ok &= match
        groups_txt = "; ".join(f"{n}: {fmt(k)}, lr={lr:g}" for n, (k, lr) in groups.items())
        rows.append([regime, fmt(total), fmt(trainable), groups_txt, yn(no_frozen), yn(match)])
    md += ["### Параметри і групи оптимізатора", ""]
    md += table(["Режим", "Усього параметрів", "requires_grad=True", "Групи оптимізатора (назва: кількість, lr)",
                 "Лише requires_grad=True в оптимізаторі", "Збігається з очікуваним"], rows)
    md += [""]
    return ok


def bn_stats(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {n: b for n, b in module.named_buffers() if n.endswith(("running_mean", "running_var"))}


def run_steps(root: Path, dev: torch.device, regime: str, correct_mode: bool):
    """Нова модель, 5 кроків на перших 5 пакетах. Повертає (стан до, модель після) — на CPU."""
    model, opt = build(regime, 1, dev)
    before = {k: v.detach().cpu().clone() for k, v in copy.deepcopy(model.state_dict()).items()}
    loader = train_loader(root)
    if correct_mode:
        set_train_mode(model, regime)
    else:
        model.train()  # навмисна помилка
    loss_fn = torch.nn.CrossEntropyLoss()
    for step, (x, y) in enumerate(loader):
        if step == N_STEPS:
            break
        opt.zero_grad()
        loss_fn(model(x.to(dev)), y.to(dev)).backward()
        opt.step()
    return before, model.cpu()


def module_changes(before: dict, model: torch.nn.Module) -> dict[str, tuple[bool, bool | None]]:
    """Модуль -> (параметри змінилися, ковзні статистики BN змінилися або None, якщо BN немає)."""
    out = {}
    for name in TOP_MODULES:
        m = getattr(model, name)
        params = any(not torch.equal(p.detach(), before[f"{name}.{n}"]) for n, p in m.named_parameters())
        stats = bn_stats(m)
        bn = any(not torch.equal(b, before[f"{name}.{n}"]) for n, b in stats.items()) if stats else None
        out[name] = (params, bn)
    return out


def change_rows(regime: str, changes: dict, expected: dict) -> tuple[list[list], bool]:
    rows, ok = [], True
    for name, (params, bn) in changes.items():
        match = (params, bn) == expected[name]
        ok &= match
        rows.append([regime, name, yn(params), "немає BN" if bn is None else yn(bn), yn(match)])
    return rows, ok


def expected_correct(regime: str, changes: dict) -> dict:
    frozen = EVAL_MODULES[regime]
    return {n: (n not in frozen, None if bn is None else n not in frozen) for n, (_, bn) in changes.items()}


def expected_bug(changes: dict) -> dict:
    # Прогноз: параметри кістяка не змінюються, а ковзні статистики BN — змінюються всюди, де є BN.
    return {n: (n == "fc", None if bn is None else True) for n, (_, bn) in changes.items()}


HEADER = ["Режим", "Модуль", "Параметри змінилися", "Ковзні статистики BN змінилися", "Збігається з очікуваним"]


def check_modes(root: Path, dev: torch.device, md: list[str]) -> bool:
    rows, ok = [], True
    for regime in ("frozen", "unfreeze"):
        before, model = run_steps(root, dev, regime, correct_mode=True)
        changes = module_changes(before, model)
        r, good = change_rows(regime, changes, expected_correct(regime, changes))
        rows += r
        ok &= good
    md += ["### Що змінюється під час навчання", "",
           f"Нова модель (зерно 1), копія повного `state_dict()` (параметри і буфери), `set_train_mode`, {N_STEPS} кроків "
           "AdamW на перших пакетах, далі точне порівняння `torch.equal` для кожного модуля верхнього рівня. "
           f"Очікується: модулі з `EVAL_MODULES` (frozen: {', '.join(EVAL_MODULES['frozen'])}; unfreeze: "
           f"{', '.join(EVAL_MODULES['unfreeze'])}) не змінюються ні в параметрах, ні в ковзних статистиках BN; "
           "решта модулів змінюють параметри, а якщо містять BN — то й статистики.", ""]
    md += table(HEADER, rows)
    md += ["", f"Усе збігається з очікуваним: **{yn(ok)}**.", ""]
    return ok


def bug_experiment(root: Path, dev: torch.device, md: list[str]) -> bool:
    md += ["### Експеримент із навмисною помилкою: `model.train()` замість `set_train_mode` (frozen)", "",
           "**Прогноз (записано до запуску).** Параметри замороженого кістяка не зміняться: вони мають "
           "requires_grad=False і не входять до оптимізатора, тож ні градієнт, ні weight decay AdamW їх не торкаються. "
           "Натомість running_mean і running_var у всіх шарах BN кістяка (bn1, layer1–layer4) зміняться, бо в режимі "
           "train() BN оновлює ковзні статистики на кожному прямому проході незалежно від requires_grad. На кривій "
           "train loss це помітити важко: у режимі train BN нормалізує статистиками поточного пакета. Ефект проявиться "
           "під час оцінювання (eval), коли використовуються ковзні статистики, зсунуті до цього набору й аугментації "
           "та оцінені лише за кількома пакетами.", ""]
    before, model = run_steps(root, dev, "frozen", correct_mode=False)
    changes = module_changes(before, model)
    rows, ok = change_rows("frozen + model.train()", changes, expected_bug(changes))
    bn = model.layer1[0].bn1
    d_mean = (bn.running_mean - before["layer1.0.bn1.running_mean"]).abs().max().item()
    d_var = (bn.running_var - before["layer1.0.bn1.running_var"]).abs().max().item()
    md += ["**Результат.** Колонка «Збігається з очікуваним» тут порівнює з прогнозом вище.", ""]
    md += table(HEADER, rows)
    md += ["", f"Максимальна абсолютна зміна в `layer1.0.bn1` після {N_STEPS} кроків: running_mean — {d_mean:.4g}, "
               f"running_var — {d_var:.4g} (num_batches_tracked: {before['layer1.0.bn1.num_batches_tracked'].item()} → "
               f"{bn.num_batches_tracked.item()}).", "",
           f"Прогноз підтвердився: **{yn(ok)}**. requires_grad=False не захищає ці значення, бо running_mean і "
           "running_var — буфери, а не параметри: їх оновлює сам шар BN під час прямого проходу в режимі train "
           "(експоненційне середнє з momentum 0.1), а не оптимізатор через градієнти. Захищає лише eval() для "
           "замороженого модуля, що й робить `set_train_mode`. Для layer4 у режимі unfreeze таке оновлення правильне: "
           "layer4 навчається, його ваги змінюються, тож статистики його BN мають підлаштуватися до нових даних і нових "
           "ваг — цей модуль свідомо залишено в режимі train.", ""]
    return ok


# ---------------------------------------------------------------- запуск

def run_checks(root: Path, dev: torch.device) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    md = ["# ЛР3: перевірки пунктів 1–2", "", f"Пристрій: {dev}.", "", "## 1. Перевірки до навчання", ""]
    split_ok = check_split(md)
    save_batch_figure(root, md)
    l0 = initial_loss(root, dev, md)
    md += ["## 2. Перевірка режимів навчання", ""]
    params_ok = check_params(dev, md)
    modes_ok = check_modes(root, dev, md)
    bug_ok = bug_experiment(root, dev, md)
    (RESULTS_DIR / "checks.md").write_text("\n".join(md), encoding="utf-8")

    print(f"Перевірки: поділ {yn(split_ok)}, L0 " + ", ".join(f"{r}={v:.4f}" for r, v in l0.items()) +
          f" (ln 6={math.log(6):.4f}), параметри {yn(params_ok)}, режими {yn(modes_ok)}, "
          f"прогноз помилки {yn(bug_ok)} -> {RESULTS_DIR / 'checks.md'}")
    failed = [n for n, ok in (("поділ", split_ok), ("параметри", params_ok), ("режими навчання", modes_ok)) if not ok]
    if failed:
        raise SystemExit(f"Перевірки не пройдено: {', '.join(failed)}. Див. {RESULTS_DIR / 'checks.md'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="тека з seg_train/ і seg_test/")
    parser.add_argument("--cpu", action="store_true", help="рахувати на CPU")
    args = parser.parse_args()
    run_checks(args.data, torch.device("cpu") if args.cpu else device())


if __name__ == "__main__":
    main()
