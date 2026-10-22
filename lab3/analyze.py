"""ЛР3, команда аналізу: хеш поділу, сім запусків, розклад ефектів, перевірка вибору, тестова оцінка.

    uv run python analyze.py --data /шлях/до/intel-image-classification

Test використовується лише тут і лише один раз (на CPU). Результати — у results/.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix
from torchvision.models import resnet18

from common import (CLASSES, LAB_DIR, RUNS, RUNS_DIR, eval_loader, load_run_records, loader_labels, macro_f1,
                    select_run, split_sha256)

RESULTS_DIR = LAB_DIR / "results"
COLORS = {"scratch": "tab:red", "frozen": "tab:blue", "unfreeze": "tab:green"}
STYLES = {1: ("-", "o"), 2: ("--", "s"), 3: (":", "^")}


def f4(x: float) -> str:
    return f"{x:.4f}"


def table(header: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


# ---------------------------------------------------------------- 1. хеш поділу

def check_hash(records: dict) -> list[str]:
    current = split_sha256()
    bad = [f"{r}_seed{s}" for (r, s), rec in records.items() if rec["split_sha256"] != current]
    if bad:
        raise SystemExit(f"Хеш split.csv ({current}) не збігається з run.json запусків: {', '.join(bad)}. Аналіз зупинено.")
    out = ["## Перевірка хешу поділу", "",
           f"sha256 поточного split.csv: `{current}` — збігається з `split_sha256` у всіх {len(records)} run.json.", ""]
    rows = [[f"{r}_seed{s}", rec.get("commit") or "—", "так" if rec.get("uncommitted_changes") else "ні"]
            for (r, s), rec in records.items()]
    return out + table(["Запуск", "Коміт", "Незакомічені зміни"], rows) + [""]


# ---------------------------------------------------------------- 2. сім запусків

def runs_section(records: dict) -> list[str]:
    rows = [[i, r, s, f4(rec["train_loss_per_epoch"][-1]), f4(rec["final_val_macro_f1"]), f"{rec['train_time_sec']:.1f}"]
            for i, ((r, s), rec) in enumerate(records.items(), 1)]
    devices = sorted({rec.get("device_name", "?") for rec in records.values()})
    out = ["## 3. Сім запусків", ""]
    out += table(["#", "Режим", "Зерно", "Втрата train, епоха 8", "macro-F1 validation, епоха 8", "Час навчання, с"], rows)
    out += ["", f"Пристрій навчання: {', '.join(devices)}.", "", "![Криві навчання](runs_curves.png)", ""]

    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(12, 4.5))
    for (r, s), rec in records.items():
        ls, marker = STYLES[s]
        epochs = range(1, len(rec["train_loss_per_epoch"]) + 1)
        kw = dict(color=COLORS[r], linestyle=ls, marker=marker, markersize=4, label=f"{r}, зерно {s}")
        ax_loss.plot(epochs, rec["train_loss_per_epoch"], **kw)
        ax_f1.plot(epochs, rec["val_macro_f1_per_epoch"], **kw)
    ax_loss.set(title="Втрата train", xlabel="Епоха", ylabel="CrossEntropy")
    ax_f1.set(title="macro-F1 validation", xlabel="Епоха", ylabel="macro-F1")
    for ax in (ax_loss, ax_f1):
        ax.grid(alpha=0.3)
    ax_f1.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "runs_curves.png", dpi=150)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- 3. розклад ефектів

def verdict(delta: float, noise: float) -> str:
    return "не відрізняється від розкиду" if abs(delta) <= noise else "ефект вартий перевірки, але не доведений"


def effects_section(records: dict) -> tuple[list[str], dict]:
    f = {key: rec["final_val_macro_f1"] for key, rec in records.items()}
    mean, rng = {}, {}
    for regime in ("frozen", "unfreeze"):
        vals = [v for (r, _), v in f.items() if r == regime]
        mean[regime], rng[regime] = float(np.mean(vals)), max(vals) - min(vals)
    noise = max(rng["frozen"], rng["unfreeze"])
    d_pre = mean["frozen"] - f[("scratch", 1)]
    d_unf = mean["unfreeze"] - mean["frozen"]
    total = mean["unfreeze"] - f[("scratch", 1)]
    if not np.isclose(d_pre + d_unf, total):
        raise SystemExit(f"Δpre + Δunf = {d_pre + d_unf} ≠ F̄_unfreeze − F_scratch,1 = {total}")
    rows = [["F_scratch,1", f4(f[("scratch", 1)])],
            ["F̄_frozen", f4(mean["frozen"])], ["R_frozen", f4(rng["frozen"])],
            ["F̄_unfreeze", f4(mean["unfreeze"])], ["R_unfreeze", f4(rng["unfreeze"])],
            ["R = max(R_frozen, R_unfreeze)", f4(noise)],
            ["Δpre = F̄_frozen − F_scratch,1", f4(d_pre)], ["Висновок для Δpre", verdict(d_pre, noise)],
            ["Δunf = F̄_unfreeze − F̄_frozen", f4(d_unf)], ["Висновок для Δunf", verdict(d_unf, noise)]]
    out = ["## 4. Розклад ефектів", ""] + table(["Величина", "Значення"], rows)
    out += ["", f"Перевірка суми: Δpre + Δunf = {f4(d_pre)} + {f4(d_unf)} = {f4(d_pre + d_unf)} = "
                f"F̄_unfreeze − F_scratch,1 = {f4(total)}.", ""]
    return out, {"noise": noise, "d_unf": d_unf}


# ---------------------------------------------------------------- 4–5. вибір і test

def load_model(path: Path) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(path, map_location="cpu")
    if ckpt["classes"] != CLASSES:
        raise SystemExit(f"Класи в {path.name} ({ckpt['classes']}) не збігаються з CLASSES.")
    model = resnet18(weights=None)
    model.fc = torch.nn.Linear(512, len(CLASSES))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def selection_and_test(root: Path, records: dict, runs_dir: Path, model_path: Path, eff: dict) -> tuple[list[str], dict]:
    regime, seed, means = select_run(records)
    model, ckpt = load_model(model_path)
    if (ckpt["regime"], ckpt["seed"]) != (regime, seed):
        raise SystemExit(f"{model_path.name}: {ckpt['regime']}, зерно {ckpt['seed']}, а за журналами "
                         f"вибір — {regime}, зерно {seed}. Аналіз зупинено.")
    f_val = records[(regime, seed)]["final_val_macro_f1"]
    y_va = loader_labels(eval_loader(root, "validation"))
    f_val_logits = macro_f1(y_va, np.load(runs_dir / f"{regime}_seed{seed}" / "val_logits.npy"))
    if not np.isclose(f_val_logits, f_val, atol=1e-9):
        raise SystemExit(f"macro-F1 зі збережених val_logits ({f_val_logits}) ≠ final_val_macro_f1 ({f_val}).")

    out = ["## 5. Вибір і тестова оцінка", "",
           "Середні F на validation за режимами: " + ", ".join(f"{r} = {f4(m)}" for r, m in means.items()) + ".",
           f"Вибір за журналами: **{regime}, зерно {seed}** (F validation = {f4(f_val)}); "
           f"`{model_path.name}` містить той самий режим і зерно.",
           f"macro-F1 зі збережених `val_logits.npy` = {f4(f_val_logits)} — збігається з `final_val_macro_f1`.", ""]
    if abs(eff["d_unf"]) <= eff["noise"]:
        out += ["|Δunf| ≤ R: вибір між frozen і unfreeze вирішив розкид між зернами, а не доведена перевага режиму.", ""]

    # Test — один прохід, CPU, порядок split.csv.
    loader = eval_loader(root, "test")
    with torch.no_grad():
        logits = torch.cat([model(x) for x, _ in loader]).numpy()
    np.save(RESULTS_DIR / "test_logits.npy", logits)
    y = loader_labels(loader)
    pred = logits.argmax(axis=1)
    n = len(y)
    f_test = macro_f1(y, logits)
    p = float((pred == y).mean())
    se = float(np.sqrt(p * (1 - p) / n))
    rows = [["macro-F1 test", f4(f_test)], ["macro-F1 validation вибраного запуску", f4(f_val)],
            ["Різниця test − validation", f4(f_test - f_val)], ["Точність p (accuracy) test", f4(p)],
            [f"Стандартна похибка √(p(1−p)/n), n = {n}", f4(se)]]
    out += table(["Величина", "Значення"], rows) + [""]
    return out, {"logits": logits, "y": y, "pred": pred, "loader": loader}


# ---------------------------------------------------------------- 6. матриця плутанини

def confusion_section(y: np.ndarray, pred: np.ndarray) -> tuple[list[str], np.ndarray]:
    cm = confusion_matrix(y, pred, labels=list(range(len(CLASSES))))
    out = ["### Матриця плутанини", "", "Рядки — справжній клас, стовпці — передбачений.", ""]
    out += table(["справжній \\ передбачений"] + CLASSES, [[c] + list(row) for c, row in zip(CLASSES, cm)])
    out += ["", "![Матриця плутанини](confusion_test.png)", ""]

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Blues")
    ticks = range(len(CLASSES))
    ax.set_xticks(ticks, CLASSES, rotation=45, ha="right")
    ax.set_yticks(ticks, CLASSES)
    ax.set(xlabel="Передбачений клас", ylabel="Справжній клас", title="Матриця плутанини (test)")
    for i in ticks:
        for j in ticks:
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_test.png", dpi=150)
    plt.close(fig)
    return out, cm


# ---------------------------------------------------------------- 7. п'ять характерних помилок

def pick_errors(cm: np.ndarray, y: np.ndarray, pred: np.ndarray, files: list[str], k: int = 5) -> list[tuple]:
    """Пари (справжній, передбачений) за спаданням частоти, нічиї — за індексами; файл — k-й за іменем."""
    pairs = sorted(((-cm[i, j], i, j) for i in range(len(CLASSES)) for j in range(len(CLASSES))
                    if i != j and cm[i, j] > 0))
    by_pair = {(i, j): sorted(files[n] for n in np.flatnonzero((y == i) & (pred == j))) for _, i, j in pairs}
    picked, rank = [], 0
    while len(picked) < k and any(len(v) > rank for v in by_pair.values()):
        for _, i, j in pairs:
            if len(picked) < k and len(by_pair[(i, j)]) > rank:
                picked.append((by_pair[(i, j)][rank], i, j, int(cm[i, j])))
        rank += 1
    return picked


def errors_section(cm, y, pred, logits, loader) -> list[str]:
    files = loader.dataset.files
    paths = {p.name: p for p, _ in loader.dataset.items}
    index = {name: n for n, name in enumerate(files)}
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    picked = pick_errors(cm, y, pred, files)
    rows = [[f, CLASSES[i], CLASSES[j], f4(probs[index[f], j]), c] for f, i, j, c in picked]
    out = ["### П'ять характерних помилок", ""]
    out += table(["Файл", "Справжній клас", "Передбачений клас", "Імовірність передбаченого класу",
                  "Кількість таких помилок у test"], rows)
    out += ["", "![Характерні помилки](test_errors.png)", ""]

    fig, axes = plt.subplots(1, len(picked), figsize=(3.2 * len(picked), 3.6), squeeze=False)
    for ax, (f, i, j, _) in zip(axes[0], picked):
        with Image.open(paths[f]) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(f"{f}\n{CLASSES[i]} → {CLASSES[j]}, p = {probs[index[f], j]:.3f}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "test_errors.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="тека з seg_train/ і seg_test/")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR, help=argparse.SUPPRESS)
    parser.add_argument("--model", type=Path, default=LAB_DIR / "lab3_model.pt", help=argparse.SUPPRESS)
    args = parser.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)

    missing = [f"{r}_seed{s}" for r, s in RUNS if not (args.runs_dir / f"{r}_seed{s}" / "run.json").exists()]
    if missing:
        raise SystemExit(f"Немає run.json для запусків: {', '.join(missing)}. Спочатку train.py.")
    records = load_run_records(args.runs_dir)  # порядок RUNS: scratch1, frozen1–3, unfreeze1–3

    lines = ["# ЛР3: аналіз запусків і тестова оцінка", ""]
    lines += check_hash(records)
    lines += runs_section(records)
    eff_lines, eff = effects_section(records)
    lines += eff_lines
    sel_lines, t = selection_and_test(args.data, records, args.runs_dir, args.model, eff)
    lines += sel_lines
    cm_lines, cm = confusion_section(t["y"], t["pred"])
    lines += cm_lines
    lines += errors_section(cm, t["y"], t["pred"], t["logits"], t["loader"])

    text = "\n".join(lines)
    (RESULTS_DIR / "analysis.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
