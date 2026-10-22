"""ЛР3, команда навчання: поділ, перевірки пунктів 1–2, сім запусків, вибір і lab3_model.pt.

    uv run python train.py --data /шлях/до/intel-image-classification

Test тут не використовується.
"""

import argparse
from pathlib import Path

import torch

from common import (CLASSES, EXPECTED_CONTROL, IMG_SIZE, LAB_DIR, RUNS, RUNS_DIR, device, load_run_records,
                    make_split, select_run, split_control, split_sha256, train_run, write_split)


def do_split(root: Path) -> None:
    rows = make_split(root)
    write_split(rows)
    files = [r["file"] for r in rows]
    if len(files) != len(set(files)):
        raise SystemExit("Файл потрапив у дві частини поділу.")
    bad = {k: v for k, v in split_control(rows).items() if v != EXPECTED_CONTROL[k]}
    if bad:
        raise SystemExit(f"Поділ не збігається з контрольною таблицею: {bad}")
    print(f"Поділ збігається з контрольною таблицею (18/18), split.csv sha256={split_sha256()}")


def do_runs(root: Path, dev: torch.device, reuse: bool) -> None:
    for regime, seed in RUNS:
        out = RUNS_DIR / f"{regime}_seed{seed}"
        if reuse and (out / "run.json").exists() and (out / "weights.pt").exists():
            print(f"Запуск {out.name} уже є — пропускаю (--reuse-runs)")
            continue
        print(f"Запуск {out.name}")
        train_run(root, regime, seed, dev, out)


def do_select() -> None:
    records = load_run_records()
    regime, seed, means = select_run(records)
    state = torch.load(RUNS_DIR / f"{regime}_seed{seed}" / "weights.pt", map_location="cpu")
    torch.save({"state_dict": state, "regime": regime, "seed": seed, "classes": CLASSES, "img_size": IMG_SIZE},
               LAB_DIR / "lab3_model.pt")
    print(f"Середні F за режимами: {means}. Вибрано {regime}, зерно {seed} -> lab3_model.pt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="тека з seg_train/ і seg_test/")
    parser.add_argument("--reuse-runs", action="store_true",
                        help="не перенавчати запуски, для яких уже є run.json і ваги (для налагодження)")
    args = parser.parse_args()
    dev = device()
    print(f"Пристрій: {dev}")
    do_split(args.data)
    from checks import run_checks  # пункти 1–2
    run_checks(args.data, dev)
    do_runs(args.data, dev, args.reuse_runs)
    do_select()


if __name__ == "__main__":
    main()
