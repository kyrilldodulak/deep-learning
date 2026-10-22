"""ЛР2: аналіз порогів зі збережених прогнозів (без навчання і без CSV).

    uv run python analysis.py --saved results

Пункти 2–4 завдання: криві й поріг на validation, перевірка на наборах A/B/C, оцінка test.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from lab2_starter import load_predictions, split_summary
from threshold import best_threshold, brute_force_best, brute_force_table, candidate_table, confusion

CHECK_SETS = {
    "A": ([0.9, 0.7, 0.7, 0.4, 0.2, 0.1], [0, 1, 0, 1, 0, 0]),
    "B": ([0.9, 0.6, 0.3], [0, 0, 0]),
    "C": ([0.8] + [0.5] * 11 + [0.2], [1] + [1] + [0] * 10 + [0]),
}


def fmt_t(t: float) -> str:
    return "+inf" if np.isinf(t) else f"{t:.6g}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def check_sets(out) -> None:
    out("## 3. Перевірка пошуку порога на наборах A, B, C")
    out()
    for name, (s, y) in CHECK_SETS.items():
        s, y = np.array(s), np.array(y)
        fast = candidate_table(y, s)
        slow = brute_force_table(y, s)
        same_counts = fast[["TP", "FP", "FN", "TN", "C"]].equals(slow[["TP", "FP", "FN", "TN", "C"]])
        same_thr = np.array_equal(fast["threshold"].to_numpy(), slow["threshold"].to_numpy())
        t_fast = float(best_threshold(fast)["threshold"])
        t_slow = brute_force_best(slow)
        ok = same_counts and same_thr and t_fast == t_slow
        shown = fast.copy()
        shown["threshold"] = shown["threshold"].map(fmt_t)
        out(f"### Набір {name}")
        out()
        out(f"s = {s.tolist()}, y = {y.tolist()}")
        out()
        out(md_table(shown))
        out()
        out(f"Обраний поріг: кумулятивні суми — {fmt_t(t_fast)}, перебір — {fmt_t(t_slow)}. "
            f"Лічильники збігаються: {'так' if same_counts and same_thr else 'ні'}. Перевірку пройдено: {'так' if ok else 'ні'}.")
        out()
        if not ok:
            raise SystemExit(f"Перевірка на наборі {name} не пройдена — тестову оцінку не виконуємо.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--saved", type=Path, required=True, help="тека зі збереженими прогнозами")
    args = parser.parse_args()
    res = args.saved
    data = load_predictions(res)
    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    out("# ЛР2: результати аналізу")
    out()
    out("## Поділ")
    out()
    out(md_table(split_summary(data).assign(positive_fraction=lambda d: d["positive_fraction"].map(lambda v: f"{v:.4%}"))))
    out()

    # --- Пункт 2: validation ---
    y_va, s_va = data["validation_y"], data["validation_scores"].astype(np.float64)
    roc_auc = roc_auc_score(y_va, s_va)
    prec, rec, _ = precision_recall_curve(y_va, s_va)
    fpr, tpr, _ = roc_curve(y_va, s_va)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(rec, prec)
    axes[0].axhline(y_va.mean(), ls="--", c="gray", label=f"частка шахрайства {y_va.mean():.4f}")
    axes[0].set(xlabel="Повнота (recall)", ylabel="Точність (precision)", title="PR-крива, validation")
    axes[0].legend()
    axes[1].plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[1].plot([0, 1], [0, 1], ls="--", c="gray")
    axes[1].set(xlabel="FPR", ylabel="TPR (recall)", title="ROC-крива, validation")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(res / "curves_validation.png", dpi=120)
    plt.close(fig)

    table = candidate_table(y_va, s_va)
    table.to_csv(res / "threshold_candidates.csv", index=False)
    best = best_threshold(table)
    t_star = float(best["threshold"])
    (res / "threshold.json").write_text(json.dumps({"t_star": t_star}, indent=2) + "\n", encoding="utf-8")

    out("## 2. Вибір порога на validation")
    out()
    out(f"ROC-AUC (validation): {roc_auc:.6f}. Кандидатів порога: {len(table)}. t* = {t_star!r}")
    out()
    rows = []
    for label, t in (("Стандартний поріг 0,5", 0.5), ("Мінімум вартості t*", t_star), ("Усі негативні", np.inf)):
        rows.append({"Правило на validation": label, "Поріг": fmt_t(t)} | confusion(y_va, s_va, t))
    out(md_table(pd.DataFrame(rows)))
    out()
    # Звірка: прямий підрахунок для t* має збігтися з рядком таблиці.
    direct = confusion(y_va, s_va, t_star)
    assert all(direct[k] == int(best[k]) for k in direct), "рядок t* не збігається з прямим підрахунком"

    # --- Пункт 3 ---
    check_sets(out)

    # --- Пункт 4: test, поріг уже зафіксований ---
    y_te, s_te = data["test_y"], data["test_scores"].astype(np.float64)
    cm = confusion(y_te, s_te, t_star)
    tp, fp, fn = cm["TP"], cm["FP"], cm["FN"]
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    out("## 4. Тестова оцінка з порогом t*")
    out()
    out(md_table(pd.DataFrame([{"Поріг": fmt_t(t_star)} | cm])))
    out()
    out(f"precision = {precision:.4f}, recall = {recall:.4f}")
    out()
    cm_half = confusion(y_te, s_te, 0.5)
    out(f"Для довідки (поріг не змінюється): на test при 0,5 — {cm_half}")
    out()

    row_ids, amount = data["test_row_ids"], data["test_amount"]
    pred = s_te >= t_star
    err = []
    for kind, mask in (("FP", pred & (y_te == 0)), ("FN", ~pred & (y_te == 1))):
        idx = np.flatnonzero(mask)
        idx = idx[np.argsort(row_ids[idx])][:5]
        for i in idx:
            err.append({"Рядок CSV": int(row_ids[i]), "Тип помилки": kind, "Мітка": int(y_te[i]),
                        "Оцінка s": f"{s_te[i]:.6g}", "Відстань s − t*": f"{s_te[i] - t_star:+.3g}", "Amount": f"{amount[i]:.2f}"})
    err_df = pd.DataFrame(err)
    err_df.to_csv(res / "test_errors.csv", index=False)
    out("### Перші п'ять FP і FN (за номером рядка CSV)")
    out()
    out(md_table(err_df))
    out()
    out("Середній Amount: усі транзакції test — "
        f"{amount.mean():.2f}, шахрайські test — {amount[y_te == 1].mean():.2f}")

    (res / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nЗбережено: {res / 'analysis.md'}")


if __name__ == "__main__":
    main()
