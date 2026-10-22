"""Матриця плутанини, вартість C = 10*FN + FP і пошук порога.

Правило: шахрайство прогнозується, якщо s >= t.
"""

import numpy as np
import pandas as pd

FN_COST = 10
FP_COST = 1


def confusion(y: np.ndarray, s: np.ndarray, t: float) -> dict[str, int]:
    """TP, FP, FN, TN і C для одного порога прямим застосуванням правила s >= t."""
    pred = s >= t
    pos = y == 1
    tp = int(np.count_nonzero(pred & pos))
    fp = int(np.count_nonzero(pred & ~pos))
    fn = int(np.count_nonzero(~pred & pos))
    tn = int(np.count_nonzero(~pred & ~pos))
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "C": FN_COST * fn + FP_COST * fp}


def candidate_table(y: np.ndarray, s: np.ndarray) -> pd.DataFrame:
    """Усі кандидати (+inf і унікальні оцінки) через сортування й кумулятивні суми, O(n log n).

    Рядки впорядковані від найбільшого порога до найменшого.
    """
    y = np.asarray(y)
    s = np.asarray(s)
    # Унікальні оцінки за зростанням і номер групи для кожного об'єкта (тут сортування).
    uniq, inv = np.unique(s, return_inverse=True)
    # Скільки позитивних і негативних мають кожну унікальну оцінку.
    pos_per = np.bincount(inv, weights=(y == 1), minlength=len(uniq)).astype(np.int64)
    neg_per = np.bincount(inv, weights=(y != 1), minlength=len(uniq)).astype(np.int64)
    # Від найбільшої оцінки до найменшої: при t = uniq[k] позитивними стають усі s >= uniq[k],
    # тобто всі групи від найбільшої до k включно — рівні оцінки потрапляють разом.
    uniq, pos_per, neg_per = uniq[::-1], pos_per[::-1], neg_per[::-1]
    tp = np.concatenate([[0], np.cumsum(pos_per)])  # перший рядок — поріг +inf
    fp = np.concatenate([[0], np.cumsum(neg_per)])
    n_pos = int(np.count_nonzero(y == 1))
    n_neg = len(y) - n_pos
    fn = n_pos - tp
    tn = n_neg - fp
    thresholds = np.concatenate([[np.inf], uniq.astype(np.float64)])
    return pd.DataFrame(
        {"threshold": thresholds, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "C": FN_COST * fn + FP_COST * fp}
    )


def best_threshold(table: pd.DataFrame) -> pd.Series:
    """Мінімум C; за нічиєї — найбільший поріг (таблиця йде за спаданням, argmin бере перший)."""
    return table.iloc[int(np.argmin(table["C"].to_numpy()))]


def brute_force_table(y: np.ndarray, s: np.ndarray) -> pd.DataFrame:
    """Незалежна повільна перевірка: кандидати і лічильники рахуються прямим перебором."""
    candidates = [np.inf] + sorted(set(float(v) for v in s), reverse=True)
    rows = []
    for t in candidates:
        tp = fp = fn = tn = 0
        for yi, si in zip(y, s):
            pred = si >= t
            if pred and yi == 1:
                tp += 1
            elif pred:
                fp += 1
            elif yi == 1:
                fn += 1
            else:
                tn += 1
        rows.append({"threshold": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "C": FN_COST * fn + FP_COST * fp})
    return pd.DataFrame(rows)


def brute_force_best(table: pd.DataFrame) -> float:
    """Окреме правило вибору для перебору: мінімальна C, серед рівних — максимальний поріг."""
    c_min = table["C"].min()
    return float(table.loc[table["C"] == c_min, "threshold"].max())
