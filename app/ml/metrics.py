"""评估指标：AUC / LogLoss / 校准分桶 / 分位数。"""
import numpy as np


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """秩和法 AUC（处理并列值）。"""
    y = np.asarray(y, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()
    if len(y) < 2 or y.sum() == 0 or y.sum() == len(y):
        return 0.5
    order = np.argsort(p, kind="mergesort")
    y_sorted = y[order]
    ranks = np.arange(1, len(y) + 1)
    # 并列预测值取平均秩
    p_sorted = p[order]
    _, inv, counts = np.unique(p_sorted, return_inverse=True, return_counts=True)
    avg_rank = np.zeros_like(ranks, dtype=np.float64)
    pos = 0
    for c in counts:
        avg_rank[pos:pos + c] = ranks[pos:pos + c].mean()
        pos += c
    n_pos = y_sorted.sum()
    n_neg = len(y) - n_pos
    return float((avg_rank[y_sorted == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def logloss(y: np.ndarray, p: np.ndarray, eps: float = 1e-9) -> float:
    y = np.asarray(y, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()
    p = np.clip(p, eps, 1 - eps)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def calibration(y: np.ndarray, p: np.ndarray, k: int = 10) -> list[dict]:
    """等频分桶校准：每桶 (样本数, 预测均值, 实际均值)。"""
    order = np.argsort(p)
    n = len(y)
    bins = []
    for i in range(k):
        lo, hi = int(i * n / k), int((i + 1) * n / k)
        idx = order[lo:max(hi, lo + 1)]
        if len(idx) == 0:
            continue
        bins.append({
            "count": int(len(idx)),
            "pred": float(p[idx].mean()),
            "actual": float(y[idx].mean()),
        })
    return bins


def bce_grad(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """对 logit 的 BCE 梯度：(p − y)。"""
    return np.asarray(p - y, dtype=np.float64)
