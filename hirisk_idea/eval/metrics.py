"""Accuracy, calibration, fairness, and proxy leakage metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform confidence bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        avg_prob = float(np.mean(y_prob[mask]))
        avg_acc = float(np.mean(y_true[mask]))
        ece += (cnt / n) * abs(avg_prob - avg_acc)
    return float(ece)


def fairness_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sensitive_vec: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute Demographic Parity Diff (DPD), Equalized Odds Diff (EOD), and proxy correlation."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    s = np.asarray(sensitive_vec, dtype=int)
    y_pred = (y_prob >= threshold).astype(int)

    g0 = s == 0
    g1 = s == 1
    n0 = int(np.sum(g0))
    n1 = int(np.sum(g1))
    if n0 == 0 or n1 == 0:
        return {
            "dpd": float("nan"),
            "eod": float("nan"),
            "fpr_gap": float("nan"),
            "proxy_leakage": float("nan"),
            "n_group_0": float(n0),
            "n_group_1": float(n1),
        }

    p_pos_0 = float(np.mean(y_pred[g0]))
    p_pos_1 = float(np.mean(y_pred[g1]))
    dpd = abs(p_pos_1 - p_pos_0)

    def _rate(mask_cond: np.ndarray, target_val: int) -> float:
        sub = mask_cond & (y_true == target_val)
        return float(np.mean(y_pred[sub])) if np.any(sub) else float("nan")

    r1_1, r0_1 = _rate(g1, 1), _rate(g0, 1)
    r1_0, r0_0 = _rate(g1, 0), _rate(g0, 0)
    tpr_gap = abs(r1_1 - r0_1) if np.isfinite(r1_1) and np.isfinite(r0_1) else float("nan")
    fpr_gap = abs(r1_0 - r0_0) if np.isfinite(r1_0) and np.isfinite(r0_0) else float("nan")
    if np.isfinite(tpr_gap) and np.isfinite(fpr_gap):
        eod = max(tpr_gap, fpr_gap)
    elif np.isfinite(tpr_gap):
        eod = tpr_gap
    elif np.isfinite(fpr_gap):
        eod = fpr_gap
    else:
        eod = float("nan")

    if np.std(y_prob) < 1e-12 or np.std(s) < 1e-12:
        proxy_leakage = float("nan")
    else:
        proxy_leakage = float(abs(np.corrcoef(y_prob, s.astype(float))[0, 1]))

    return {
        "dpd": float(dpd),
        "eod": float(eod),
        "fpr_gap": float(fpr_gap),
        "proxy_leakage": proxy_leakage,
        "n_group_0": float(n0),
        "n_group_1": float(n1),
    }


def compute_all_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sensitive_vec: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute predictive, calibration, and fairness metrics for binary decision models."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    y_pred = (y_prob >= threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    try:
        auroc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auroc = 0.5

    ece = expected_calibration_error(y_true, y_prob, n_bins=10)
    brier = float(np.mean((y_prob - y_true.astype(float)) ** 2))

    out = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "auroc": auroc,
        "ece": ece,
        "brier": brier,
    }
    if sensitive_vec is not None:
        out.update(fairness_metrics(y_true, y_prob, sensitive_vec, threshold=threshold))
    return out
