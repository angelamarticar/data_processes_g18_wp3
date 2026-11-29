"""Reusable classification, calibration, business-capture, and drift (PSI) metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error using equal-frequency quantile bins."""
    edges = np.unique(np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        return float(abs(y_true.mean() - y_prob.mean()))
    bin_ids = np.clip(np.digitize(y_prob, edges[1:-1], right=True), 0, len(edges) - 2)
    ece = 0.0
    n = len(y_true)
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        if mask.any():
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index comparing current values against reference quantile bins."""
    eps = 1e-6
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_p = np.clip(np.histogram(ref, bins=edges)[0] / max(len(ref), 1), eps, 1.0)
    cur_p = np.clip(np.histogram(cur, bins=edges)[0] / max(len(cur), 1), eps, 1.0)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    refund_brl: np.ndarray,
    is_refund: np.ndarray,
    is_late_arr: np.ndarray,
) -> dict:
    """Compute discrimination, calibration, and WP1 Top-10%/20% capture metrics."""
    p = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    n = len(y_true)
    base_rate = float(y_true.mean())

    k10 = max(1, int(np.round(0.10 * n)))
    top10_idx = np.argsort(-p, kind="mergesort")[:k10]
    top10 = np.zeros(n, dtype=bool)
    top10[top10_idx] = True

    k20 = max(1, int(np.round(0.20 * n)))
    top20_idx = np.argsort(-p, kind="mergesort")[:k20]

    prec10 = float(y_true[top10].mean())
    return {
        "n_orders": int(n),
        "base_rate": round(base_rate, 5),
        "mean_pred_prob": round(float(p.mean()), 5),
        "roc_auc": round(float(roc_auc_score(y_true, p)), 4),
        "pr_auc": round(float(average_precision_score(y_true, p)), 4),
        "brier_score": round(float(brier_score_loss(y_true, p)), 5),
        "log_loss": round(float(log_loss(y_true, p)), 5),
        "ece": round(compute_ece(y_true, p, n_bins=10), 5),
        "top10_target_recall": round(float(y_true[top10].sum() / max(y_true.sum(), 1)), 4),
        "top10_target_precision": round(prec10, 4),
        "top10_lift": round(float(prec10 / max(base_rate, 1e-9)), 2),
        "top10_late_capture_pct": round(float(is_late_arr[top10].sum() / max(is_late_arr.sum(), 1) * 100), 2),
        "top10_refund_orders_capture_pct": round(float(is_refund[top10].sum() / max(is_refund.sum(), 1) * 100), 2),
        "top10_refund_brl_capture_pct": round(float(refund_brl[top10].sum() / max(refund_brl.sum(), 1e-9) * 100), 2),
        "top20_late_capture_pct": round(float(is_late_arr[top20_idx].sum() / max(is_late_arr.sum(), 1) * 100), 2),
        "top20_refund_brl_capture_pct": round(float(refund_brl[top20_idx].sum() / max(refund_brl.sum(), 1e-9) * 100), 2),
    }
