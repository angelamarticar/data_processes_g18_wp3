"""Publication-ready figures for Phase 3 (5-model benchmark, ROC/PR/calibration, 10m rolling CV)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from olist_wp3.config import FIG_DIR
from olist_wp3.metrics import compute_ece
from olist_wp3.plotting import (
    AMBER,
    BLUE,
    CRIMSON,
    GRID_COL,
    NAVY,
    PURPLE,
    SLATE,
    TEAL,
    apply_style,
    clean_axes,
    save_figure,
)


def make_modeling_figures(
    results: dict,
    test_df: pd.DataFrame,
    test_preds_late: dict[str, np.ndarray],
    cal_preds_late: dict[str, np.ndarray],
    rolling_late: list[dict],
    static_monthly_test: list[dict],
    winner_name: str,
) -> None:
    """Render all 3 Phase 3 figures cleanly using the shared Team 18 palette."""
    apply_style()

    model_order = [
        ("Heuristic_Distance", "Heuristic\n(Distance)"),
        ("Logistic_Regression", "Logistic\nRegression"),
        ("Random_Forest", "Random\nForest"),
        ("LightGBM", "LightGBM"),
        ("XGBoost", "XGBoost"),
    ]
    names_lbl = [lbl for _, lbl in model_order]
    x = np.arange(len(model_order))
    w = 0.36

    # --- Figure 1: 5-Model Comparison ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 5.0))
    val_aucs = [results["target_is_late"]["val_metrics"][k]["roc_auc"] for k, _ in model_order]
    tst_aucs = [results["target_is_late"]["test_metrics"][k]["roc_auc"] for k, _ in model_order]
    ax1.bar(x - w / 2, val_aucs, w, color="#93C5FD", label="Validation (Apr-May 18)")
    ax1.bar(x + w / 2, tst_aucs, w, color=BLUE, label="OOT Test (Jun-Aug 18)")
    ax1.axhline(0.71, color=AMBER, ls="--", lw=1.4, label="WP1 Benchmark (0.71)")
    for xi, vv, tv in zip(x, val_aucs, tst_aucs):
        ax1.text(xi - w / 2, vv + 0.009, f"{vv:.3f}", ha="center", va="bottom", fontsize=7.6, color=SLATE, fontweight="bold")
        ax1.text(xi + w / 2, tv + 0.009, f"{tv:.3f}", ha="center", va="bottom", fontsize=7.8, color=NAVY, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names_lbl, fontsize=8.4)
    ax1.set_ylim(0.35, 0.84)
    ax1.set_ylabel("ROC-AUC (Higher is Better)")
    ax1.set_title("A. Discrimination: Validation vs. OOT Test\n(Distance Heuristic Breaks Under Aug Policy Shift)")
    clean_axes(ax1, "y")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=7.6)

    cap_late = [results["target_is_late"]["test_metrics"][k]["top10_late_capture_pct"] for k, _ in model_order]
    cap_ref = [results["target_is_late"]["test_metrics"][k]["top10_refund_brl_capture_pct"] for k, _ in model_order]
    ax2.bar(x - w / 2, cap_late, w, color=TEAL, label="% Late Orders Captured")
    ax2.bar(x + w / 2, cap_ref, w, color=CRIMSON, label="% Refund R$ Captured")
    ax2.axhline(23.0, color=TEAL, ls=":", lw=1.3, alpha=0.85, label="WP1 Late Target (23%)")
    ax2.axhline(25.0, color=CRIMSON, ls="--", lw=1.3, alpha=0.85, label="WP1 Refund R$ Target (25%)")
    for xi, lv, rv in zip(x, cap_late, cap_ref):
        ax2.text(xi - w / 2, lv + 0.8, f"{lv:.1f}%", ha="center", va="bottom", fontsize=7.5, color=TEAL, fontweight="bold")
        ax2.text(xi + w / 2, rv + 0.8, f"{rv:.1f}%", ha="center", va="bottom", fontsize=7.5, color=CRIMSON, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names_lbl, fontsize=8.4)
    ax2.set_ylim(0, max(cap_ref) + 14)
    ax2.set_ylabel("Share Captured in Top 10% Risk Tier (%)")
    win_ref_cap = results["target_is_late"]["test_metrics"][winner_name]["top10_refund_brl_capture_pct"]
    ax2.set_title(
        f"B. Top-10% Capture on Untouched OOT Test\n"
        f"({winner_name.replace('_', ' ')} Captures {win_ref_cap:.1f}% of Refund R$)"
    )
    clean_axes(ax2, "y")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=7.3)

    lats = [results["target_is_late"]["latencies_ms"][k]["p95_ms"] for k, _ in model_order]
    bars3 = ax3.bar(x, lats, width=0.52, color=[TEAL if v <= 10.0 else CRIMSON for v in lats])
    ax3.axhline(10.0, color=CRIMSON, ls="--", lw=1.5, label="WP2 Inference Budget (10 ms)")
    for b, v in zip(bars3, lats):
        ax3.text(b.get_x() + b.get_width() / 2, v + max(lats) * 0.03, f"{v:.3f} ms" if v < 0.1 else f"{v:.2f} ms", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=NAVY)
    ax3.set_xticks(x)
    ax3.set_xticklabels(names_lbl, fontsize=8.4)
    ax3.set_ylim(0, max(max(lats) * 1.22, 13.0))
    ax3.set_ylabel("Single-Order p95 Latency (ms, 1 CPU)")
    ax3.set_title("C. Production Checkout Serving Latency\n(Vector Scoring vs. WP2 10 ms Budget)")
    clean_axes(ax3, "y")
    ax3.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=7.8)
    save_figure(fig, FIG_DIR / "fig_p3_model_comparison.png")

    # --- Figure 2: ROC, PR, Calibration ---
    y_te = test_df["is_late"].to_numpy(dtype=int)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.9))
    for key, lbl, col, ls, lw in [
        ("Heuristic_Distance", "Heuristic (Distance)", SLATE, "--", 1.5),
        ("Logistic_Regression", "Logistic Regression", BLUE, "-", 2.4),
        ("Random_Forest", "Random Forest", AMBER, ":", 1.8),
        ("LightGBM", "LightGBM", TEAL, "-.", 2.0),
        ("XGBoost", "XGBoost", PURPLE, "-", 1.5),
    ]:
        p = test_preds_late[key]
        fpr, tpr, _ = roc_curve(y_te, p)
        ax1.plot(fpr, tpr, color=col, ls=ls, lw=lw, label=f"{lbl} ({roc_auc_score(y_te, p):.3f})")
        prec, rec, _ = precision_recall_curve(y_te, p)
        ax2.plot(rec, prec, color=col, ls=ls, lw=lw, label=f"{lbl} ({average_precision_score(y_te, p):.3f})")

    ax1.plot([0, 1], [0, 1], color="#CBD5E1", ls=":", lw=1.2)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.set_title("A. ROC Curve (Untouched OOT Test)")
    clean_axes(ax1, "both")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=7.8)

    ax2.axhline(y_te.mean(), color="#94A3B8", ls=":", lw=1.2, label=f"Base Rate ({y_te.mean():.3f})")
    ax2.set_xlabel("Recall (Share of Late Orders Caught)")
    ax2.set_ylabel("Precision")
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 0.35)
    ax2.set_title("B. Precision-Recall Curve (OOT Test)")
    clean_axes(ax2, "both")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=7.8)

    def _cal_bins(y, p, n_bins=10):
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
        bids = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
        pts = [(p[bids == b].mean(), y[bids == b].mean()) for b in range(len(edges) - 1) if (bids == b).sum() >= 20]
        return np.array([a[0] for a in pts]), np.array([a[1] for a in pts])

    raw_p = test_preds_late[winner_name]
    for lbl, probs, col, mk in [
        (f"{winner_name.replace('_', ' ')} Raw (ECE={compute_ece(y_te, raw_p):.4f})", raw_p, BLUE, "o"),
        (f"Platt Calibrated (ECE={compute_ece(y_te, cal_preds_late['test_platt']):.4f})", cal_preds_late["test_platt"], TEAL, "s"),
        (f"Isotonic Calibrated (ECE={compute_ece(y_te, cal_preds_late['test_isotonic']):.4f})", cal_preds_late["test_isotonic"], AMBER, "^"),
    ]:
        mp, mt = _cal_bins(y_te, probs)
        ax3.plot(mp, mt, marker=mk, ms=5, lw=2.0, color=col, label=lbl)

    lim = max(0.16, float(np.quantile(raw_p, 0.98)) * 1.2)
    ax3.plot([0, lim], [0, lim], color=SLATE, ls="--", lw=1.2, label="Perfect Calibration")
    ax3.set_xlim(0, lim)
    ax3.set_ylim(0, lim)
    ax3.set_xlabel("Mean Predicted Delay Probability")
    ax3.set_ylabel("Observed Late Delivery Rate")
    ax3.set_title(f"C. Reliability Diagram ({winner_name.replace('_', ' ')})\n(Strong Calibration Despite Policy Shift)")
    clean_axes(ax3, "both")
    ax3.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=7.4)
    save_figure(fig, FIG_DIR / "fig_p3_roc_pr_calibration.png")

    # --- Figure 3: 10-Month Rolling Retraining Stability ---
    rdf = pd.DataFrame(rolling_late)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.2, 7.4), sharex=True, gridspec_kw={"height_ratios": [1.05, 1.0]})
    x_m = np.arange(len(rdf))
    for i_m, ym_s in enumerate(rdf["ym"]):
        shade = "#FEF3C7" if ym_s == "2017-11" else ("#FEE2E2" if ym_s in {"2018-02", "2018-03"} else ("#E0F2FE" if ym_s == "2018-06" else None))
        if shade:
            ax1.axvspan(i_m - 0.38, i_m + 0.38, color=shade, alpha=0.62, zorder=0)
            ax2.axvspan(i_m - 0.38, i_m + 0.38, color=shade, alpha=0.62, zorder=0)

    ax1.plot(x_m, rdf["roc_auc"], marker="o", ms=6, lw=2.5, color=BLUE, label=f"Logistic Regression (Monthly Retrain, Avg={rdf['roc_auc'].mean():.3f})")
    ax1.plot(x_m, rdf["lgb_roc_auc"], marker="^", ms=5.5, lw=1.9, ls="-.", color=TEAL, label=f"LightGBM Challenger (Monthly Retrain, Avg={rdf['lgb_roc_auc'].mean():.3f})")
    ax1.plot(x_m, rdf["heuristic_roc_auc"], marker="s", ms=5, lw=1.6, ls="--", color=SLATE, label=f"Distance Heuristic (Avg={rdf['heuristic_roc_auc'].mean():.3f})")
    ax1.axhline(0.71, color=AMBER, ls=":", lw=1.4, label="WP1 Benchmark (0.71)")
    for xi, v in zip(x_m, rdf["roc_auc"]):
        ax1.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=BLUE)
    ax1.set_ylim(0.25, 0.88)
    ax1.set_ylabel("Monthly Out-of-Time ROC-AUC")
    ax1.set_title("10-Month Production Retraining Stability (Nov 2017 - Aug 2018)\nRegimes: Black Friday (Amber) | Feb-Mar Logistics Crisis (Red) | Jun-Aug Static Promise Swing (Blue)")
    clean_axes(ax1, "y")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=8.2, ncol=2)

    ax2.plot(x_m, rdf["base_rate"] * 100, marker="o", ms=6, lw=2.4, color=CRIMSON, label="Observed Late Rate (%)")
    ax2.plot(x_m, rdf["mean_pred_prob"] * 100, marker="^", ms=5.5, lw=2.0, color=BLUE, label="Logistic Regression Predicted Risk (%)")
    st_x = [list(rdf["ym"]).index(r["ym"]) for r in static_monthly_test]
    ax2.plot(st_x, [r["mean_pred_prob"] * 100 for r in static_monthly_test], marker="D", ms=6, lw=2.0, ls="--", color=PURPLE, label="Stale Static Model (Trained <= Mar 18)")
    ax2.set_xticks(x_m)
    ax2.set_xticklabels([f"{ym}\n(Prom:{p:.0f}d)" for ym, p in zip(rdf["ym"], rdf["avg_promised_days"])], fontsize=8.3)
    ax2.set_ylabel("Late Delivery Rate (%)")
    ax2.set_xlabel("Purchase Month (with Olist Average Static Promised Window)")
    ax2.set_ylim(0, max(rdf["base_rate"].max(), rdf["mean_pred_prob"].max()) * 118)
    clean_axes(ax2, "y")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=8.3)
    save_figure(fig, FIG_DIR / "fig_p3_monthly_rolling_stability.png")
