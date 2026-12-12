"""Phase 5 figures: 12 grouped SHAP signals, subgroup bars, TP local waterfall, PSI drift monitor."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from olist_wp3.config import FIG_DIR
from olist_wp3.plotting import (
    AMBER,
    BLUE,
    CRIMSON,
    GRID_COL,
    NAVY,
    TEAL,
    apply_style,
    clean_axes,
    save_figure,
)


def make_explainability_figures(
    signal_rows: list[dict],
    spearman_sig: float,
    subgroups: dict,
    cases: dict,
    psi_df: pd.DataFrame,
    overall_oot_auc: float,
) -> None:
    """Render 2 executive explainability & drift figures for Slides 8 & 9."""
    apply_style()

    # Figure 1: 12 Collinear-Free Operational Signals + Subgroup Generalization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5), gridspec_kw={"width_ratios": [1.32, 1.0]})

    top = signal_rows[::-1]
    labels = [r["signal"] for r in top]
    lr_shares = [r["lr_share_pct"] for r in top]
    lgb_shares = [r["lgb_share_pct"] for r in top]

    y = np.arange(len(labels))
    h = 0.37
    ax1.barh(y + h / 2, lr_shares, height=h, color=BLUE, label="Logistic Regression (Winner, Exact Grouped SHAP)")
    ax1.barh(y - h / 2, lgb_shares, height=h, color=TEAL, alpha=0.85, label="LightGBM (Challenger, Grouped TreeSHAP)")
    for yi, v_lr in zip(y, lr_shares):
        ax1.text(v_lr + 0.4, yi + h / 2, f"{v_lr:.1f}%", va="center", ha="left", fontsize=7.9, fontweight="bold", color=BLUE)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.4)
    ax1.set_xlim(0, max(max(lr_shares), max(lgb_shares)) + 7.0)
    ax1.set_xlabel("Share of Global Risk Attribution (%)")
    ax1.set_title(
        f"A. Operational Risk Drivers (12 Exact Additive Signals)\n"
        f"Winner & Challenger Agree Strongly (Spearman ρ = {spearman_sig:.2f})"
    )
    clean_axes(ax1, "x")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=7.8)

    cs, cd, ft = subgroups["seller_cold_start"], subgroups["corridor_density"], subgroups["freight_tiers"]
    sg_items = [
        ("Established\nSellers (>=20)", cs["established_sellers"]["roc_auc"], cs["established_sellers"]["ev_top10_refund_brl_pct"]),
        ("Cold-Start\nSellers (<20)", cs["cold_start_sellers"]["roc_auc"], cs["cold_start_sellers"]["ev_top10_refund_brl_pct"]),
        ("Dense\nCorridors", cd["dense_corridors_ge30"]["roc_auc"], cd["dense_corridors_ge30"]["ev_top10_refund_brl_pct"]),
        ("Sparse\nCorridors", cd["sparse_corridors_lt30"]["roc_auc"], cd["sparse_corridors_lt30"]["ev_top10_refund_brl_pct"]),
        ("High Freight\n(> R$ 30)", ft["high_freight_gt30"]["roc_auc"], ft["high_freight_gt30"]["ev_top10_refund_brl_pct"]),
    ]
    x_s = np.arange(len(sg_items))
    bars_s = ax2.bar(x_s, [i[1] for i in sg_items], width=0.58, color=[BLUE, TEAL, BLUE, TEAL, AMBER])
    ax2.axhline(overall_oot_auc, color=NAVY, ls="--", lw=1.3, label=f"Overall OOT Test AUC ({overall_oot_auc:.3f})")
    for b, item in zip(bars_s, sg_items):
        ax2.text(b.get_x() + b.get_width() / 2, item[1] + 0.012, f"{item[1]:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
        ax2.text(b.get_x() + b.get_width() / 2, 0.525, f"Ref R$\n{item[2]:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="white")

    ax2.set_xticks(x_s)
    ax2.set_xticklabels([i[0] for i in sg_items], fontsize=8.2)
    ax2.set_ylim(0.50, 0.90)
    ax2.set_ylabel("Untouched OOT Test ROC-AUC")
    ax2.set_title("B. Subgroup Robustness & Cold-Start Generalization\n(WP2 Corridor Shrinkage Preserves Accuracy on New Sellers)")
    clean_axes(ax2, "y")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=8.0)
    save_figure(fig, FIG_DIR / "fig_p5_shap_global_and_pillars.png")

    # Figure 2: Local Grouped SHAP Waterfall (TP Playbook A) + Monthly PSI Drift Monitor
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.4), gridspec_kw={"width_ratios": [1.18, 1.0]})

    tp = cases["true_positive_playbook_a"]
    contribs = tp["top_signal_contributors"][:7][::-1]
    c_lbls = [f"{c['signal']}\n[{c['context']}]" for c in contribs]
    c_vals = [c["shap_log_odds"] for c in contribs]
    c_cols = [CRIMSON if v > 0 else TEAL for v in c_vals]

    yc = np.arange(len(c_lbls))
    ax1.barh(yc, c_vals, height=0.60, color=c_cols)
    ax1.axvline(0.0, color=NAVY, lw=1.0)
    span = max(abs(min(c_vals)), abs(max(c_vals)), 0.5)
    for yi, v in zip(yc, c_vals):
        off = span * 0.03 if v >= 0 else -span * 0.03
        ha = "left" if v >= 0 else "right"
        ax1.text(v + off, yi, f"{v:+.2f}", va="center", ha=ha, fontsize=8.2, fontweight="bold", color=CRIMSON if v > 0 else TEAL)
    ax1.set_yticks(yc)
    ax1.set_yticklabels(c_lbls, fontsize=7.9)
    ax1.set_xlim(-span * 1.28, span * 1.32)
    ax1.set_xlabel("Exact Grouped SHAP Contribution to Delay Log-Odds")
    ax1.set_title(
        f"A. Real Playbook A Alert (TP: {tp['corridor_sk']}, Freight R$ {tp['freight_value_brl']:.0f})\n"
        f"Risk={tp['pred_prob_platt']*100:.1f}% | Outcome: +{tp['days_late']}d Late (Refund Saved, {int(tp['review_score'])}★)"
    )
    clean_axes(ax1, "x")

    xm = np.arange(len(psi_df))
    psi_prom = psi_df["psi_promised_days"].to_numpy()
    psi_score = np.minimum(psi_df["psi_score"].to_numpy(), 1.65)
    ax2.plot(xm, psi_prom, marker="o", ms=6, lw=2.5, color=CRIMSON, label="PSI: Quoted Promise Window (promised_days)")
    ax2.plot(xm, psi_score, marker="^", ms=5.5, lw=2.0, ls="-.", color=BLUE, label="PSI: Model Risk Score (capped at 1.65 in crisis)")
    ax2.axhline(0.20, color=NAVY, lw=1.5, ls="--", label="WP2 Automated Drift Gate (PSI = 0.20)")
    ax2.axhspan(0.20, 1.75, color="#FEE2E2", alpha=0.32, zorder=0)

    jun_idx = list(psi_df["ym"]).index("2018-06")
    aug_idx = list(psi_df["ym"]).index("2018-08")
    ax2.annotate(
        f"Jun 2018 Early Warning:\nPSI={psi_prom[jun_idx]:.2f} (>0.20)\n2 months before Aug inversion",
        xy=(jun_idx, psi_prom[jun_idx]), xytext=(jun_idx - 3.3, 0.78),
        fontsize=7.9, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=AMBER),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2),
    )
    ax2.annotate(
        f"Aug 2018:\nPSI={psi_prom[aug_idx]:.2f}",
        xy=(aug_idx, psi_prom[aug_idx]), xytext=(aug_idx - 1.6, 1.50),
        fontsize=8.2, fontweight="bold", color=CRIMSON,
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.2),
    )

    ax2.set_xticks(xm)
    ax2.set_xticklabels(psi_df["ym"], rotation=30, ha="right", fontsize=8.2)
    ax2.set_ylabel("Population Stability Index (PSI vs. Train Baseline)")
    ax2.set_xlabel("Production Month")
    ax2.set_ylim(0, 1.75)
    ax2.set_title("B. MLOps Drift Governance: WP2 PSI > 0.20 Alert\n(Fires in June 2018 Immediately on Static Promise Shift)")
    clean_axes(ax2, "y")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=False, fontsize=8.1)
    save_figure(fig, FIG_DIR / "fig_p5_waterfalls_and_psi.png")
    print(f"Saved 2 polished Phase 5 figures to {FIG_DIR}")
