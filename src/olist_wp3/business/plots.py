"""Phase 4 figures: decision threshold sweep, policy comparison, sensitivity heatmap, monthly cash."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from olist_wp3.config import FIG_DIR
from olist_wp3.plotting import (
    AMBER,
    BLUE,
    CRIMSON,
    GRID_COL,
    NAVY,
    SLATE,
    TEAL,
    apply_style,
    clean_axes,
    save_figure,
)


def make_business_figures(
    sweep_df: pd.DataFrame,
    roll_policies: dict,
    oot_policies: dict,
    sens_matrix: np.ndarray,
    alphas: list[float],
    conv_drops: list[float],
    monthly_econ_df: pd.DataFrame,
) -> None:
    """Render 2 high-resolution business decision figures for Slide 7."""
    apply_style()

    # Figure 1: Threshold Sweep Curve + Policy Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"width_ratios": [1.12, 1.0]})

    ax1.plot(
        sweep_df["flag_pct"], sweep_df["ev_net_after_aws_k"],
        color=BLUE, lw=2.6, marker="o", ms=4.5,
        label="Policy D: Expected-Value (P(late) × Freight)",
    )
    ax1.plot(
        sweep_df["flag_pct"], sweep_df["prob_net_after_aws_k"],
        color=TEAL, lw=2.2, ls="-.", marker="s", ms=4.0,
        label="Policy C: Pure Risk Probability P(late)",
    )
    ax1.plot(
        sweep_df["flag_pct"], sweep_df["heur_net_after_aws_k"],
        color=SLATE, lw=1.7, ls="--",
        label="Policy A: Distance Heuristic (WP1 baseline)",
    )
    ax1.axhline(0.0, color=CRIMSON, lw=1.2, ls=":", label="Break-Even After AWS (R$ 0)")
    ax1.axvline(10.0, color=AMBER, lw=1.4, ls="--", alpha=0.85, label="WP1 Playbook A Cap (Trailing p90)")

    r10 = sweep_df.loc[sweep_df["flag_pct"] == 10.0].iloc[0]
    peak_row = sweep_df.loc[sweep_df["ev_net_after_aws_k"].idxmax()]
    ax1.scatter([10.0], [r10["ev_net_after_aws_k"]], color=CRIMSON, s=85, zorder=5)
    ax1.annotate(
        f"Recommended Cap (10%):\nR$ {r10['ev_net_after_aws_k']:.1f}k/mo net\n({r10['ev_ref_cap_pct']:.1f}% of refund R$)",
        xy=(10.0, r10["ev_net_after_aws_k"]),
        xytext=(15.5, r10["ev_net_after_aws_k"] - 14.0),
        fontsize=8.3, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor=CRIMSON),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.2),
    )
    ax1.annotate(
        f"Unconstrained Peak ({peak_row['flag_pct']:.0f}%):\nR$ {peak_row['ev_net_after_aws_k']:.1f}k/mo net",
        xy=(peak_row["flag_pct"], peak_row["ev_net_after_aws_k"]),
        xytext=(peak_row["flag_pct"] + 2.5, peak_row["ev_net_after_aws_k"] + 4.5),
        fontsize=8.0, color=BLUE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1),
    )

    ax1.set_xlabel("Nominal Flag Share = 1 - Trailing-30d Cutoff Quantile (%)")
    ax1.set_ylabel("Monthly Net Cash Savings After AWS (R$ thousands / mo)")
    ax1.set_title("A. Decision Threshold Curve (10-Month Production Cycle)\n(Scaled to 5,000 Orders/Day; Base α=50%, Conv. Drop=1.5%)")
    ax1.set_xlim(1, 36)
    ax1.set_ylim(min(-5, sweep_df["heur_net_after_aws_k"].min() - 6), peak_row["ev_net_after_aws_k"] + 15)
    clean_axes(ax1, "both")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=7.6)

    pol_keys = [
        ("policy_a_heuristic_trailing_p90", "Policy A\nHeuristic\nTrailing p90"),
        ("policy_b_static_prob_threshold", "Policy B\nStatic Prob\nThreshold"),
        ("policy_c_trailing_p90_prob", "Policy C\nML Risk\nTrailing p90"),
        ("policy_d_trailing_p90_ev_freight", "Policy D\nML Expected\nValue Trailing p90"),
    ]
    x = np.arange(len(pol_keys))
    w = 0.36
    net_10m = [roll_policies[k]["prod_150k_mo"]["net_cash_after_aws_brl"] / 1000.0 for k, _ in pol_keys]
    net_oot = [oot_policies[k]["prod_150k_mo"]["net_cash_after_aws_brl"] / 1000.0 for k, _ in pol_keys]

    ax2.bar(x - w / 2, net_10m, w, color=BLUE, label="Full 10-Mo Cycle (Realistic ~5.8% Refund)")
    ax2.bar(x + w / 2, net_oot, w, color=TEAL, label="Jun-Aug OOT Stress Test (Low 2.0% Refund)")
    ax2.axhline(0.0, color=CRIMSON, lw=1.2, ls=":")

    for xi, v1, v2 in zip(x, net_10m, net_oot):
        ax2.text(xi - w / 2, v1 + (1.2 if v1 >= 0 else -3.0), f"R$ {v1:.1f}k", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=BLUE)
        ax2.text(xi + w / 2, v2 + (1.2 if v2 >= 0 else -3.0), f"R$ {v2:.1f}k", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=TEAL)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in pol_keys], fontsize=8.3)
    ax2.set_ylabel("Monthly Net Cash Savings After AWS (R$ thousands / mo)")
    ax2.set_ylim(min(min(net_10m), min(net_oot), -5) - 6, max(net_10m) + 12)
    ax2.set_title("B. Operational Policy Comparison (Net of R$ 3.1k/mo AWS)\n(A/C/D: Score > p90 of Orders Purchased in [t-30d, t))")
    clean_axes(ax2, "y")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=7.8)
    save_figure(fig, FIG_DIR / "fig_p4_threshold_and_policies.png")

    # Figure 2: 2D Break-Even Sensitivity Heatmap + Monthly Cash Resilience
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"width_ratios": [1.05, 1.1]})

    norm_div = TwoSlopeNorm(
        vmin=min(float(sens_matrix.min()), -60.0), vcenter=0.0, vmax=max(float(sens_matrix.max()), 55.0)
    )
    im = ax1.imshow(sens_matrix, cmap="RdYlGn", norm=norm_div, aspect="auto", origin="lower")

    for i in range(len(alphas)):
        for j in range(len(conv_drops)):
            val = sens_matrix[i, j]
            txt_col = "white" if (val < -45 or val > 42) else NAVY
            ax1.text(j, i, f"{val:+.0f}k", ha="center", va="center", fontsize=8.0, fontweight="bold", color=txt_col)

    base_i, base_j = alphas.index(0.50), conv_drops.index(0.015)
    ax1.add_patch(plt.Rectangle((base_j - 0.5, base_i - 0.5), 1, 1, fill=False, edgecolor=NAVY, lw=2.5))
    ax1.set_xticks(np.arange(len(conv_drops)))
    ax1.set_xticklabels([f"{c*100:.1f}%" for c in conv_drops], fontsize=8.2)
    ax1.set_yticks(np.arange(len(alphas)))
    ax1.set_yticklabels([f"{int(a*100)}%" for a in alphas], fontsize=8.5)
    ax1.set_xlabel("Relative Checkout Conversion Drop on Flagged Orders (%)")
    ax1.set_ylabel("Playbook A Delay Resolution Effectiveness (α)")
    ax1.set_title("A. Break-Even Sensitivity: Policy D Trailing p90 (R$ k/mo Net of AWS)\n(Black Box = Base Case: α=50%, 1.5% Conversion Drop)")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Net Cash Savings After AWS (R$ k/month)", fontsize=8.5)

    xm = np.arange(len(monthly_econ_df))
    w2 = 0.27
    ax2.bar(xm - w2, monthly_econ_df["policy_b_net_k"], w2, color=SLATE, alpha=0.8, label="Policy B: Static Prob Threshold")
    ax2.bar(xm, monthly_econ_df["policy_c_net_k"], w2, color=TEAL, label="Policy C: Trailing-p90 P(late)")
    ax2.bar(xm + w2, monthly_econ_df["policy_d_net_k"], w2, color=BLUE, label="Policy D: Trailing-p90 EV (P×Freight)")
    ax2.axhline(0.0, color=CRIMSON, lw=1.2, ls=":")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(monthly_econ_df["ym"], rotation=30, ha="right", fontsize=8.3)
    ax2.set_ylabel("Net Monthly Cash After AWS (R$ k/mo @ 150k orders)")
    ax2.set_xlabel("Production Simulation Month (Retrained Monthly on Mature Outcomes)")
    n_prof_d = int((monthly_econ_df["policy_d_net_k"] > 0).sum())
    n_win_d = int(monthly_econ_df["d_wins"].sum()) if "d_wins" in monthly_econ_df else 0
    ax2.set_title(
        f"B. Monthly Cash Resilience Across Regimes\n"
        f"(Policy D Profitable in {n_prof_d}/{len(monthly_econ_df)} Months; Best Policy in {n_win_d}/{len(monthly_econ_df)})"
    )
    clean_axes(ax2, "y")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=7.8)
    save_figure(fig, FIG_DIR / "fig_p4_sensitivity_and_roi.png")
    print(f"Saved 2 Phase 4 figures to {FIG_DIR}")
