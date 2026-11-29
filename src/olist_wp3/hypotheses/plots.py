"""Publication-ready figures for Phase 2 hypothesis tests (H1, H3, H4)."""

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
    LIGHT_BG,
    NAVY,
    SLATE,
    TEAL,
    apply_style,
    clean_axes,
    save_figure,
)


def make_hypothesis_figures(h1: dict, h3: dict, h4: dict) -> None:
    """Render fig_h1, fig_h3, and fig_h4 using the shared Team 18 palette."""
    apply_style()

    # --- Figure H1: Stratification + Portuguese NLP ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    rows = [
        ("Reliable Sellers\n(0% prior late)", h1["stratified"]["seller_reliability_tiers"][0]),
        ("High-Risk Sellers\n(>15% prior late)", h1["stratified"]["seller_reliability_tiers"][-1]),
        ("Light Parcels\n(<0.5 kg)", h1["stratified"]["weight_tiers"][0]),
        ("Heavy Parcels\n(>5 kg)", h1["stratified"]["weight_tiers"][-1]),
        ("Low Price\n(<= R$50)", h1["stratified"]["price_tiers"][0]),
        ("High Price\n(> R$200)", h1["stratified"]["price_tiers"][-1]),
        ("Furniture & Decor\n(Bulky category)", next(r for r in h1["stratified"]["top_categories"] if r["stratum"] == "furniture_decor")),
        ("Health & Beauty\n(Small category)", next(r for r in h1["stratified"]["top_categories"] if r["stratum"] == "health_beauty")),
    ][::-1]
    y = np.arange(len(rows))
    on_v = [r[1]["ontime_neg_rate"] * 100 for r in rows]
    lt_v = [r[1]["late_neg_rate"] * 100 for r in rows]
    ax1.hlines(y, on_v, lt_v, color=SLATE, alpha=0.45, lw=2.2, zorder=1)
    ax1.scatter(on_v, y, color=TEAL, s=75, label="On-Time (<= 0d)", zorder=3)
    ax1.scatter(lt_v, y, color=CRIMSON, s=75, label="Late (> 0d)", zorder=3)
    for yi, ov, lv in zip(y, on_v, lt_v):
        ax1.text(ov - 1.5, yi, f"{ov:.0f}%", va="center", ha="right", fontsize=8.5, color=TEAL, fontweight="bold")
        ax1.text(lv + 1.5, yi, f"{lv:.0f}%", va="center", ha="left", fontsize=8.5, color=CRIMSON, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows])
    ax1.set_xlim(0, 78)
    ax1.set_xlabel("Share of 1-2 Star Reviews (%)")
    ax1.set_title("H1a: Late Penalty Holds Across Every Stratum\n(Controlling for Seller Quality, Weight, Price & Category)")
    clean_axes(ax1, "x")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=9)

    nlp_l, nlp_o = h1["nlp_portuguese_reviews"]["late_negative_with_text"], h1["nlp_portuguese_reviews"]["ontime_negative_with_text"]
    x = np.arange(2)
    d_only = [nlp_l["delay_only_pct"], nlp_o["delay_only_pct"]]
    both_k = [nlp_l["both_delay_and_defect_pct"], nlp_o["both_delay_and_defect_pct"]]
    def_only = [nlp_l["defect_only_pct"], nlp_o["defect_only_pct"]]
    oth = [nlp_l["other_unspecified_pct"], nlp_o["other_unspecified_pct"]]
    bot2 = np.array(d_only) + np.array(both_k)
    bot3 = bot2 + np.array(def_only)
    ax2.bar(x, d_only, 0.52, label="Delivery / Delay only", color=CRIMSON)
    ax2.bar(x, both_k, 0.52, bottom=d_only, label="Both Delay & Defect", color=AMBER)
    ax2.bar(x, def_only, 0.52, bottom=bot2, label="Product Defect / Wrong Item only", color=BLUE)
    ax2.bar(x, oth, 0.52, bottom=bot3, label="Other / Unspecified", color="#94A3B8")
    for xi in range(2):
        for val, bt in [(d_only[xi], 0), (both_k[xi], d_only[xi]), (def_only[xi], bot2[xi]), (oth[xi], bot3[xi])]:
            if val >= 6.0:
                ax2.text(xi, bt + val / 2, f"{val:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Late 1-2★\nwith text\n(n={nlp_l['n_comments']:,})", f"On-Time 1-2★\nwith text\n(n={nlp_o['n_comments']:,})"])
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Share of Commented 1-2 Star Reviews (%)")
    ax2.set_title("H1b: Portuguese Review Text Audit (NLP)\n(What Customers Explicitly Blame in 1-2★ Comments)")
    clean_axes(ax2, None)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8.5)
    save_figure(fig, FIG_DIR / "fig_h1_confounder_and_nlp.png")

    # --- Figure H3: Persistence + Delay Origin Decomposition ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})
    s_t, c_t = h3["seller_persistence_min10"]["next_month_by_tier"], h3["corridor_persistence_min10"]["next_month_by_tier"]
    s_next, c_next = [t["mean_rate_m1_pct"] for t in s_t], [t["mean_rate_m1_pct"] for t in c_t]
    x = np.arange(len(s_t))
    ax1.bar(x - 0.18, s_next, 0.36, color=BLUE, label=f"Sellers (shock-adj. ρ={h3['seller_persistence_min10']['spearman_shock_adjusted']:.2f})")
    ax1.bar(x + 0.18, c_next, 0.36, color=TEAL, label=f"Corridors (shock-adj. ρ={h3['corridor_persistence_min10']['spearman_shock_adjusted']:.2f})")
    for xi, sv, cv in zip(x, s_next, c_next):
        ax1.text(xi - 0.18, sv + 0.4, f"{sv:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=BLUE)
        ax1.text(xi + 0.18, cv + 0.4, f"{cv:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=TEAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels([t["tier_month_m"].replace(" ", "\n", 1) for t in s_t])
    ax1.set_ylabel("Next-Month (m+1) Late Delivery Rate (%)")
    ax1.set_xlabel("Current-Month (m) Late Delivery Tier (entities with >=10 orders/mo)")
    ax1.set_ylim(0, max(max(s_next), max(c_next)) * 1.25)
    ax1.set_title("H3a: Month-to-Month Risk Persistence\n(High-Risk Sellers & Corridors Stay Risky Next Month)")
    clean_axes(ax1, "y")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID_COL)

    dec = h3["delay_source_decomposition"]
    vals = [dec["pct_of_late_orders_with_late_seller_handoff"], dec["pct_of_late_orders_carrier_transit_only"]]
    bars = ax2.bar(["Late Orders:\nSeller Missed SLA\n(Dispatch + Transit)", "Late Orders:\nSeller On-Time\n(Carrier Transit Only)"], vals, width=0.5, color=[AMBER, CRIMSON])
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=11, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 92)
    ax2.set_ylabel("Share of All Late Deliveries (%)")
    ax2.set_title(f"H3b: Where Delays Actually Originate\n(Late Handoff Risk: {dec['late_rate_when_handoff_late_pct']:.1f}% vs {dec['late_rate_when_handoff_ontime_pct']:.1f}% On-Time Handoff)")
    clean_axes(ax2, "y")
    ax2.annotate(
        f"Operational takeaway:\n24h seller alerts target {vals[0]:.1f}% of delays;\ncorridor promise buffers are essential for\nthe {vals[1]:.1f}% arising in carrier transit.",
        xy=(0.27, 0.72), xycoords="axes fraction", ha="center", va="center", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=LIGHT_BG, edgecolor=GRID_COL),
    )
    save_figure(fig, FIG_DIR / "fig_h3_persistence_and_decomposition.png")

    # --- Figure H4: Equal-Transit Expectation Effect + Discontinuity ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    curve = pd.DataFrame(h4["equal_transit_day_curve"])
    ax1.plot(curve["actual_transit_days"], curve["mean_score_ontime"], marker="o", ms=4.5, lw=2.2, color=TEAL, label="Delivered On-Time (<= Promised)")
    ax1.plot(curve["actual_transit_days"], curve["mean_score_late_1_3d"], marker="s", ms=4.5, lw=2.0, color=AMBER, label="1-3 Days Late (Grace Window)")
    ax1.plot(curve["actual_transit_days"], curve["mean_score_late_gt_3d"], marker="^", ms=4.5, lw=2.2, color=CRIMSON, label=">3 Days Late (Refund Trigger)")
    spot = h4["spotlight_18d_actual_transit"]
    ax1.axvline(18, color=SLATE, ls=":", alpha=0.6)
    ax1.annotate(
        f"Same ~18d actual transit:\nOn-Time: {spot['ontime']['mean_score']:.2f}★\n>3d Late: {spot['late_gt_3d']['mean_score']:.2f}★",
        xy=(18, spot["late_gt_3d"]["mean_score"]), xytext=(19.8, 2.52), fontsize=8.5, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=CRIMSON, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.3),
    )
    ax1.set_xlabel("Actual Purchase-to-Delivery Transit Duration (Calendar Days)")
    ax1.set_ylabel("Mean Customer Review Score (1-5 Stars)")
    ax1.set_ylim(1.3, 4.7)
    ax1.set_title("H4a: Equal Actual Transit Time, Different Promise\n(Ratings Collapse When Crossing the Promised Date)")
    clean_axes(ax1, "both")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=8.5)

    rdd = pd.DataFrame(h4["discontinuity_around_promise"])
    ax2.bar(rdd["days_late"], rdd["mean_score"], color=[TEAL if d <= 0 else (AMBER if d <= 3 else CRIMSON) for d in rdd["days_late"]], width=0.78)
    ax2.axvline(0.5, color=NAVY, ls="--", lw=1.3, label="Promised Date Missed (Day +1)")
    ax2.axvline(3.5, color=CRIMSON, ls="-.", lw=1.3, label="Refund Threshold (Day +4)")
    fe = h4["fixed_effects_regression"]
    ax2.annotate(
        f"Exact Transit-Day Fixed Effects:\n• Miss by 1-3d: {fe['penalty_1_3d_late_stars']:.2f}★\n• Miss by >3d: {fe['penalty_gt_3d_late_stars']:.2f}★\n• +1 actual day: {fe['marginal_effect_per_actual_transit_day_stars']:.3f}★\n(1 miss >3d ≈ {fe['equivalent_actual_days_for_gt3d_miss']:.0f} extra transit days!)",
        xy=(0.03, 0.05), xycoords="axes fraction", fontsize=8.3, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor=GRID_COL, alpha=0.95),
    )
    ax2.set_xlabel("Delivery Timing vs. Promised Date (days_late = Delivered - Promised)")
    ax2.set_ylabel("Mean Customer Review Score (1-5 Stars)")
    ax2.set_ylim(0, 4.8)
    ax2.set_xticks(range(-10, 11, 2))
    ax2.set_title("H4b: Expectation Cliff Around the Promised Date\n(Early Margin Adds ~0★; Missing Promise Destroys Rating)")
    clean_axes(ax2, "y")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=8.3)
    save_figure(fig, FIG_DIR / "fig_h4_expectation_effect.png")
