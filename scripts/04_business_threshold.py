"""Phase 4 runner: business cost matrix, deployable policy rules, bootstrap CIs & sensitivity.

Checkout rule (Policies A, C, D): an order purchased on day d is flagged if its score exceeds the
daily cutoff, a 00:00 snapshot equal to the p90 of the scores of orders purchased in [d-30d, d)
(`daily_trailing_cutoffs`; in production, the value refreshed nightly in Redis). OOT test: the stream is seeded with Validation
(Apr-May 2018) scores of the same winner model. 10-month cycle: each month's stream is seeded with
the previous 30 days re-scored by the model in force that month. Policy B keeps the static
probability threshold tuned on Validation. The per-month exact top-10% (`top_k_mask_by_month`)
is reported only as a non-deployable "oracle quota" reference.
"""

from __future__ import annotations

import json

import pandas as pd

from olist_wp3.business import (
    ORACLE_KEYS,
    POLICY_KEYS,
    bootstrap_ci,
    build_monthly_resilience,
    build_oracle_quota_masks,
    build_policy_masks,
    build_threshold_sweep,
    compute_sensitivity_matrix,
    evaluate_policies,
    make_business_figures,
    tune_static_threshold_on_val,
)
from olist_wp3.config import (
    AWS_PLATFORM_COST_BRL_MO,
    BASE_ALPHA,
    BASE_CONV_DROP,
    FIG_DIR,
    FLAG_CAPACITY_FRAC,
    NEG_REVIEW_DELTA,
    OLIST_TAKE_RATE,
    OPS_ALERT_COST_BRL,
    OUT_DIR,
    PROD_ORDERS_PER_MONTH,
    TRAILING_CUTOFF_WINDOW_DAYS,
    ensure_utf8_stdout,
)

OOT_COLS = ("prob_late_Heuristic_Distance", "prob_late_winner_platt", "ev_score")
ROLL_COLS = ("heuristic_prob", "rolling_lr_prob", "ev_score")


def _print_policies(label: str, pdict: dict) -> None:
    print(f"\n  --- {label} ---")
    for k, v in pdict.items():
        pm = v["prod_150k_mo"]
        print(
            f"  {k:34s} | Flag={v['flag_rate_pct']:5.2f}% | LateCap={v['recall_late_pct']:5.1f}% "
            f"RefR$Cap={v['captured_refund_brl_pct']:5.1f}% | Net150k/mo(after AWS)=R$ {pm['net_cash_after_aws_brl']:8,.0f} "
            f"| Avoided1-2★/mo={pm['avoided_neg_reviews_per_month']:5,.0f} | BE α={v['breakeven_alpha_pct']:5.1f}% "
            f"BE ConvDrop={v['breakeven_conv_drop_pct']:5.2f}%"
        )


def main() -> None:
    ensure_utf8_stdout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading Phase 3 out-of-sample predictions and 30-day seed scores ...")
    pred_df = pd.read_parquet(OUT_DIR / "test_predictions.parquet")
    roll_df = pd.read_parquet(OUT_DIR / "rolling_cv_predictions.parquet")
    roll_seed = pd.read_parquet(OUT_DIR / "rolling_cv_seed_scores.parquet")

    val_df = pred_df[pred_df["split"] == "validation"].copy().reset_index(drop=True)
    oot_df = pred_df[pred_df["split"] == "oot_test"].copy().reset_index(drop=True)
    for d, p in ((val_df, "prob_late_winner_platt"), (oot_df, "prob_late_winner_platt"),
                 (roll_df, "rolling_lr_prob"), (roll_seed, "rolling_lr_prob")):
        d["ev_score"] = d[p] * d["freight_value_brl"]

    print("[2/5] Tuning static probability threshold on Validation (Apr-May 2018) ...")
    t_static, val_static_res = tune_static_threshold_on_val(val_df, "prob_late_winner_platt")
    print(
        f"  Optimal static threshold on Val: t* = {t_static:.4f} "
        f"(flags {val_static_res['flag_rate_pct']:.1f}%, Net R$ {val_static_res['net_cash_saved_brl']:,.0f})"
    )

    print("\n[3/5] Building trailing-p90 checkout masks and evaluating policies ...")
    oot_masks = build_policy_masks(oot_df, val_df, *OOT_COLS, t_static)
    roll_masks = build_policy_masks(roll_df, roll_seed, *ROLL_COLS, t_static, group_col="ym")
    oot_oracle = build_oracle_quota_masks(oot_df, *OOT_COLS)
    roll_oracle = build_oracle_quota_masks(roll_df, *ROLL_COLS)

    oot_policies = evaluate_policies(oot_df, oot_masks)
    roll_policies = evaluate_policies(roll_df, roll_masks)
    oot_oracle_res = evaluate_policies(oot_df, oot_oracle)
    roll_oracle_res = evaluate_policies(roll_df, roll_oracle)
    _print_policies("UNTOUCHED OOT TEST (Jun-Aug 18)", oot_policies)
    _print_policies("10-MONTH PRODUCTION CYCLE (Nov 17 - Aug 18)", roll_policies)
    _print_policies("ORACLE QUOTA REFERENCE (not deployable) - 10-MONTH CYCLE", roll_oracle_res)

    sweep_df = build_threshold_sweep(roll_df, roll_seed)
    monthly_roll_df = build_monthly_resilience(roll_df, roll_masks, roll_oracle[ORACLE_KEYS["d"]])
    monthly_oot_df = build_monthly_resilience(oot_df, oot_masks, oot_oracle[ORACLE_KEYS["d"]])
    print("\n  Monthly flagged % and net R$k/mo (10-month cycle):")
    print(monthly_roll_df[[
        "ym", "policy_a_flag_pct", "policy_b_flag_pct", "policy_c_flag_pct", "policy_d_flag_pct",
        "policy_a_net_k", "policy_b_net_k", "policy_c_net_k", "policy_d_net_k", "best_policy",
    ]].to_string(index=False))

    print("\n[4/5] Computing 1,000x bootstrap 95% CIs and break-even sensitivity matrix ...")
    alphas = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
    conv_drops = [0.000, 0.015, 0.030, 0.050, 0.080, 0.120, 0.160, 0.200]
    sens_matrix = compute_sensitivity_matrix(roll_df, roll_masks[POLICY_KEYS["d"]], alphas, conv_drops)

    boot_oot = bootstrap_ci(oot_df, "prob_late_winner_platt", {**oot_masks, ORACLE_KEYS["d"]: oot_oracle[ORACLE_KEYS["d"]]})
    boot_roll = bootstrap_ci(roll_df, "rolling_lr_prob", {**roll_masks, ORACLE_KEYS["d"]: roll_oracle[ORACLE_KEYS["d"]]})

    print("\n[5/5] Saving Phase 4 JSON summary and figures ...")
    summary = {
        "assumptions": {
            "base_alpha_playbook_effectiveness": BASE_ALPHA,
            "ops_alert_cost_brl": OPS_ALERT_COST_BRL,
            "olist_take_rate": OLIST_TAKE_RATE,
            "base_conversion_drop": BASE_CONV_DROP,
            "h1_neg_review_delta_pp": round(NEG_REVIEW_DELTA * 100, 2),
            "wp2_production_orders_per_month": PROD_ORDERS_PER_MONTH,
            "wp2_aws_platform_cost_brl_month": AWS_PLATFORM_COST_BRL_MO,
            "static_threshold_tuned_on_val": t_static,
            "flag_capacity_frac": FLAG_CAPACITY_FRAC,
            "checkout_cutoff_rule": (
                f"Policies A/C/D flag an order purchased on day d if score > daily cutoff (00:00 snapshot) = "
                f"p{int(round((1 - FLAG_CAPACITY_FRAC) * 100))} of scores of orders purchased in "
                f"[d-{TRAILING_CUTOFF_WINDOW_DAYS}d, d). OOT test seeded with Validation Apr-May 2018 "
                "scores (same winner model); 10-month cycle seeded with the previous 30 days re-scored by the model "
                "in force each month. Policy B: static threshold tuned on Validation."
            ),
        },
        "oot_test_policies_jun_aug_2018": oot_policies,
        "production_cycle_10m_policies": roll_policies,
        "oracle_quota_reference_not_deployable": {
            "description": "Exact per-month top-10% (top_k_mask_by_month): uses the whole month's score distribution.",
            "oot_test_jun_aug_2018": oot_oracle_res,
            "production_cycle_10m": roll_oracle_res,
        },
        "threshold_sweep_10m": sweep_df.to_dict(orient="records"),
        "monthly_resilience_10m": monthly_roll_df.to_dict(orient="records"),
        "monthly_policies_oot_test": monthly_oot_df.to_dict(orient="records"),
        "policy_d_win_months": {
            "production_cycle_10m": monthly_roll_df.loc[monthly_roll_df["d_wins"], "ym"].tolist(),
            "production_cycle_10m_count": f"{int(monthly_roll_df['d_wins'].sum())}/{len(monthly_roll_df)}",
            "oot_test": monthly_oot_df.loc[monthly_oot_df["d_wins"], "ym"].tolist(),
            "oot_test_count": f"{int(monthly_oot_df['d_wins'].sum())}/{len(monthly_oot_df)}",
        },
        "bootstrap_95ci_oot_test": boot_oot,
        "bootstrap_95ci_10m_cycle": boot_roll,
        "sensitivity_net_k_brl_mo_policy_d": {
            "alphas": alphas,
            "conv_drops": conv_drops,
            "matrix_k_brl": sens_matrix.tolist(),
        },
    }
    out_json = OUT_DIR / "phase4_business_impact.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    make_business_figures(sweep_df, roll_policies, oot_policies, sens_matrix, alphas, conv_drops, monthly_roll_df)
    print(f"Saved complete Phase 4 results to {out_json}")


if __name__ == "__main__":
    main()
