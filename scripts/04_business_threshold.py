"""Phase 4 runner: business cost matrix, policy benchmarks, bootstrap CIs & sensitivity."""

from __future__ import annotations

import json

import pandas as pd

from olist_wp3.business import (
    bootstrap_ci,
    build_monthly_resilience,
    build_threshold_sweep,
    compute_sensitivity_matrix,
    evaluate_four_policies,
    make_business_figures,
    tune_static_threshold_on_val,
)
from olist_wp3.config import (
    AWS_PLATFORM_COST_BRL_MO,
    BASE_ALPHA,
    BASE_CONV_DROP,
    FIG_DIR,
    NEG_REVIEW_DELTA,
    OLIST_TAKE_RATE,
    OPS_ALERT_COST_BRL,
    OUT_DIR,
    PROD_ORDERS_PER_MONTH,
    ensure_utf8_stdout,
)


def main() -> None:
    ensure_utf8_stdout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading Phase 3 out-of-sample predictions ...")
    pred_df = pd.read_parquet(OUT_DIR / "test_predictions.parquet")
    roll_df = pd.read_parquet(OUT_DIR / "rolling_cv_predictions.parquet")

    val_df = pred_df[pred_df["split"] == "validation"].copy().reset_index(drop=True)
    oot_df = pred_df[pred_df["split"] == "oot_test"].copy().reset_index(drop=True)
    val_df["ev_score"] = val_df["prob_late_winner_platt"] * val_df["freight_value_brl"]
    oot_df["ev_score"] = oot_df["prob_late_winner_platt"] * oot_df["freight_value_brl"]
    roll_df["ev_score"] = roll_df["rolling_lr_prob"] * roll_df["freight_value_brl"]

    print("[2/5] Tuning static probability threshold on Validation (Apr-May 2018) ...")
    t_static, val_static_res = tune_static_threshold_on_val(val_df, "prob_late_winner_platt")
    print(
        f"  Optimal static threshold on Val: t* = {t_static:.4f} "
        f"(flags {val_static_res['flag_rate_pct']:.1f}%, Net R$ {val_static_res['net_cash_saved_brl']:,.0f})"
    )

    print("\n[3/5] Evaluating 4 operational policies on OOT Test & 10-Month Production Cycle ...")
    oot_policies = evaluate_four_policies(
        oot_df, "prob_late_Heuristic_Distance", "prob_late_winner_platt", "ev_score", t_static
    )
    roll_policies = evaluate_four_policies(
        roll_df, "heuristic_prob", "rolling_lr_prob", "ev_score", t_static
    )

    for label, pdict in [
        ("UNTOUCHED OOT TEST (Jun-Aug 18)", oot_policies),
        ("10-MONTH PRODUCTION CYCLE (Nov 17 - Aug 18)", roll_policies),
    ]:
        print(f"\n  --- {label} ---")
        for k, v in pdict.items():
            pm = v["prod_150k_mo"]
            print(
                f"  {k:34s} | Flag={v['flag_rate_pct']:4.1f}% | LateCap={v['recall_late_pct']:5.1f}% "
                f"RefR$Cap={v['captured_refund_brl_pct']:5.1f}% | Net150k/mo(after AWS)=R$ {pm['net_cash_after_aws_brl']:7,.0f} "
                f"| Avoided1-2★/mo={pm['avoided_neg_reviews_per_month']:5,.0f} | BE ConvDrop={v['breakeven_conv_drop_pct']:5.1f}%"
            )

    sweep_df = build_threshold_sweep(roll_df)
    monthly_econ_df = build_monthly_resilience(roll_df, t_static)

    print("\n[4/5] Computing 1,000x bootstrap 95% CIs and break-even sensitivity matrix ...")
    alphas = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
    conv_drops = [0.000, 0.015, 0.030, 0.050, 0.080, 0.120, 0.160, 0.200]
    sens_matrix = compute_sensitivity_matrix(roll_df, alphas, conv_drops)

    boot_oot = bootstrap_ci(oot_df, "prob_late_winner_platt", "ev_score", frac=0.10, n_boot=1000)
    boot_roll = bootstrap_ci(roll_df, "rolling_lr_prob", "ev_score", frac=0.10, n_boot=1000)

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
        },
        "oot_test_policies_jun_aug_2018": oot_policies,
        "production_cycle_10m_policies": roll_policies,
        "threshold_sweep_10m": sweep_df.to_dict(orient="records"),
        "monthly_resilience_10m": monthly_econ_df.to_dict(orient="records"),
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

    make_business_figures(sweep_df, roll_policies, oot_policies, sens_matrix, alphas, conv_drops, monthly_econ_df)
    print(f"Saved complete Phase 4 results to {out_json}")


if __name__ == "__main__":
    main()
