"""Phase 3 CLI runner: 5-model benchmark, calibration, latency, and 10-month rolling CV."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from olist_wp3.config import (
    ALL_CHECKOUT_FEATURES,
    CHECKOUT_CATEGORICAL_FEATURES,
    CHECKOUT_NUMERIC_FEATURES,
    GOLD_PATH,
    OUT_DIR,
    TEST_START,
    TRAIN_START,
    VAL_START,
    ensure_utf8_stdout,
)
from olist_wp3.metrics import evaluate_predictions
from olist_wp3.modeling import (
    calibrate_winner,
    fit_and_predict_all_models,
    make_modeling_figures,
    run_monthly_rolling_cv,
)

EXPORT_META_COLS = [
    "order_id", "order_purchase_timestamp", "corridor_sk", "lead_seller_id",
    "seller_state", "customer_state", "promised_days", "actual_transit_days",
    "days_late", "is_late", "is_refund_eligible", "freight_value_brl",
    "total_price_brl", "gmv_brl", "refund_amount_brl", "review_score",
]


def _pack_split_preds(df: pd.DataFrame, split_name: str, p_late: dict, p_ref: dict, c_late: dict, c_ref: dict, prefix: str) -> pd.DataFrame:
    out = df[EXPORT_META_COLS].copy()
    out["split"] = split_name
    for k, arr in p_late.items():
        out[f"prob_late_{k}"] = arr
    for k, arr in p_ref.items():
        out[f"prob_refund_{k}"] = arr
    out["prob_late_winner_platt"] = c_late[f"{prefix}_platt"]
    out["prob_late_winner_isotonic"] = c_late[f"{prefix}_isotonic"]
    out["prob_refund_winner_platt"] = c_ref[f"{prefix}_platt"]
    out["prob_refund_winner_isotonic"] = c_ref[f"{prefix}_isotonic"]
    return out


def run_phase3() -> dict:
    ensure_utf8_stdout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gold = pd.read_parquet(GOLD_PATH)

    train_df = gold[(gold["order_purchase_timestamp"] >= TRAIN_START) & (gold["order_delivered_customer_date"] < VAL_START)].copy()
    val_df = gold[(gold["order_purchase_timestamp"] >= VAL_START) & (gold["order_purchase_timestamp"] < TEST_START)].copy()
    test_df = gold[gold["order_purchase_timestamp"] >= TEST_START].copy()
    embargo_n = int(((gold["order_purchase_timestamp"] >= TRAIN_START) & (gold["order_purchase_timestamp"] < VAL_START) & (gold["order_delivered_customer_date"] >= VAL_START)).sum())
    print(f"[Phase 3] Train={len(train_df):,} (embargoed={embargo_n:,}) | Val={len(val_df):,} | OOT Test={len(test_df):,}")

    ml_names = ["Logistic_Regression", "Random_Forest", "LightGBM", "XGBoost"]
    val_m_late, test_m_late, val_p_late, test_p_late, art_late = fit_and_predict_all_models(train_df, val_df, test_df, "is_late")
    winner_late = max(ml_names, key=lambda k: (val_m_late[k]["roc_auc"], val_m_late[k]["pr_auc"]))
    cal_m_late, cal_p_late, cal_objs_late = calibrate_winner(val_p_late[winner_late], val_df["is_late"].to_numpy(dtype=int), test_p_late[winner_late], test_df, "is_late")

    val_m_ref, test_m_ref, val_p_ref, test_p_ref, art_ref = fit_and_predict_all_models(train_df, val_df, test_df, "is_refund_eligible")
    winner_ref = max(ml_names, key=lambda k: (val_m_ref[k]["roc_auc"], val_m_ref[k]["pr_auc"]))
    cal_m_ref, cal_p_ref, cal_objs_ref = calibrate_winner(val_p_ref[winner_ref], val_df["is_refund_eligible"].to_numpy(dtype=int), test_p_ref[winner_ref], test_df, "is_refund_eligible")

    test_ym = test_df["order_purchase_timestamp"].dt.to_period("M").astype(str)
    static_monthly = []
    for ym in ["2018-06", "2018-07", "2018-08"]:
        m = (test_ym == ym).to_numpy()
        ev = evaluate_predictions(test_df.loc[m, "is_late"].to_numpy(dtype=int), cal_p_late["test_platt"][m], test_df.loc[m, "refund_amount_brl"].to_numpy(), test_df.loc[m, "is_refund_eligible"].to_numpy(), test_df.loc[m, "is_late"].to_numpy())
        ev["ym"] = ym
        static_monthly.append(ev)

    roll_late, roll_df_late, roll_seed_late = run_monthly_rolling_cv(gold, "is_late", art_late["latencies"]["LightGBM"].get("best_iteration", 200))
    roll_ref, roll_df_ref, _ = run_monthly_rolling_cv(gold, "is_refund_eligible", art_ref["latencies"]["LightGBM"].get("best_iteration", 200))

    # Persist outputs & winning model artifacts
    pd.concat([
        _pack_split_preds(val_df, "validation", val_p_late, val_p_ref, cal_p_late, cal_p_ref, "val"),
        _pack_split_preds(test_df, "oot_test", test_p_late, test_p_ref, cal_p_late, cal_p_ref, "test"),
    ], ignore_index=True).to_parquet(OUT_DIR / "test_predictions.parquet", index=False)

    roll_df_late.merge(
        roll_df_ref[["order_id", "rolling_lr_prob", "rolling_lgb_prob"]].rename(columns={"rolling_lr_prob": "rolling_lr_prob_refund", "rolling_lgb_prob": "rolling_lgb_prob_refund"}),
        on="order_id", how="left",
    ).to_parquet(OUT_DIR / "rolling_cv_predictions.parquet", index=False)
    # Seed scores (previous 30 days re-scored with each month's is_late model) for trailing p90 cutoffs
    roll_seed_late.to_parquet(OUT_DIR / "rolling_cv_seed_scores.parquet", index=False)

    joblib.dump({
        "winner_late_name": winner_late,
        "winner_late_model": art_late["models"][winner_late],
        "winner_late_calibrators": cal_objs_late,
        "challenger_lgb_late": art_late["models"]["LightGBM"][0],
        "winner_ref_name": winner_ref,
        "winner_ref_model": art_ref["models"][winner_ref],
        "winner_ref_calibrators": cal_objs_ref,
        "challenger_lgb_ref": art_ref["models"]["LightGBM"][0],
        "cat_map": art_late["cat_map"],
        "numeric_features": CHECKOUT_NUMERIC_FEATURES,
        "categorical_features": CHECKOUT_CATEGORICAL_FEATURES,
        "all_features": ALL_CHECKOUT_FEATURES,
        "split_dates": {"train_start": str(TRAIN_START.date()), "val_start": str(VAL_START.date()), "test_start": str(TEST_START.date())},
    }, OUT_DIR / "best_model_artifacts.joblib")

    roll_summary = {
        "mean_monthly_lr_roc_auc": round(float(np.mean([r["roc_auc"] for r in roll_late])), 4),
        "std_monthly_lr_roc_auc": round(float(np.std([r["roc_auc"] for r in roll_late])), 4),
        "mean_monthly_lgb_roc_auc": round(float(np.mean([r["lgb_roc_auc"] for r in roll_late])), 4),
        "mean_monthly_heuristic_roc_auc": round(float(np.mean([r["heuristic_roc_auc"] for r in roll_late])), 4),
        "mean_monthly_lr_top10_late_capture_pct": round(float(np.mean([r["top10_late_capture_pct"] for r in roll_late])), 2),
        "mean_monthly_lr_top10_refund_brl_capture_pct": round(float(np.mean([r["top10_refund_brl_capture_pct"] for r in roll_late])), 2),
    }
    results = {
        "protocol": {
            "n_features_total": len(ALL_CHECKOUT_FEATURES), "n_numeric": len(CHECKOUT_NUMERIC_FEATURES), "n_categorical": len(CHECKOUT_CATEGORICAL_FEATURES),
            "train_start": str(TRAIN_START.date()), "val_start": str(VAL_START.date()), "test_start": str(TEST_START.date()),
            "train_mature_rows": int(len(train_df)), "embargoed_in_transit_rows_excluded_from_train": embargo_n,
            "val_rows": int(len(val_df)), "oot_test_rows": int(len(test_df)),
            "train_late_rate": round(float(train_df["is_late"].mean()), 5),
            "val_late_rate": round(float(val_df["is_late"].mean()), 5),
            "oot_test_late_rate": round(float(test_df["is_late"].mean()), 5),
        },
        "target_is_late": {
            "winner_on_validation": winner_late, "val_metrics": val_m_late, "test_metrics": test_m_late,
            "calibration_oot_test": cal_m_late, "latencies_ms": art_late["latencies"], "static_winner_monthly_oot_test": static_monthly,
        },
        "target_is_refund_eligible": {
            "winner_on_validation": winner_ref, "val_metrics": val_m_ref, "test_metrics": test_m_ref,
            "calibration_oot_test": cal_m_ref, "latencies_ms": art_ref["latencies"],
        },
        "monthly_rolling_cv_10m": {
            "summary_is_late": roll_summary, "by_month_is_late": roll_late, "by_month_is_refund_eligible": roll_ref,
        },
    }
    (OUT_DIR / "phase3_model_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    make_modeling_figures(results, test_df, test_p_late, cal_p_late, roll_late, static_monthly, winner_late)
    print(f"  -> Winner: {winner_late} | OOT AUC={test_m_late[winner_late]['roc_auc']:.4f} | Platt ECE={cal_m_late['platt_sigmoid']['ece']:.5f} | 10m Avg AUC={roll_summary['mean_monthly_lr_roc_auc']:.4f}")
    return results


if __name__ == "__main__":
    run_phase3()
