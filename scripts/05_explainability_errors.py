"""Phase 5 runner: 12-signal SHAP explainability, local cases, error audit & PSI drift."""

from __future__ import annotations

import json
import warnings

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score

from olist_wp3.config import FIG_DIR, GOLD_PATH, OUT_DIR, ensure_utf8_stdout
from olist_wp3.explainability import (
    audit_subgroups_and_fn,
    compute_monthly_psi,
    extract_order_cases,
    make_explainability_figures,
    run_grouped_shap_comparison,
)

warnings.filterwarnings("ignore", category=UserWarning)


def main() -> None:
    ensure_utf8_stdout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading Gold PIT dataset, Phase 3 predictions, and model artifacts ...")
    gold = pd.read_parquet(GOLD_PATH)
    preds = pd.read_parquet(OUT_DIR / "test_predictions.parquet")
    roll = pd.read_parquet(OUT_DIR / "rolling_cv_predictions.parquet")
    art = joblib.load(OUT_DIR / "best_model_artifacts.joblib")

    lr_model, lgb_model = art["winner_late_model"], art["challenger_lgb_late"]
    num_feats, cat_feats, all_feats, cat_map = (
        art["numeric_features"], art["categorical_features"], art["all_features"], art["cat_map"]
    )

    train_df = gold[
        (gold["order_purchase_timestamp"] >= art["split_dates"]["train_start"])
        & (gold["order_delivered_customer_date"] < art["split_dates"]["val_start"])
    ].copy().reset_index(drop=True)
    oot_df = gold[gold["order_purchase_timestamp"] >= art["split_dates"]["test_start"]].copy().reset_index(drop=True)
    oot_preds = preds[preds["split"] == "oot_test"].reset_index(drop=True)
    assert (oot_df["order_id"].to_numpy() == oot_preds["order_id"].to_numpy()).all()
    oot_df["pred_prob_raw"] = oot_preds["prob_late_Logistic_Regression"].to_numpy()
    oot_df["pred_prob_platt"] = oot_preds["prob_late_winner_platt"].to_numpy()
    oot_df["ev_score"] = oot_df["pred_prob_platt"] * oot_df["freight_value_brl"]

    print("[2/5] Computing exact 12-signal collinear-free SHAP (Winner LR & Challenger LightGBM) ...")
    phi_lr_sig, base_lr, sig_names, signal_rows, spearman_sig, p_sp = run_grouped_shap_comparison(
        lr_model, lgb_model, train_df, oot_df, num_feats, cat_feats, cat_map
    )
    print(f"  12-Signal Rank Agreement (LR vs LightGBM): Spearman rho = {spearman_sig:.3f} (p = {p_sp:.4f})")
    for r in signal_rows[:6]:
        print(f"    {r['signal']:42s} | LR={r['lr_share_pct']:5.1f}% | LGB={r['lgb_share_pct']:5.1f}%")

    print("\n[3/5] Extracting 3 representative OOT Test order waterfalls (TP, TN, FN) ...")
    cases = extract_order_cases(oot_df, phi_lr_sig, base_lr, sig_names)

    print("\n[4/5] Running subgroup & failure-mode audit on Untouched OOT Test ...")
    subgroups, fn_audit = audit_subgroups_and_fn(oot_df)

    print("[5/5] Computing monthly PSI drift signals & rendering polished figures ...")
    psi_rows = compute_monthly_psi(gold, train_df, roll, lr_model, all_feats)
    overall_oot_auc = float(roc_auc_score(oot_df["is_late"].to_numpy(dtype=int), oot_df["pred_prob_platt"].to_numpy()))
    p3 = json.loads((OUT_DIR / "phase3_model_comparison.json").read_text(encoding="utf-8"))
    lr_p95 = float(p3["target_is_late"]["latencies_ms"]["Logistic_Regression"]["p95_ms"])
    lgb_p95 = float(p3["target_is_late"]["latencies_ms"]["LightGBM"]["p95_ms"])
    make_explainability_figures(signal_rows, spearman_sig, subgroups, cases, pd.DataFrame(psi_rows), overall_oot_auc)

    summary = {
        "global_explainability": {
            "model_explained": "Logistic_Regression (12 Collinear-Free Additive Grouped Signals)",
            "challenger_crosscheck": "LightGBM Grouped TreeSHAP (5,000 OOT sample)",
            "spearman_signal_rank_agreement_lr_vs_lgb": round(spearman_sig, 4),
            "operational_signals_12": signal_rows,
        },
        "local_order_cases_oot_test": cases,
        "subgroup_generalization_oot_test": subgroups,
        "false_negative_error_audit": fn_audit,
        "mlops_psi_drift_monitoring": psi_rows,
        "recommendation": {
            "verdict": "DEPLOY (PHASED SHADOW -> CONTROLLED A/B PILOT -> PRODUCTION)",
            "conditions": [
                f"Deploy Regularized Logistic Regression ({lr_p95:.3f} ms p95) using Expected-Value ranking (P(late) x freight_value) within a rolling 10% Playbook A capacity cap.",
                "Run 2-week Shadow Mode verifying Redis parity (<1% fallback) followed by a 4-week randomized A/B pilot in WP4 to measure true checkout conversion elasticity (H4) and Playbook A resolution rate (alpha).",
                "Enforce monthly mature-label retraining plus WP2's automated PSI > 0.20 drift alert to pause/recalibrate automatically during promise-policy changes (like June-August 2018) or carrier shocks.",
                f"Re-evaluate LightGBM challenger ({lgb_p95:.3f} ms p95) once WP2 non-linear external feeds (Correios SRO carrier ID, INMET weather alerts, live OSRM routing) enter production.",
            ],
        },
    }
    out_json = OUT_DIR / "phase5_explainability_and_mlops.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved complete Phase 5 results to {out_json}")


if __name__ == "__main__":
    main()
