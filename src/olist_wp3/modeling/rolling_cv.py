"""10-month production monthly retraining simulation (strict mature-label expanding window)."""

from __future__ import annotations

import lightgbm as lgb
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from olist_wp3.config import (
    ALL_CHECKOUT_FEATURES,
    ROLLING_EVAL_MONTHS,
    TRAILING_CUTOFF_WINDOW_DAYS,
    TRAIN_START,
)
from olist_wp3.metrics import evaluate_predictions
from olist_wp3.modeling.candidates import build_lr_pipeline, prepare_categorical_frame


def run_monthly_rolling_cv(
    gold: pd.DataFrame, target_col: str, lgb_n_estimators: int
) -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    """
    Simulate production monthly retraining across 10 consecutive months (2017-11 to 2018-08).
    Every month trains strictly on mature closed outcomes (delivered_ts < month_start).

    Returns (monthly metrics, eval-month predictions, seed scores). The seed frame holds the orders
    purchased in [month_start - TRAILING_CUTOFF_WINDOW_DAYS, month_start) re-scored with that
    month's model (`ym` = month of the model in force), so the trailing p90 cutoff of every order
    is computed on a score distribution produced by the same model that scores the order.
    """
    gold_ts = gold["order_purchase_timestamp"]
    gold_ym = gold_ts.dt.to_period("M").astype(str)
    h_cols = ["is_interstate", "log_haversine_km"]
    monthly_rows: list[dict] = []
    pred_chunks: list[pd.DataFrame] = []
    seed_chunks: list[pd.DataFrame] = []

    for ym in ROLLING_EVAL_MONTHS:
        m_start = pd.Timestamp(f"{ym}-01")
        tr_df = gold[(gold["order_purchase_timestamp"] >= TRAIN_START) & (gold["order_delivered_customer_date"] < m_start)]
        te_df = gold[gold_ym == ym]
        y_tr, y_te = tr_df[target_col].to_numpy(dtype=int), te_df[target_col].to_numpy(dtype=int)

        # 1. Logistic Regression (Winner)
        lr_model = build_lr_pipeline().fit(tr_df[ALL_CHECKOUT_FEATURES], y_tr)
        lr_probs = lr_model.predict_proba(te_df[ALL_CHECKOUT_FEATURES])[:, 1]

        # 2. LightGBM (Tree Challenger)
        X_tr, cmap = prepare_categorical_frame(tr_df)
        X_te, _ = prepare_categorical_frame(te_df, cmap)
        lgb_probs = lgb.LGBMClassifier(
            objective="binary", n_estimators=max(120, lgb_n_estimators), learning_rate=0.03,
            num_leaves=31, max_depth=6, min_child_samples=60, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0, random_state=42, n_jobs=-1, verbose=-1,
        ).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]

        # 3. Distance Heuristic Baseline
        h_model = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=500, random_state=42))]).fit(tr_df[h_cols], y_tr)
        h_probs = h_model.predict_proba(te_df[h_cols])[:, 1]

        # 4. Seed window for the trailing cutoff: last N days before month start, scored by THIS month's models
        seed_df = gold[(gold_ts >= m_start - pd.Timedelta(days=TRAILING_CUTOFF_WINDOW_DAYS)) & (gold_ts < m_start)]
        seed_chunks.append(pd.DataFrame({
            "order_id": seed_df["order_id"].to_numpy(),
            "order_purchase_timestamp": seed_df["order_purchase_timestamp"].to_numpy(),
            "ym": ym,
            "freight_value_brl": seed_df["freight_value_brl"].to_numpy(),
            "rolling_lr_prob": lr_model.predict_proba(seed_df[ALL_CHECKOUT_FEATURES])[:, 1],
            "heuristic_prob": h_model.predict_proba(seed_df[h_cols])[:, 1],
        }))

        ref, is_ref, is_lt = te_df["refund_amount_brl"].to_numpy(), te_df["is_refund_eligible"].to_numpy(), te_df["is_late"].to_numpy()
        lr_ev = evaluate_predictions(y_te, lr_probs, ref, is_ref, is_lt)
        lgb_ev = evaluate_predictions(y_te, lgb_probs, ref, is_ref, is_lt)
        h_ev = evaluate_predictions(y_te, h_probs, ref, is_ref, is_lt)

        monthly_rows.append({
            **lr_ev,
            "ym": ym,
            "n_train_mature": int(len(tr_df)),
            "avg_promised_days": round(float(te_df["promised_days"].mean()), 1),
            "lgb_roc_auc": lgb_ev["roc_auc"],
            "lgb_pr_auc": lgb_ev["pr_auc"],
            "lgb_brier": lgb_ev["brier_score"],
            "lgb_mean_pred_prob": lgb_ev["mean_pred_prob"],
            "lgb_top10_late_capture_pct": lgb_ev["top10_late_capture_pct"],
            "lgb_top10_refund_brl_capture_pct": lgb_ev["top10_refund_brl_capture_pct"],
            "heuristic_roc_auc": h_ev["roc_auc"],
            "heuristic_top10_late_capture_pct": h_ev["top10_late_capture_pct"],
            "heuristic_top10_refund_brl_capture_pct": h_ev["top10_refund_brl_capture_pct"],
        })
        pred_chunks.append(pd.DataFrame({
            "order_id": te_df["order_id"].to_numpy(),
            "order_purchase_timestamp": te_df["order_purchase_timestamp"].to_numpy(),
            "ym": ym,
            "is_late": is_lt,
            "is_refund_eligible": is_ref,
            "refund_amount_brl": ref,
            "freight_value_brl": te_df["freight_value_brl"].to_numpy(),
            "total_price_brl": te_df["total_price_brl"].to_numpy(),
            "review_score": te_df["review_score"].to_numpy(),
            "rolling_lr_prob": lr_probs,
            "rolling_lgb_prob": lgb_probs,
            "heuristic_prob": h_probs,
        }))

    return monthly_rows, pd.concat(pred_chunks, ignore_index=True), pd.concat(seed_chunks, ignore_index=True)
