"""Candidate model training, production serving latency benchmark, and probability calibration."""

from __future__ import annotations

import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from olist_wp3.config import (
    ALL_CHECKOUT_FEATURES,
    CHECKOUT_CATEGORICAL_FEATURES,
    CHECKOUT_NUMERIC_FEATURES,
)
from olist_wp3.metrics import evaluate_predictions

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")


def prepare_categorical_frame(
    df: pd.DataFrame, categories_map: dict[str, list[str]] | None = None
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Build DataFrame with consistent pandas Categorical dtypes and safe __OTHER__ fallback."""
    X = df[ALL_CHECKOUT_FEATURES].copy()
    if categories_map is None:
        categories_map = {}
        for col in CHECKOUT_CATEGORICAL_FEATURES:
            cats = sorted(X[col].astype(str).unique().tolist()) + ["__OTHER__"]
            categories_map[col] = cats
            X[col] = pd.Categorical(X[col].astype(str), categories=cats)
    else:
        for col in CHECKOUT_CATEGORICAL_FEATURES:
            valid = set(categories_map[col])
            s = X[col].astype(str)
            X[col] = pd.Categorical(s.where(s.isin(valid), "__OTHER__"), categories=categories_map[col])
    return X, categories_map


def build_lr_pipeline() -> Pipeline:
    """Standardized L2-regularized Logistic Regression over all 81 checkout features."""
    pre = ColumnTransformer([
        ("num", StandardScaler(), CHECKOUT_NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=25), CHECKOUT_CATEGORICAL_FEATURES),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=0.1, max_iter=1000, random_state=42))])


def _bench_latency(predict_fn, payload, n_iter: int = 400) -> dict:
    for _ in range(30):
        predict_fn(payload)
    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        predict_fn(payload)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(arr.mean()), 3),
    }


def fit_and_predict_all_models(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str
) -> tuple[dict, dict, dict, dict, dict]:
    """Train 5 candidate models on Train, score Val & OOT Test, and benchmark single-order latency."""
    y_tr = train_df[target_col].to_numpy(dtype=int)
    y_va = val_df[target_col].to_numpy(dtype=int)
    y_te = test_df[target_col].to_numpy(dtype=int)

    val_preds, test_preds, fitted_models, latencies = {}, {}, {}, {}

    # 0. Heuristic Distance Baseline (WP1/WP2 fallback rule)
    h_cols = ["is_interstate", "log_haversine_km"]
    m0 = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=500, random_state=42))])
    m0.fit(train_df[h_cols], y_tr)
    val_preds["Heuristic_Distance"] = m0.predict_proba(val_df[h_cols])[:, 1]
    test_preds["Heuristic_Distance"] = m0.predict_proba(test_df[h_cols])[:, 1]
    fitted_models["Heuristic_Distance"] = m0
    w0, b0 = m0.named_steps["lr"].coef_[0].astype(np.float64), float(m0.named_steps["lr"].intercept_[0])
    x0 = m0.named_steps["scaler"].transform(test_df[h_cols].iloc[[0]])[0]
    latencies["Heuristic_Distance"] = _bench_latency(lambda x: 1.0 / (1.0 + np.exp(-(float(np.dot(w0, x)) + b0))), x0)

    # 1. Regularized Logistic Regression (L2)
    m1 = build_lr_pipeline().fit(train_df[ALL_CHECKOUT_FEATURES], y_tr)
    val_preds["Logistic_Regression"] = m1.predict_proba(val_df[ALL_CHECKOUT_FEATURES])[:, 1]
    test_preds["Logistic_Regression"] = m1.predict_proba(test_df[ALL_CHECKOUT_FEATURES])[:, 1]
    fitted_models["Logistic_Regression"] = m1
    x1_enc = m1.named_steps["pre"].transform(test_df[ALL_CHECKOUT_FEATURES].iloc[[0]])
    x1_vec = x1_enc.toarray()[0] if hasattr(x1_enc, "toarray") else np.asarray(x1_enc)[0]
    w1, b1 = m1.named_steps["clf"].coef_[0].astype(np.float64), float(m1.named_steps["clf"].intercept_[0])
    lat_lr = _bench_latency(lambda x: 1.0 / (1.0 + np.exp(-(float(np.dot(w1, x)) + b1))), x1_vec)
    lat_lr["sklearn_df_p95_ms"] = _bench_latency(lambda x: m1.predict_proba(x)[:, 1], test_df[ALL_CHECKOUT_FEATURES].iloc[[0]], 100)["p95_ms"]
    latencies["Logistic_Regression"] = lat_lr

    # 2. Random Forest
    pre_rf = ColumnTransformer([
        ("num", "passthrough", CHECKOUT_NUMERIC_FEATURES),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CHECKOUT_CATEGORICAL_FEATURES),
    ])
    m2 = Pipeline([
        ("pre", pre_rf),
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=30, max_features="sqrt", n_jobs=-1, random_state=42)),
    ]).fit(train_df[ALL_CHECKOUT_FEATURES], y_tr)
    val_preds["Random_Forest"] = m2.predict_proba(val_df[ALL_CHECKOUT_FEATURES])[:, 1]
    test_preds["Random_Forest"] = m2.predict_proba(test_df[ALL_CHECKOUT_FEATURES])[:, 1]
    fitted_models["Random_Forest"] = m2
    rf_clf = m2.named_steps["clf"]
    rf_clf.n_jobs = 1
    latencies["Random_Forest"] = _bench_latency(lambda x: rf_clf.predict_proba(x)[:, 1], m2.named_steps["pre"].transform(test_df[ALL_CHECKOUT_FEATURES].iloc[[0]]), 100)
    rf_clf.n_jobs = -1

    # Shared categorical frames for GBDTs
    X_tr, cat_map = prepare_categorical_frame(train_df)
    X_va, _ = prepare_categorical_frame(val_df, cat_map)
    X_te, _ = prepare_categorical_frame(test_df, cat_map)
    row0_cat = X_te.iloc[[0]]

    # 3. LightGBM
    m3 = lgb.LGBMClassifier(
        objective="binary", n_estimators=1500, learning_rate=0.03, num_leaves=31, max_depth=6,
        min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        reg_alpha=1.0, reg_lambda=5.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    m3.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
    val_preds["LightGBM"] = m3.predict_proba(X_va)[:, 1]
    test_preds["LightGBM"] = m3.predict_proba(X_te)[:, 1]
    fitted_models["LightGBM"] = (m3, cat_map)
    row0_np = np.array([[row0_cat[c].cat.codes.iloc[0] if c in CHECKOUT_CATEGORICAL_FEATURES else row0_cat[c].iloc[0] for c in ALL_CHECKOUT_FEATURES]], dtype=np.float32)
    lat_lgb = _bench_latency(lambda x: m3.booster_.predict(x, num_threads=1), row0_np)
    lat_lgb["best_iteration"] = int(m3.best_iteration_)
    latencies["LightGBM"] = lat_lgb

    # 4. XGBoost
    m4 = xgb.XGBClassifier(
        objective="binary:logistic", eval_metric="auc", n_estimators=1500, learning_rate=0.03,
        max_depth=5, min_child_weight=50, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=1.0, reg_lambda=5.0, tree_method="hist", enable_categorical=True,
        max_cat_to_onehot=8, early_stopping_rounds=50, random_state=42, n_jobs=-1,
    )
    m4.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    val_preds["XGBoost"] = m4.predict_proba(X_va)[:, 1]
    test_preds["XGBoost"] = m4.predict_proba(X_te)[:, 1]
    fitted_models["XGBoost"] = (m4, cat_map)
    m4.get_booster().set_param({"nthread": 1})
    lat_xgb = _bench_latency(lambda x: m4.get_booster().predict(x), xgb.DMatrix(row0_cat, enable_categorical=True))
    lat_xgb["best_iteration"] = int(m4.best_iteration)
    latencies["XGBoost"] = lat_xgb

    m_val = {
        k: evaluate_predictions(y_va, val_preds[k], val_df["refund_amount_brl"].to_numpy(), val_df["is_refund_eligible"].to_numpy(), val_df["is_late"].to_numpy())
        for k in val_preds
    }
    m_test = {
        k: evaluate_predictions(y_te, test_preds[k], test_df["refund_amount_brl"].to_numpy(), test_df["is_refund_eligible"].to_numpy(), test_df["is_late"].to_numpy())
        for k in test_preds
    }
    return m_val, m_test, val_preds, test_preds, {"models": fitted_models, "latencies": latencies, "cat_map": cat_map}


def calibrate_winner(
    val_probs: np.ndarray, y_val: np.ndarray, test_probs: np.ndarray, test_df: pd.DataFrame, target_col: str
) -> tuple[dict, dict, dict]:
    """Fit Platt (Sigmoid on log-odds) and Isotonic calibrators strictly on Validation."""
    eps = 1e-6
    va_l = np.log(np.clip(val_probs, eps, 1 - eps) / (1 - np.clip(val_probs, eps, 1 - eps))).reshape(-1, 1)
    te_l = np.log(np.clip(test_probs, eps, 1 - eps) / (1 - np.clip(test_probs, eps, 1 - eps))).reshape(-1, 1)

    platt = LogisticRegression(C=1e6, max_iter=500).fit(va_l, y_val)
    iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip").fit(val_probs, y_val)

    va_platt, te_platt = platt.predict_proba(va_l)[:, 1], platt.predict_proba(te_l)[:, 1]
    va_iso, te_iso = iso.predict(val_probs), iso.predict(test_probs)

    y_te = test_df[target_col].to_numpy(dtype=int)
    ref, is_ref, is_lt = test_df["refund_amount_brl"].to_numpy(), test_df["is_refund_eligible"].to_numpy(), test_df["is_late"].to_numpy()
    cal_m = {
        "uncalibrated": evaluate_predictions(y_te, test_probs, ref, is_ref, is_lt),
        "platt_sigmoid": evaluate_predictions(y_te, te_platt, ref, is_ref, is_lt),
        "isotonic": evaluate_predictions(y_te, te_iso, ref, is_ref, is_lt),
    }
    return cal_m, {"val_platt": va_platt, "val_isotonic": va_iso, "test_platt": te_platt, "test_isotonic": te_iso}, {"platt": platt, "isotonic": iso}
