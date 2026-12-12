"""Exact additive grouped Linear SHAP, LightGBM TreeSHAP cross-check, error audit, and PSI drift."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.metrics import roc_auc_score

from olist_wp3.config import ROLLING_EVAL_MONTHS, SIGNAL_GROUPS
from olist_wp3.metrics import compute_psi
from olist_wp3.modeling import prepare_categorical_frame


@dataclass(frozen=True)
class LinearShapReference:
    """Training-set reference of the winning LR pipeline, enough to explain any encoded order.

    Attributes:
        mean_encoded: Mean of the encoded training matrix (the SHAP baseline point).
        weights: LR coefficients over the encoded columns.
        intercept: LR intercept.
        n_num: Number of numeric features (one encoded column each, in order).
        cat_slices: Encoded column range [start, stop) of each categorical feature.
        feat_names: Original feature names (numeric first, then categorical).
    """

    mean_encoded: np.ndarray
    weights: np.ndarray
    intercept: float
    n_num: int
    cat_slices: tuple[tuple[int, int], ...]
    feat_names: tuple[str, ...]

    @property
    def base_value(self) -> float:
        """Expected log-odds over the training set."""
        return float(self.intercept + np.dot(self.weights, self.mean_encoded))


def linear_shap_reference(
    lr_pipeline, train_df: pd.DataFrame, num_feats: list[str], cat_feats: list[str]
) -> LinearShapReference:
    """Build the Linear SHAP reference of `lr_pipeline` from its training set.

    Args:
        lr_pipeline: Fitted `build_lr_pipeline()` with steps "pre" and "clf".
        train_df: Training orders.
        num_feats: Numeric checkout features.
        cat_feats: Categorical checkout features.

    Returns:
        The reference; computing it once lets single orders be explained without re-encoding train.
    """
    pre = lr_pipeline.named_steps["pre"]
    clf = lr_pipeline.named_steps["clf"]
    all_feats = num_feats + cat_feats
    Z_tr = pre.transform(train_df[all_feats])
    mean_tr = np.asarray(Z_tr.mean(axis=0)).ravel() if hasattr(Z_tr, "toarray") else Z_tr.mean(axis=0)

    ohe = pre.named_transformers_["cat"]
    slices = []
    col_cursor = len(num_feats)
    for idx_c, cats_out in enumerate(ohe.categories_):
        if hasattr(ohe, "infrequent_categories_") and ohe.infrequent_categories_[idx_c] is not None:
            n_cols_c = (len(cats_out) - len(ohe.infrequent_categories_[idx_c])) + 1
        else:
            n_cols_c = len(cats_out)
        slices.append((col_cursor, col_cursor + n_cols_c))
        col_cursor += n_cols_c
    assert col_cursor == len(clf.coef_[0])

    return LinearShapReference(
        mean_encoded=mean_tr,
        weights=clf.coef_[0],
        intercept=float(clf.intercept_[0]),
        n_num=len(num_feats),
        cat_slices=tuple(slices),
        feat_names=tuple(all_feats),
    )


def linear_shap_from_encoded(Z_dense: np.ndarray, ref: LinearShapReference) -> np.ndarray:
    """Exact Linear SHAP per original feature for already-encoded orders.

    Args:
        Z_dense: Dense encoded rows, shape (n, n_encoded_columns).
        ref: Reference from `linear_shap_reference`.

    Returns:
        Array (n, n_features) of log-odds contributions; each row sums to logit - base_value.
    """
    phi_raw = (np.atleast_2d(Z_dense) - ref.mean_encoded) * ref.weights
    phi_feat = np.zeros((phi_raw.shape[0], len(ref.feat_names)), dtype=np.float64)
    phi_feat[:, : ref.n_num] = phi_raw[:, : ref.n_num]
    for idx_c, (start, stop) in enumerate(ref.cat_slices):
        phi_feat[:, ref.n_num + idx_c] = phi_raw[:, start:stop].sum(axis=1)
    return phi_feat


def exact_linear_shap_by_feature(
    lr_pipeline,
    train_df: pd.DataFrame,
    target_df: pd.DataFrame,
    num_feats: list[str],
    cat_feats: list[str],
) -> tuple[np.ndarray, float, list[str]]:
    """Exact additive Linear SHAP per original checkout feature (zero approximation)."""
    ref = linear_shap_reference(lr_pipeline, train_df, num_feats, cat_feats)
    Z_te = lr_pipeline.named_steps["pre"].transform(target_df[list(ref.feat_names)])
    Z_te_dense = Z_te.toarray() if hasattr(Z_te, "toarray") else np.asarray(Z_te)
    phi_feat = linear_shap_from_encoded(Z_te_dense, ref)

    logits_check = lr_pipeline.named_steps["clf"].decision_function(Z_te)
    max_err = float(np.max(np.abs((ref.base_value + phi_feat.sum(axis=1)) - logits_check)))
    assert max_err < 1e-9, f"Linear SHAP additivity error: {max_err}"
    return phi_feat, ref.base_value, list(ref.feat_names)


def aggregate_to_operational_signals(
    phi_matrix: np.ndarray, feat_names: list[str]
) -> tuple[np.ndarray, list[str], list[str]]:
    """Sum feature SHAP columns into the 12 exact mutually exclusive Operational Risk Signals."""
    name_to_idx = {f: i for i, f in enumerate(feat_names)}
    covered: set[str] = set()
    sig_names, sig_pillars = [], []
    phi_sig = np.zeros((phi_matrix.shape[0], len(SIGNAL_GROUPS)), dtype=np.float64)

    for g_idx, (sig_name, pillar, cols) in enumerate(SIGNAL_GROUPS):
        idxs = [name_to_idx[c] for c in cols]
        phi_sig[:, g_idx] = phi_matrix[:, idxs].sum(axis=1)
        sig_names.append(sig_name)
        sig_pillars.append(pillar)
        covered.update(cols)

    assert covered == set(feat_names), f"Partition mismatch: missing={set(feat_names) - covered}"
    return phi_sig, sig_names, sig_pillars


def run_grouped_shap_comparison(
    lr_model,
    lgb_model,
    train_df: pd.DataFrame,
    oot_df: pd.DataFrame,
    num_feats: list[str],
    cat_feats: list[str],
    cat_map: dict[str, list[str]],
) -> tuple[np.ndarray, float, list[str], list[dict], float, float]:
    """Compute exact 12-signal SHAP for Winner LR and cross-check against Challenger LightGBM."""
    phi_lr_feat, base_lr, feat_names = exact_linear_shap_by_feature(
        lr_model, train_df, oot_df, num_feats, cat_feats
    )
    phi_lr_sig, sig_names, sig_pillars = aggregate_to_operational_signals(phi_lr_feat, feat_names)

    rng = np.random.default_rng(42)
    s_idx = rng.choice(len(oot_df), size=min(5000, len(oot_df)), replace=False)
    X_oot_lgb, _ = prepare_categorical_frame(oot_df.iloc[s_idx], cat_map)
    sv_lgb = shap.TreeExplainer(lgb_model).shap_values(X_oot_lgb)
    if isinstance(sv_lgb, list):
        sv_lgb = sv_lgb[1] if len(sv_lgb) > 1 else sv_lgb[0]
    elif sv_lgb.ndim == 3:
        sv_lgb = sv_lgb[:, :, 1]
    phi_lgb_sig, _, _ = aggregate_to_operational_signals(sv_lgb, feat_names)

    lr_mean_abs = np.abs(phi_lr_sig).mean(axis=0)
    lgb_mean_abs = np.abs(phi_lgb_sig).mean(axis=0)
    lr_share = lr_mean_abs / lr_mean_abs.sum() * 100.0
    lgb_share = lgb_mean_abs / lgb_mean_abs.sum() * 100.0
    spearman_sig, p_sp = stats.spearmanr(lr_mean_abs, lgb_mean_abs)

    signal_rows = sorted(
        [
            {
                "signal": sig_names[i],
                "pillar": sig_pillars[i],
                "lr_mean_abs_shap": round(float(lr_mean_abs[i]), 4),
                "lr_share_pct": round(float(lr_share[i]), 2),
                "lgb_mean_abs_shap": round(float(lgb_mean_abs[i]), 4),
                "lgb_share_pct": round(float(lgb_share[i]), 2),
            }
            for i in range(len(sig_names))
        ],
        key=lambda x: x["lr_share_pct"],
        reverse=True,
    )
    return phi_lr_sig, base_lr, sig_names, signal_rows, float(spearman_sig), float(p_sp)


def summarize_order_context(row: pd.Series, sig_name: str) -> str:
    """Short human-readable operational value label for local waterfall bars."""
    if sig_name == "Promise Window & Corridor Slack":
        return f"Prom={int(row['promised_days'])}d (Slack={row['promise_slack_vs_p90']:+.1f}d vs p90)"
    if sig_name == "Corridor & State Delay History (30-90d)":
        return f"Corr90d={row['corridor_late_rate_90d_shrunk']*100:.1f}%, p50={row['corridor_transit_p50_90d']:.0f}d"
    if sig_name == "Origin-Destination Route & States":
        return f"Route {row['corridor_sk']} ({'Interstate' if row['is_interstate'] else 'Local'})"
    if sig_name == "Shipment Distance (Haversine km)":
        return f"{row['haversine_km']:.0f} km"
    if sig_name == "Seller Delay History (30-90d)":
        return f"Seller90d={row['seller_late_rate_90d_shrunk']*100:.1f}% late"
    if sig_name == "Seller Dispatch Lag & Handling SLA":
        return f"LateHandoff={row['seller_late_handoff_rate_60d']*100:.1f}%"
    if sig_name == "Seller Live Backlog & Volume Surge":
        return f"Backlog={int(row['seller_open_backlog_14d'])}, 90d n={int(row['seller_n_90d'])}"
    if sig_name == "Parcel Weight, Volume & Freight":
        return f"Wt={row['total_weight_g']/1000:.1f}kg, Freight=R${row['freight_value_brl']:.0f}"
    if sig_name == "Basket Composition & Product Category":
        return f"{row['lead_product_category'][:18]}, R${row['total_price_brl']:.0f}"
    if sig_name == "Calendar Seasonality & BR Holidays":
        return f"{str(row['order_purchase_timestamp'])[:10]} (Hol={int(row['n_br_holidays_in_promise'])})"
    if sig_name == "Platform 30d Delay Climate":
        return f"Global30d={row['global_late_rate_30d']*100:.1f}%"
    return f"{row['primary_payment_type']} ({int(row['payment_installments_max'])}x)"


def extract_order_cases(
    oot_df: pd.DataFrame, phi_lr_sig: np.ndarray, base_lr: float, sig_names: list[str]
) -> dict:
    """Extract 3 representative OOT Test order explanations (TP Playbook A, TN Playbook B, FN Error)."""
    def _explain(row_idx: int) -> dict:
        row = oot_df.iloc[row_idx]
        phis = phi_lr_sig[row_idx]
        order = np.argsort(-np.abs(phis))
        contribs = [
            {
                "signal": sig_names[j],
                "context": summarize_order_context(row, sig_names[j]),
                "shap_log_odds": round(float(phis[j]), 4),
            }
            for j in order[:8]
        ]
        return {
            "order_id": str(row["order_id"]),
            "purchase_date": str(row["order_purchase_timestamp"])[:10],
            "corridor_sk": str(row["corridor_sk"]),
            "category": str(row["lead_product_category"]),
            "freight_value_brl": round(float(row["freight_value_brl"]), 2),
            "total_price_brl": round(float(row["total_price_brl"]), 2),
            "promised_days": int(row["promised_days"]),
            "actual_transit_days": round(float(row["actual_transit_days"]), 1),
            "days_late": int(row["days_late"]),
            "review_score": float(row["review_score"]) if pd.notna(row["review_score"]) else None,
            "pred_prob_raw": round(float(row["pred_prob_raw"]), 4),
            "pred_prob_platt": round(float(row["pred_prob_platt"]), 4),
            "base_log_odds": round(base_lr, 4),
            "top_signal_contributors": contribs,
        }

    tp_cands = oot_df[
        (oot_df["is_refund_eligible"] == 1)
        & (oot_df["pred_prob_platt"] >= 0.12)
        & (oot_df["freight_value_brl"] >= 30.0)
        & (oot_df["review_score"] <= 2)
    ].sort_values("ev_score", ascending=False)
    tn_cands = oot_df[
        (oot_df["is_late"] == 0)
        & (oot_df["pred_prob_platt"] <= 0.012)
        & (oot_df["review_score"] == 5)
        & (oot_df["seller_is_cold_start"] == 0)
    ].sort_values("pred_prob_platt", ascending=True)
    fn_cands = oot_df[
        (oot_df["days_late"] >= 6)
        & (oot_df["pred_prob_platt"] <= 0.025)
        & (oot_df["review_score"] == 1)
    ].sort_values("days_late", ascending=False)

    return {
        "true_positive_playbook_a": _explain(int(tp_cands.index[0])),
        "true_negative_playbook_b": _explain(int(tn_cands.index[len(tn_cands) // 4])),
        "false_negative_error_analysis": _explain(int(fn_cands.index[0])),
    }


def audit_subgroups_and_fn(oot_df: pd.DataFrame) -> tuple[dict, dict]:
    """Audit generalization across cold-start sellers, sparse corridors, geography, freight, and FNs."""
    def _eval_sub(sub: pd.DataFrame) -> dict:
        n = len(sub)
        y = sub["is_late"].to_numpy(dtype=int)
        p = sub["pred_prob_platt"].to_numpy()
        ev = sub["ev_score"].to_numpy()
        ref = sub["refund_amount_brl"].to_numpy()
        k10 = max(1, int(round(0.10 * n)))
        t10_p, t10_ev = np.argsort(-p)[:k10], np.argsort(-ev)[:k10]
        return {
            "n_orders": int(n),
            "late_rate_pct": round(float(y.mean() * 100), 2),
            "refund_rate_pct": round(float(sub["is_refund_eligible"].mean() * 100), 2),
            "roc_auc": round(float(roc_auc_score(y, p)), 4) if 0 < y.sum() < n else None,
            "top10_late_capture_pct": round(float(y[t10_p].sum() / max(y.sum(), 1) * 100), 1),
            "top10_refund_brl_pct": round(float(ref[t10_p].sum() / max(ref.sum(), 1e-9) * 100), 1),
            "ev_top10_refund_brl_pct": round(float(ref[t10_ev].sum() / max(ref.sum(), 1e-9) * 100), 1),
        }

    subgroups = {
        "seller_cold_start": {
            "established_sellers": _eval_sub(oot_df[oot_df["seller_is_cold_start"] == 0]),
            "cold_start_sellers": _eval_sub(oot_df[oot_df["seller_is_cold_start"] == 1]),
        },
        "corridor_density": {
            "dense_corridors_ge30": _eval_sub(oot_df[oot_df["corridor_is_sparse"] == 0]),
            "sparse_corridors_lt30": _eval_sub(oot_df[oot_df["corridor_is_sparse"] == 1]),
        },
        "geography_type": {
            "interstate": _eval_sub(oot_df[oot_df["is_interstate"] == 1]),
            "intra_state": _eval_sub(oot_df[oot_df["is_interstate"] == 0]),
        },
        "freight_tiers": {
            "low_freight_lt15": _eval_sub(oot_df[oot_df["freight_value_brl"] < 15.0]),
            "mid_freight_15_30": _eval_sub(oot_df[oot_df["freight_value_brl"].between(15.0, 30.0)]),
            "high_freight_gt30": _eval_sub(oot_df[oot_df["freight_value_brl"] > 30.0]),
        },
    }

    k10_all = int(round(0.10 * len(oot_df)))
    flagged_ev = np.zeros(len(oot_df), dtype=bool)
    flagged_ev[np.argsort(-oot_df["ev_score"].to_numpy())[:k10_all]] = True
    fn_df = oot_df[(~flagged_ev) & (oot_df["is_late"] == 1)]
    fn_audit = {
        "n_fn_late_orders": int(len(fn_df)),
        "pct_fn_in_august_2018": round(
            float((fn_df["order_purchase_timestamp"].dt.to_period("M").astype(str) == "2018-08").mean() * 100), 1
        ),
        "pct_fn_intra_state": round(float((fn_df["is_interstate"] == 0).mean() * 100), 1),
        "pct_fn_carrier_only_ontime_handoff": round(
            float((fn_df["seller_handoff_lag_days"].fillna(-1.0) <= 0).mean() * 100), 1
        ),
        "median_fn_freight_brl": round(float(fn_df["freight_value_brl"].median()), 2),
        "median_tp_freight_brl": round(
            float(oot_df.loc[flagged_ev & (oot_df["is_late"] == 1), "freight_value_brl"].median()), 2
        ),
    }
    return subgroups, fn_audit


def compute_monthly_psi(
    gold: pd.DataFrame,
    train_df: pd.DataFrame,
    roll_df: pd.DataFrame,
    lr_model,
    all_feats: list[str],
) -> list[dict]:
    """Compute monthly Population Stability Index for promise window, corridor rate, and model score."""
    ref_prom = train_df["promised_days"].to_numpy(dtype=float)
    ref_corr = train_df["corridor_late_rate_90d_shrunk"].to_numpy(dtype=float)
    ref_score = lr_model.predict_proba(train_df[all_feats])[:, 1]
    gold_ym = gold["order_purchase_timestamp"].dt.to_period("M").astype(str)

    psi_rows = []
    for ym in ROLLING_EVAL_MONTHS:
        sub_g = gold[gold_ym == ym]
        sub_r = roll_df[roll_df["ym"] == ym]
        psi_p = compute_psi(ref_prom, sub_g["promised_days"].to_numpy(dtype=float))
        psi_c = compute_psi(ref_corr, sub_g["corridor_late_rate_90d_shrunk"].to_numpy(dtype=float))
        psi_s = compute_psi(ref_score, sub_r["rolling_lr_prob"].to_numpy(dtype=float))
        psi_rows.append({
            "ym": ym,
            "psi_promised_days": round(psi_p, 4),
            "psi_corridor_rate": round(psi_c, 4),
            "psi_score": round(psi_s, 4),
            "wp2_drift_alert_triggered": bool(max(psi_p, psi_c, psi_s) > 0.20),
        })
    return psi_rows
