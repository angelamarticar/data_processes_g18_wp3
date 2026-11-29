"""Financial cost matrix, operational policy rules, threshold sweep, and bootstrap CIs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from olist_wp3.config import (
    AWS_PLATFORM_COST_BRL_MO,
    BASE_ALPHA,
    BASE_CONV_DROP,
    NEG_REVIEW_DELTA,
    OLIST_TAKE_RATE,
    OPS_ALERT_COST_BRL,
    PROD_ORDERS_PER_MONTH,
)


def compute_policy_economics(
    df: pd.DataFrame,
    flagged_mask: np.ndarray,
    alpha: float = BASE_ALPHA,
    ops_cost_brl: float = OPS_ALERT_COST_BRL,
    conv_drop: float = BASE_CONV_DROP,
    take_rate: float = OLIST_TAKE_RATE,
) -> dict:
    """Evaluate confusion matrix and exact cash + reputational impact for a binary Playbook A mask."""
    mask = np.asarray(flagged_mask, dtype=bool)
    n = len(df)
    n_flagged = int(mask.sum())
    flag_rate = n_flagged / max(n, 1)

    is_late = df["is_late"].to_numpy(dtype=int)
    is_ref = df["is_refund_eligible"].to_numpy(dtype=int)
    ref_brl = df["refund_amount_brl"].to_numpy(dtype=float)
    price_brl = df["total_price_brl"].to_numpy(dtype=float)

    tp_late = int((mask & (is_late == 1)).sum())
    fp_late = int((mask & (is_late == 0)).sum())
    fn_late = int(((~mask) & (is_late == 1)).sum())
    tn_late = int(((~mask) & (is_late == 0)).sum())

    tp_ref = int((mask & (is_ref == 1)).sum())
    fn_ref = int(((~mask) & (is_ref == 1)).sum())

    total_late = int(is_late.sum())
    total_ref_orders = int(is_ref.sum())
    total_ref_brl = float(ref_brl.sum())

    captured_ref_brl = float(ref_brl[mask].sum())
    gross_cash_saved = alpha * captured_ref_brl

    per_order_conv_cost = conv_drop * take_rate * price_brl
    total_ops_cost = ops_cost_brl * n_flagged
    total_conv_cost = float(per_order_conv_cost[mask].sum())
    total_intervention_cost = total_ops_cost + total_conv_cost
    net_cash_brl = gross_cash_saved - total_intervention_cost

    avg_price_flagged = float(price_brl[mask].mean()) if n_flagged > 0 else 0.0
    max_total_cost_per_flag = gross_cash_saved / max(n_flagged, 1)
    breakeven_conv_drop_pct = (
        max(0.0, (max_total_cost_per_flag - ops_cost_brl) / max(take_rate * avg_price_flagged, 1e-9)) * 100.0
        if n_flagged > 0
        else 0.0
    )
    breakeven_alpha_pct = (
        (total_intervention_cost / max(captured_ref_brl, 1e-9)) * 100.0
        if captured_ref_brl > 0
        else 100.0
    )

    avoided_late_orders = alpha * tp_late
    avoided_neg_reviews = alpha * NEG_REVIEW_DELTA * tp_late

    scale = PROD_ORDERS_PER_MONTH / max(n, 1)
    prod_gross_saved_mo = gross_cash_saved * scale
    prod_inter_cost_mo = total_intervention_cost * scale
    prod_net_before_aws_mo = net_cash_brl * scale
    prod_net_after_aws_mo = prod_net_before_aws_mo - AWS_PLATFORM_COST_BRL_MO
    prod_avoided_neg_mo = avoided_neg_reviews * scale
    prod_roi_vs_aws = prod_net_before_aws_mo / AWS_PLATFORM_COST_BRL_MO

    return {
        "n_orders": n,
        "n_flagged": n_flagged,
        "flag_rate_pct": round(flag_rate * 100, 2),
        "confusion_is_late": {"TP": tp_late, "FP": fp_late, "FN": fn_late, "TN": tn_late},
        "tp_refund_orders": tp_ref,
        "fn_refund_orders": fn_ref,
        "precision_late_pct": round((tp_late / max(n_flagged, 1)) * 100, 2),
        "recall_late_pct": round((tp_late / max(total_late, 1)) * 100, 2),
        "recall_refund_orders_pct": round((tp_ref / max(total_ref_orders, 1)) * 100, 2),
        "captured_refund_brl": round(captured_ref_brl, 2),
        "captured_refund_brl_pct": round((captured_ref_brl / max(total_ref_brl, 1e-9)) * 100, 2),
        "gross_cash_saved_brl": round(gross_cash_saved, 2),
        "ops_alert_cost_brl": round(total_ops_cost, 2),
        "conv_friction_cost_brl": round(total_conv_cost, 2),
        "total_intervention_cost_brl": round(total_intervention_cost, 2),
        "avg_cost_per_flagged_brl": round(total_intervention_cost / max(n_flagged, 1), 2),
        "net_cash_saved_brl": round(net_cash_brl, 2),
        "net_cash_per_1000_orders_brl": round(net_cash_brl / max(n, 1) * 1000.0, 2),
        "avoided_late_orders": round(avoided_late_orders, 1),
        "avoided_neg_reviews": round(avoided_neg_reviews, 1),
        "breakeven_total_fp_cost_brl": round(max_total_cost_per_flag, 2),
        "breakeven_conv_drop_pct": round(breakeven_conv_drop_pct, 2),
        "breakeven_alpha_pct": round(breakeven_alpha_pct, 1),
        "prod_150k_mo": {
            "gross_cash_saved_brl": round(prod_gross_saved_mo, 0),
            "intervention_cost_brl": round(prod_inter_cost_mo, 0),
            "net_cash_before_aws_brl": round(prod_net_before_aws_mo, 0),
            "aws_cost_brl": AWS_PLATFORM_COST_BRL_MO,
            "net_cash_after_aws_brl": round(prod_net_after_aws_mo, 0),
            "annual_net_cash_after_aws_brl": round(prod_net_after_aws_mo * 12, 0),
            "roi_multiple_vs_aws": round(prod_roi_vs_aws, 2),
            "avoided_neg_reviews_per_month": round(prod_avoided_neg_mo, 0),
        },
    }


def _extract_ym(df: pd.DataFrame) -> pd.Series:
    if "ym" in df.columns:
        return df["ym"]
    return pd.to_datetime(df["order_purchase_timestamp"]).dt.to_period("M").astype(str)


def top_k_mask_by_month(df: pd.DataFrame, score_col: str, frac: float = 0.10) -> np.ndarray:
    """Flag top `frac` orders within each purchase month (rolling operational capacity cap)."""
    mask = np.zeros(len(df), dtype=bool)
    ym_series = _extract_ym(df)
    scores = df[score_col].to_numpy(dtype=float)
    for ym in ym_series.unique():
        idxs = np.where((ym_series == ym).to_numpy())[0]
        k = max(1, int(np.round(frac * len(idxs))))
        top_local = idxs[np.argsort(-scores[idxs], kind="mergesort")[:k]]
        mask[top_local] = True
    return mask


def top_k_mask_global(scores: np.ndarray, frac: float) -> np.ndarray:
    """Flag global top `frac` orders."""
    n = len(scores)
    k = max(1, int(np.round(frac * n)))
    mask = np.zeros(n, dtype=bool)
    mask[np.argsort(-scores, kind="mergesort")[:k]] = True
    return mask


def tune_static_threshold_on_val(val_df: pd.DataFrame, prob_col: str) -> tuple[float, dict]:
    """Select optimal static probability threshold maximizing net cash on Validation set."""
    probs = val_df[prob_col].to_numpy(dtype=float)
    best_t, best_net, best_res = 0.10, -1e18, {}
    for t in np.linspace(0.02, 0.35, 67):
        m = probs >= t
        if m.sum() == 0:
            continue
        res = compute_policy_economics(val_df, m)
        if res["net_cash_saved_brl"] > best_net:
            best_net, best_t, best_res = res["net_cash_saved_brl"], float(t), res
    return round(best_t, 4), best_res


def evaluate_four_policies(
    df: pd.DataFrame,
    heur_col: str,
    prob_col: str,
    ev_col: str,
    t_static: float,
) -> dict:
    """Benchmark operational policies A (heuristic), B (static prob), C (top-10% prob), D (top-10% EV)."""
    return {
        "policy_a_heuristic_top10": compute_policy_economics(df, top_k_mask_by_month(df, heur_col, 0.10)),
        "policy_b_static_prob_threshold": compute_policy_economics(df, df[prob_col].to_numpy() >= t_static),
        "policy_c_rolling_top10_prob": compute_policy_economics(df, top_k_mask_by_month(df, prob_col, 0.10)),
        "policy_d_rolling_top10_ev_freight": compute_policy_economics(df, top_k_mask_by_month(df, ev_col, 0.10)),
    }


def build_threshold_sweep(roll_df: pd.DataFrame) -> pd.DataFrame:
    """Sweep flagged checkout volume from 2% to 35% on the 10-month production cycle."""
    rows = []
    for pct in [2, 4, 6, 8, 10, 12, 15, 18, 20, 25, 30, 35]:
        frac = pct / 100.0
        r_ev = compute_policy_economics(roll_df, top_k_mask_by_month(roll_df, "ev_score", frac))
        r_pr = compute_policy_economics(roll_df, top_k_mask_by_month(roll_df, "rolling_lr_prob", frac))
        r_hr = compute_policy_economics(roll_df, top_k_mask_by_month(roll_df, "heuristic_prob", frac))
        rows.append({
            "flag_pct": float(pct),
            "ev_net_after_aws_k": round(r_ev["prod_150k_mo"]["net_cash_after_aws_brl"] / 1000.0, 2),
            "ev_ref_cap_pct": r_ev["captured_refund_brl_pct"],
            "ev_late_cap_pct": r_ev["recall_late_pct"],
            "ev_avoided_neg_mo": r_ev["prod_150k_mo"]["avoided_neg_reviews_per_month"],
            "prob_net_after_aws_k": round(r_pr["prod_150k_mo"]["net_cash_after_aws_brl"] / 1000.0, 2),
            "prob_ref_cap_pct": r_pr["captured_refund_brl_pct"],
            "prob_late_cap_pct": r_pr["recall_late_pct"],
            "heur_net_after_aws_k": round(r_hr["prod_150k_mo"]["net_cash_after_aws_brl"] / 1000.0, 2),
        })
    return pd.DataFrame(rows)


def build_monthly_resilience(roll_df: pd.DataFrame, t_static: float) -> pd.DataFrame:
    """Compute month-by-month net cash for Policies B, C, and D across the 10-month cycle."""
    rows = []
    for ym, sub in roll_df.groupby("ym", sort=True):
        sub_r = sub.reset_index(drop=True)
        eb = compute_policy_economics(sub_r, sub_r["rolling_lr_prob"].to_numpy() >= t_static)
        ec = compute_policy_economics(sub_r, top_k_mask_global(sub_r["rolling_lr_prob"].to_numpy(), 0.10))
        ed = compute_policy_economics(sub_r, top_k_mask_global(sub_r["ev_score"].to_numpy(), 0.10))
        rows.append({
            "ym": ym,
            "n_orders": int(len(sub_r)),
            "obs_refund_rate_pct": round(float(sub_r["is_refund_eligible"].mean() * 100), 2),
            "policy_b_flag_pct": eb["flag_rate_pct"],
            "policy_b_net_k": round(eb["prod_150k_mo"]["net_cash_after_aws_brl"] / 1000.0, 2),
            "policy_c_ref_cap_pct": ec["captured_refund_brl_pct"],
            "policy_c_net_k": round(ec["prod_150k_mo"]["net_cash_after_aws_brl"] / 1000.0, 2),
            "policy_d_ref_cap_pct": ed["captured_refund_brl_pct"],
            "policy_d_net_k": round(ed["prod_150k_mo"]["net_cash_after_aws_brl"] / 1000.0, 2),
        })
    return pd.DataFrame(rows)


def compute_sensitivity_matrix(
    roll_df: pd.DataFrame,
    alphas: list[float],
    conv_drops: list[float],
) -> np.ndarray:
    """2D break-even grid: Playbook A effectiveness (alpha) vs checkout conversion drop."""
    mask_d = top_k_mask_by_month(roll_df, "ev_score", 0.10)
    mat = np.zeros((len(alphas), len(conv_drops)), dtype=float)
    for i, a in enumerate(alphas):
        for j, cd in enumerate(conv_drops):
            r_ij = compute_policy_economics(roll_df, mask_d, alpha=a, conv_drop=cd)
            mat[i, j] = round(r_ij["prod_150k_mo"]["net_cash_after_aws_brl"] / 1000.0, 1)
    return mat


def bootstrap_ci(
    df: pd.DataFrame,
    score_col: str,
    ev_score_col: str,
    frac: float = 0.10,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """1,000x month-stratified bootstrap 95% CIs matching exact within-month Top-10% ranking."""
    rng = np.random.default_rng(seed)
    n = len(df)
    y_late = df["is_late"].to_numpy(dtype=int)
    ref_brl = df["refund_amount_brl"].to_numpy(dtype=float)
    price_brl = df["total_price_brl"].to_numpy(dtype=float)
    s_prob = df[score_col].to_numpy(dtype=float)
    s_ev = df[ev_score_col].to_numpy(dtype=float)
    c_flag = OPS_ALERT_COST_BRL + BASE_CONV_DROP * OLIST_TAKE_RATE * price_brl
    scale = PROD_ORDERS_PER_MONTH / n

    ym_series = _extract_ym(df)
    month_groups = [
        (np.where((ym_series == ym).to_numpy())[0], max(1, int(np.round(frac * (ym_series == ym).sum()))))
        for ym in sorted(ym_series.unique())
    ]

    aucs, prs = [], []
    p_late_cap, p_ref_cap, p_net_mo, p_rev_mo = [], [], [], []
    ev_late_cap, ev_ref_cap, ev_net_mo, ev_rev_mo = [], [], [], []

    for _ in range(n_boot):
        all_idx = []
        tp_p_sum, ref_p_sum, cost_p_sum = 0, 0.0, 0.0
        tp_ev_sum, ref_ev_sum, cost_ev_sum = 0, 0.0, 0.0
        tot_l, tot_r = 0, 0.0

        for m_idxs, km in month_groups:
            b_idx = m_idxs[rng.integers(0, len(m_idxs), size=len(m_idxs))]
            all_idx.append(b_idx)
            yb, rb, cb = y_late[b_idx], ref_brl[b_idx], c_flag[b_idx]
            tot_l += int(yb.sum())
            tot_r += float(rb.sum())

            t_p = np.argpartition(-s_prob[b_idx], km - 1)[:km]
            tp_p_sum += int(yb[t_p].sum())
            ref_p_sum += float(rb[t_p].sum())
            cost_p_sum += float(cb[t_p].sum())

            t_ev = np.argpartition(-s_ev[b_idx], km - 1)[:km]
            tp_ev_sum += int(yb[t_ev].sum())
            ref_ev_sum += float(rb[t_ev].sum())
            cost_ev_sum += float(cb[t_ev].sum())

        idx_cat = np.concatenate(all_idx)
        yb_all = y_late[idx_cat]
        if yb_all.sum() == 0 or yb_all.sum() == len(yb_all):
            continue
        aucs.append(roc_auc_score(yb_all, s_prob[idx_cat]))
        prs.append(average_precision_score(yb_all, s_prob[idx_cat]))

        p_late_cap.append(tp_p_sum / max(tot_l, 1) * 100.0)
        p_ref_cap.append(ref_p_sum / max(tot_r, 1e-9) * 100.0)
        p_net_mo.append((BASE_ALPHA * ref_p_sum - cost_p_sum) * scale - AWS_PLATFORM_COST_BRL_MO)
        p_rev_mo.append(BASE_ALPHA * NEG_REVIEW_DELTA * tp_p_sum * scale)

        ev_late_cap.append(tp_ev_sum / max(tot_l, 1) * 100.0)
        ev_ref_cap.append(ref_ev_sum / max(tot_r, 1e-9) * 100.0)
        ev_net_mo.append((BASE_ALPHA * ref_ev_sum - cost_ev_sum) * scale - AWS_PLATFORM_COST_BRL_MO)
        ev_rev_mo.append(BASE_ALPHA * NEG_REVIEW_DELTA * tp_ev_sum * scale)

    def _ci(arr: list[float], dec: int = 2) -> dict:
        a = np.array(arr)
        return {
            "mean": round(float(a.mean()), dec),
            "ci95_low": round(float(np.percentile(a, 2.5)), dec),
            "ci95_high": round(float(np.percentile(a, 97.5)), dec),
        }

    return {
        "n_bootstrap": n_boot,
        "roc_auc": _ci(aucs, 4),
        "pr_auc": _ci(prs, 4),
        "policy_c_top10_prob": {
            "late_capture_pct": _ci(p_late_cap, 2),
            "refund_brl_capture_pct": _ci(p_ref_cap, 2),
            "prod_net_after_aws_brl_mo": _ci(p_net_mo, 0),
            "prod_avoided_neg_reviews_mo": _ci(p_rev_mo, 0),
        },
        "policy_d_top10_ev_freight": {
            "late_capture_pct": _ci(ev_late_cap, 2),
            "refund_brl_capture_pct": _ci(ev_ref_cap, 2),
            "prod_net_after_aws_brl_mo": _ci(ev_net_mo, 0),
            "prod_avoided_neg_reviews_mo": _ci(ev_rev_mo, 0),
        },
    }
