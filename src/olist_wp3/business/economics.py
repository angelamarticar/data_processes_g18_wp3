"""Financial cost matrix, operational policy rules, threshold sweep, and bootstrap CIs."""

from __future__ import annotations

import bisect

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from olist_wp3.config import (
    AWS_PLATFORM_COST_BRL_MO,
    BASE_ALPHA,
    BASE_CONV_DROP,
    FLAG_CAPACITY_FRAC,
    NEG_REVIEW_DELTA,
    OLIST_TAKE_RATE,
    OPS_ALERT_COST_BRL,
    PROD_ORDERS_PER_MONTH,
    TRAILING_CUTOFF_WINDOW_DAYS,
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


# ---------------------------------------------------------------------------------------------
# Deployable checkout rule: daily trailing-window score cutoff (no future information)
# ---------------------------------------------------------------------------------------------


def trailing_quantile_cutoffs(
    stream_ts: np.ndarray,
    stream_scores: np.ndarray,
    query_ts: np.ndarray,
    qs: list[float] | np.ndarray,
    window_days: int = TRAILING_CUTOFF_WINDOW_DAYS,
) -> np.ndarray:
    """Quantiles of the stream scores purchased in [t - window_days, t) for each query time t.

    Stream orders with purchase_ts >= t never enter the window of t.

    Args:
        stream_ts: Purchase timestamps of the reference stream.
        stream_scores: Scores of the reference stream, aligned with `stream_ts`.
        query_ts: Query times t.
        qs: Quantile levels in [0, 1] (numpy "linear" interpolation).
        window_days: Trailing window length in days.

    Returns:
        Array of shape (len(query_ts), len(qs)); +inf where the window is empty (never flag).
    """
    ts = np.asarray(stream_ts, dtype="datetime64[ns]").astype(np.int64)
    sc = np.asarray(stream_scores, dtype=float)
    order = np.argsort(ts, kind="mergesort")
    ts, sc = ts[order], sc[order]
    sc_list = sc.tolist()

    q_ts = np.asarray(query_ts, dtype="datetime64[ns]").astype(np.int64)
    w_ns = np.int64(pd.Timedelta(days=window_days).value)
    lo = np.searchsorted(ts, q_ts - w_ns, side="left")   # first stream order with ts >= t - window
    hi = np.searchsorted(ts, q_ts, side="left")          # first stream order with ts >= t (excluded)

    qs_arr = np.atleast_1d(np.asarray(qs, dtype=float))
    out = np.full((len(q_ts), len(qs_arr)), np.inf)

    # Sliding sorted window over [lo, hi): queries visited in time order, so both ends only move forward.
    window: list[float] = []
    cur_lo = cur_hi = 0
    for i in np.argsort(q_ts, kind="mergesort"):
        a, b = int(lo[i]), int(hi[i])
        while cur_hi < b:
            bisect.insort(window, sc_list[cur_hi])
            cur_hi += 1
        while cur_lo < a:
            del window[bisect.bisect_left(window, sc_list[cur_lo])]
            cur_lo += 1
        n = len(window)
        if n == 0:
            continue
        for j, q in enumerate(qs_arr):
            g = q * (n - 1)                      # numpy "linear" quantile (same lerp as np.quantile)
            k = int(np.floor(g))
            f = g - k
            x0 = window[k]
            x1 = window[min(k + 1, n - 1)]
            d = x1 - x0
            out[i, j] = x0 + d * f if f < 0.5 else x1 - d * (1.0 - f)
    return out


def cutoff_col(q: float) -> str:
    """Column name of the quantile-`q` cutoff in `daily_trailing_cutoffs` (e.g. 0.9 -> "cutoff_p90")."""
    return f"cutoff_p{round(q * 100, 6):g}"


def _cutoff_streams(
    df: pd.DataFrame, score_col: str, seed_df: pd.DataFrame | None, group_col: str | None
):
    """Yield (group value, row indices of `df`, stream timestamps, stream scores) per model stream."""
    ts_all = pd.to_datetime(df["order_purchase_timestamp"]).to_numpy()
    sc_all = df[score_col].to_numpy(dtype=float)
    if group_col is None:
        groups = [(None, np.arange(len(df)), seed_df)]
    else:
        g_vals = df[group_col].to_numpy()
        groups = [
            (g, np.where(g_vals == g)[0], None if seed_df is None else seed_df[seed_df[group_col] == g])
            for g in pd.unique(g_vals)
        ]
    for g, idx, seed_g in groups:
        if seed_g is not None and len(seed_g):
            s_ts = np.concatenate([pd.to_datetime(seed_g["order_purchase_timestamp"]).to_numpy(), ts_all[idx]])
            s_sc = np.concatenate([seed_g[score_col].to_numpy(dtype=float), sc_all[idx]])
        else:
            s_ts, s_sc = ts_all[idx], sc_all[idx]
        yield g, idx, s_ts, s_sc


def daily_trailing_cutoffs(
    df: pd.DataFrame,
    score_col: str,
    seed_df: pd.DataFrame | None,
    qs: list[float] | np.ndarray,
    group_col: str | None = None,
    window_days: int = TRAILING_CUTOFF_WINDOW_DAYS,
) -> pd.DataFrame:
    """Daily checkout cutoff table: a 00:00 snapshot per purchase day of `df`.

    The cutoff of day d is the quantile of the scores of orders purchased in [d - window_days, d),
    so every order of day d sees the same cutoff and no order of day d (or later) enters it.
    The reference stream is `seed_df` (orders before the evaluation period, scored by the same
    model) followed by `df` itself.

    Args:
        df: Evaluation orders with `order_purchase_timestamp` and `score_col`.
        score_col: Score to rank on (e.g. P(late) x freight).
        seed_df: Pre-period orders with the same columns, or None.
        qs: Quantile levels; 0.9 gives the p90 cutoff.
        group_col: Optional model-stream column (e.g. "ym" in the monthly retraining cycle):
            seed and evaluation rows with the same value form one independent stream.
        window_days: Trailing window length in days.

    Returns:
        One row per (group, day) with `group_col` (if given), `cutoff_date`, `window_start`,
        `n_window` and one `cutoff_col(q)` column per quantile (+inf if the window is empty).
    """
    qs_arr = np.atleast_1d(np.asarray(qs, dtype=float))
    w = np.timedelta64(window_days, "D")
    ts_all = pd.to_datetime(df["order_purchase_timestamp"]).to_numpy()
    frames = []
    for g, idx, s_ts, s_sc in _cutoff_streams(df, score_col, seed_df, group_col):
        days = np.unique(ts_all[idx].astype("datetime64[D]")).astype("datetime64[ns]")
        cuts = trailing_quantile_cutoffs(s_ts, s_sc, days, qs_arr, window_days)
        s_sorted = np.sort(np.asarray(s_ts, dtype="datetime64[ns]"))
        n_window = np.searchsorted(s_sorted, days, side="left") - np.searchsorted(s_sorted, days - w, side="left")
        frame = pd.DataFrame({"cutoff_date": days, "window_start": days - w, "n_window": n_window})
        for j, q in enumerate(qs_arr):
            frame[cutoff_col(q)] = cuts[:, j]
        if group_col is not None:
            frame.insert(0, group_col, g)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def trailing_cutoffs(
    df: pd.DataFrame,
    score_col: str,
    seed_df: pd.DataFrame | None,
    qs: list[float] | np.ndarray,
    group_col: str | None = None,
    window_days: int = TRAILING_CUTOFF_WINDOW_DAYS,
) -> np.ndarray:
    """Daily trailing cutoff of every order of `df`, looked up from `daily_trailing_cutoffs`.

    Args:
        df: Evaluation orders with `order_purchase_timestamp` and `score_col`.
        score_col: Score to rank on.
        seed_df: Pre-period orders scored by the same model, or None.
        qs: Quantile levels.
        group_col: Optional model-stream column (see `daily_trailing_cutoffs`).
        window_days: Trailing window length in days.

    Returns:
        Array of shape (len(df), len(qs)) with the cutoff of each order's purchase day.
    """
    qs_arr = np.atleast_1d(np.asarray(qs, dtype=float))
    table = daily_trailing_cutoffs(df, score_col, seed_df, qs_arr, group_col, window_days)
    keys = ["cutoff_date"] if group_col is None else [group_col, "cutoff_date"]
    query = pd.DataFrame({"cutoff_date": pd.to_datetime(df["order_purchase_timestamp"]).dt.normalize().to_numpy()})
    if group_col is not None:
        query[group_col] = df[group_col].to_numpy()
    merged = query.merge(table, on=keys, how="left", validate="many_to_one")
    return merged[[cutoff_col(q) for q in qs_arr]].to_numpy(dtype=float)


def trailing_cutoff_mask(
    df: pd.DataFrame,
    score_col: str,
    seed_df: pd.DataFrame | None,
    frac: float = FLAG_CAPACITY_FRAC,
    group_col: str | None = None,
    window_days: int = TRAILING_CUTOFF_WINDOW_DAYS,
) -> np.ndarray:
    """Flag an order of day d if its score exceeds the (1-frac) quantile of scores purchased in [d-30d, d)."""
    cut = trailing_cutoffs(df, score_col, seed_df, [1.0 - frac], group_col, window_days)[:, 0]
    return df[score_col].to_numpy(dtype=float) > cut


def top_k_mask_by_month(df: pd.DataFrame, score_col: str, frac: float = FLAG_CAPACITY_FRAC) -> np.ndarray:
    """
    ORACLE QUOTA reference only (not deployable): flags the exact top `frac` of each purchase month,
    which requires the score distribution of the whole month, including orders not yet placed.
    """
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
    """Flag global top `frac` orders (oracle quota on a fixed set)."""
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


# ---------------------------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------------------------

POLICY_KEYS: dict[str, str] = {
    "a": "policy_a_heuristic_trailing_p90",
    "b": "policy_b_static_prob_threshold",
    "c": "policy_c_trailing_p90_prob",
    "d": "policy_d_trailing_p90_ev_freight",
}
ORACLE_KEYS: dict[str, str] = {
    "a": "oracle_quota_a_heuristic_top10",
    "c": "oracle_quota_c_top10_prob",
    "d": "oracle_quota_d_top10_ev_freight",
}


def build_policy_masks(
    df: pd.DataFrame,
    seed_df: pd.DataFrame | None,
    heur_col: str,
    prob_col: str,
    ev_col: str,
    t_static: float,
    group_col: str | None = None,
    frac: float = FLAG_CAPACITY_FRAC,
) -> dict[str, np.ndarray]:
    """Deployable masks: A, C, D use the trailing p90 cutoff on their own score; B a static threshold."""
    return {
        POLICY_KEYS["a"]: trailing_cutoff_mask(df, heur_col, seed_df, frac, group_col),
        POLICY_KEYS["b"]: df[prob_col].to_numpy(dtype=float) >= t_static,
        POLICY_KEYS["c"]: trailing_cutoff_mask(df, prob_col, seed_df, frac, group_col),
        POLICY_KEYS["d"]: trailing_cutoff_mask(df, ev_col, seed_df, frac, group_col),
    }


def build_oracle_quota_masks(
    df: pd.DataFrame, heur_col: str, prob_col: str, ev_col: str, frac: float = FLAG_CAPACITY_FRAC
) -> dict[str, np.ndarray]:
    """Non-deployable upper reference: exact top-`frac` of each month (uses the whole month's scores)."""
    return {
        ORACLE_KEYS["a"]: top_k_mask_by_month(df, heur_col, frac),
        ORACLE_KEYS["c"]: top_k_mask_by_month(df, prob_col, frac),
        ORACLE_KEYS["d"]: top_k_mask_by_month(df, ev_col, frac),
    }


def evaluate_policies(df: pd.DataFrame, masks: dict[str, np.ndarray]) -> dict:
    """Cash + reputational economics for every mask in `masks`."""
    return {k: compute_policy_economics(df, m) for k, m in masks.items()}


def build_threshold_sweep(roll_df: pd.DataFrame, seed_df: pd.DataFrame) -> pd.DataFrame:
    """Sweep the trailing cutoff quantile (2%..35% nominal flag volume) on the 10-month cycle."""
    pcts = [2, 4, 6, 8, 10, 12, 15, 18, 20, 25, 30, 35]
    qs = [1.0 - p / 100.0 for p in pcts]
    cuts = {c: trailing_cutoffs(roll_df, c, seed_df, qs, group_col="ym") for c in ("ev_score", "rolling_lr_prob", "heuristic_prob")}
    rows = []
    for j, pct in enumerate(pcts):
        res = {
            c: compute_policy_economics(roll_df, roll_df[c].to_numpy(dtype=float) > cuts[c][:, j])
            for c in cuts
        }
        r_ev, r_pr, r_hr = res["ev_score"], res["rolling_lr_prob"], res["heuristic_prob"]
        rows.append({
            "flag_pct": float(pct),
            "ev_realized_flag_pct": r_ev["flag_rate_pct"],
            "ev_net_after_aws_k": round(r_ev["prod_150k_mo"]["net_cash_after_aws_brl"] / 1000.0, 2),
            "ev_ref_cap_pct": r_ev["captured_refund_brl_pct"],
            "ev_late_cap_pct": r_ev["recall_late_pct"],
            "ev_avoided_neg_mo": r_ev["prod_150k_mo"]["avoided_neg_reviews_per_month"],
            "prob_realized_flag_pct": r_pr["flag_rate_pct"],
            "prob_net_after_aws_k": round(r_pr["prod_150k_mo"]["net_cash_after_aws_brl"] / 1000.0, 2),
            "prob_ref_cap_pct": r_pr["captured_refund_brl_pct"],
            "prob_late_cap_pct": r_pr["recall_late_pct"],
            "heur_realized_flag_pct": r_hr["flag_rate_pct"],
            "heur_net_after_aws_k": round(r_hr["prod_150k_mo"]["net_cash_after_aws_brl"] / 1000.0, 2),
        })
    return pd.DataFrame(rows)


def build_monthly_resilience(
    df: pd.DataFrame,
    masks: dict[str, np.ndarray],
    oracle_mask_d: np.ndarray | None = None,
) -> pd.DataFrame:
    """Month-by-month flagged %, refund capture and net cash for Policies A-D (+ oracle D reference)."""
    ym = _extract_ym(df).to_numpy()
    rows = []
    for m in sorted(pd.unique(ym)):
        sel = ym == m
        sub = df.loc[sel].reset_index(drop=True)
        row = {
            "ym": m,
            "n_orders": int(len(sub)),
            "obs_refund_rate_pct": round(float(sub["is_refund_eligible"].mean() * 100), 2),
        }
        nets = {}
        for letter, key in POLICY_KEYS.items():
            e = compute_policy_economics(sub, masks[key][sel])
            row[f"policy_{letter}_flag_pct"] = e["flag_rate_pct"]
            row[f"policy_{letter}_ref_cap_pct"] = e["captured_refund_brl_pct"]
            row[f"policy_{letter}_net_k"] = round(e["prod_150k_mo"]["net_cash_after_aws_brl"] / 1000.0, 2)
            nets[letter] = row[f"policy_{letter}_net_k"]
        if oracle_mask_d is not None:
            eo = compute_policy_economics(sub, oracle_mask_d[sel])
            row["oracle_d_net_k"] = round(eo["prod_150k_mo"]["net_cash_after_aws_brl"] / 1000.0, 2)
        row["best_policy"] = max(nets, key=nets.get).upper()
        row["d_wins"] = bool(row["best_policy"] == "D")
        rows.append(row)
    return pd.DataFrame(rows)


def compute_sensitivity_matrix(
    roll_df: pd.DataFrame,
    mask_d: np.ndarray,
    alphas: list[float],
    conv_drops: list[float],
) -> np.ndarray:
    """2D break-even grid for Policy D's deployed mask: Playbook A effectiveness (alpha) vs conversion drop."""
    mat = np.zeros((len(alphas), len(conv_drops)), dtype=float)
    for i, a in enumerate(alphas):
        for j, cd in enumerate(conv_drops):
            r_ij = compute_policy_economics(roll_df, mask_d, alpha=a, conv_drop=cd)
            mat[i, j] = round(r_ij["prod_150k_mo"]["net_cash_after_aws_brl"] / 1000.0, 1)
    return mat


def bootstrap_ci(
    df: pd.DataFrame,
    score_col: str,
    masks: dict[str, np.ndarray],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """
    1,000x month-stratified bootstrap 95% CIs. Each policy's per-order flags are the deployed ones
    (trailing cutoffs fixed by the observed score stream), so the CI reflects outcome sampling
    variability conditional on the cutoff sequence.
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    y_late = df["is_late"].to_numpy(dtype=int)
    ref_brl = df["refund_amount_brl"].to_numpy(dtype=float)
    price_brl = df["total_price_brl"].to_numpy(dtype=float)
    s_prob = df[score_col].to_numpy(dtype=float)
    c_flag = OPS_ALERT_COST_BRL + BASE_CONV_DROP * OLIST_TAKE_RATE * price_brl
    scale = PROD_ORDERS_PER_MONTH / n

    ym_series = _extract_ym(df).to_numpy()
    month_groups = [np.where(ym_series == m)[0] for m in sorted(pd.unique(ym_series))]
    mask_arr = {k: np.asarray(v, dtype=bool) for k, v in masks.items()}

    aucs, prs = [], []
    acc: dict[str, dict[str, list[float]]] = {
        k: {"flag_rate_pct": [], "late_capture_pct": [], "refund_brl_capture_pct": [],
            "prod_net_after_aws_brl_mo": [], "prod_avoided_neg_reviews_mo": []}
        for k in mask_arr
    }

    for _ in range(n_boot):
        idx = np.concatenate([g[rng.integers(0, len(g), size=len(g))] for g in month_groups])
        yb, rb, cb = y_late[idx], ref_brl[idx], c_flag[idx]
        tot_l, tot_r = int(yb.sum()), float(rb.sum())
        if tot_l == 0 or tot_l == len(yb):
            continue
        aucs.append(roc_auc_score(yb, s_prob[idx]))
        prs.append(average_precision_score(yb, s_prob[idx]))
        for k, m_full in mask_arr.items():
            mb = m_full[idx]
            tp = int(yb[mb].sum())
            ref_cap = float(rb[mb].sum())
            cost = float(cb[mb].sum())
            a = acc[k]
            a["flag_rate_pct"].append(mb.mean() * 100.0)
            a["late_capture_pct"].append(tp / max(tot_l, 1) * 100.0)
            a["refund_brl_capture_pct"].append(ref_cap / max(tot_r, 1e-9) * 100.0)
            a["prod_net_after_aws_brl_mo"].append((BASE_ALPHA * ref_cap - cost) * scale - AWS_PLATFORM_COST_BRL_MO)
            a["prod_avoided_neg_reviews_mo"].append(BASE_ALPHA * NEG_REVIEW_DELTA * tp * scale)

    def _ci(arr: list[float], dec: int = 2) -> dict:
        a = np.array(arr)
        return {
            "mean": round(float(a.mean()), dec),
            "ci95_low": round(float(np.percentile(a, 2.5)), dec),
            "ci95_high": round(float(np.percentile(a, 97.5)), dec),
        }

    dec = {"prod_net_after_aws_brl_mo": 0, "prod_avoided_neg_reviews_mo": 0}
    return {
        "n_bootstrap": n_boot,
        "roc_auc": _ci(aucs, 4),
        "pr_auc": _ci(prs, 4),
        **{k: {metric: _ci(vals, dec.get(metric, 2)) for metric, vals in a.items()} for k, a in acc.items()},
    }
