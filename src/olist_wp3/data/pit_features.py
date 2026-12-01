"""Strict Point-in-Time (PIT) as-of rolling windows and live open-backlog feature engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

DAY_NS = np.int64(86_400_000_000_000)


def _window_sum_by_group(
    query_df: pd.DataFrame,
    hist_df: pd.DataFrame,
    group_col: str,
    query_time_col: str,
    hist_time_col: str,
    value_cols: list[str],
    windows_days: list[int | None],
) -> dict[tuple[int | None, str], np.ndarray]:
    """O(N log N) binary-search rolling sums strictly enforcing hist_time < query_time."""
    n_q = len(query_df)
    results: dict[tuple[int | None, str], np.ndarray] = {}
    for w in windows_days:
        results[(w, "_count")] = np.zeros(n_q, dtype=np.int32)
        for vc in value_cols:
            results[(w, vc)] = np.zeros(n_q, dtype=np.float64)

    q_times_all = query_df[query_time_col].values.astype("datetime64[ns]").astype(np.int64)
    h_times_all = hist_df[hist_time_col].values.astype("datetime64[ns]").astype(np.int64)

    hist_groups: dict = {}
    for grp, idxs in hist_df.groupby(group_col, sort=False).indices.items():
        ht = h_times_all[idxs]
        order = np.argsort(ht, kind="mergesort")
        s_idxs, ht_sorted = idxs[order], ht[order]
        csums = {}
        for vc in value_cols:
            vals = hist_df[vc].values[s_idxs].astype(np.float64)
            cs = np.empty(len(vals) + 1, dtype=np.float64)
            cs[0] = 0.0
            np.cumsum(vals, out=cs[1:])
            csums[vc] = cs
        hist_groups[grp] = (ht_sorted, csums)

    for grp, q_idxs in query_df.groupby(group_col, sort=False).indices.items():
        if grp not in hist_groups:
            continue
        ht_sorted, csums = hist_groups[grp]
        qt = q_times_all[q_idxs]
        right = np.searchsorted(ht_sorted, qt, side="left")
        for w in windows_days:
            left = np.zeros_like(right) if w is None else np.searchsorted(ht_sorted, qt - np.int64(w) * DAY_NS, side="left")
            results[(w, "_count")][q_idxs] = (right - left).astype(np.int32)
            for vc in value_cols:
                results[(w, vc)][q_idxs] = csums[vc][right] - csums[vc][left]
    return results


def _window_quantiles_by_group(
    query_df: pd.DataFrame,
    hist_df: pd.DataFrame,
    group_col: str,
    query_time_col: str,
    hist_time_col: str,
    value_col: str,
    window_days: int,
    quantiles: tuple[float, float] = (0.50, 0.90),
    min_obs: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact leak-free PIT rolling quantiles (p50, p90) strictly enforcing hist_time < query_time."""
    n_q = len(query_df)
    q_lo = np.full(n_q, np.nan, dtype=np.float64)
    q_hi = np.full(n_q, np.nan, dtype=np.float64)

    q_times_all = query_df[query_time_col].values.astype("datetime64[ns]").astype(np.int64)
    h_times_all = hist_df[hist_time_col].values.astype("datetime64[ns]").astype(np.int64)
    h_vals_all = hist_df[value_col].values.astype(np.float64)
    win_ns = np.int64(window_days) * DAY_NS

    hist_groups: dict = {}
    for grp, idxs in hist_df.groupby(group_col, sort=False).indices.items():
        ht, hv = h_times_all[idxs], h_vals_all[idxs]
        mask = ~np.isnan(hv)
        if mask.any():
            ht, hv = ht[mask], hv[mask]
            order = np.argsort(ht, kind="mergesort")
            hist_groups[grp] = (ht[order], hv[order])

    for grp, q_idxs in query_df.groupby(group_col, sort=False).indices.items():
        if grp not in hist_groups:
            continue
        ht_sorted, hv_sorted = hist_groups[grp]
        qt = q_times_all[q_idxs]
        rights = np.searchsorted(ht_sorted, qt, side="left")
        lefts = np.searchsorted(ht_sorted, qt - win_ns, side="left")
        cache: dict[tuple[int, int], tuple[float, float]] = {}
        out_lo = np.full(len(q_idxs), np.nan, dtype=np.float64)
        out_hi = np.full(len(q_idxs), np.nan, dtype=np.float64)
        for pos, (l_i, r_i) in enumerate(zip(lefts, rights)):
            if r_i - l_i < min_obs:
                continue
            key = (int(l_i), int(r_i))
            val = cache.get(key)
            if val is None:
                p_lo, p_hi = np.quantile(hv_sorted[l_i:r_i], quantiles)
                val = (float(p_lo), float(p_hi))
                cache[key] = val
            out_lo[pos], out_hi[pos] = val
        q_lo[q_idxs], q_hi[q_idxs] = out_lo, out_hi
    return q_lo, q_hi


def _window_open_count_by_group(
    query_df: pd.DataFrame,
    hist_df: pd.DataFrame,
    group_col: str,
    window_time_col: str,
    open_until_col: str,
    lookback_days: int,
    query_time_col: str = "order_purchase_timestamp",
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each query at time t, count group history rows with window_time in [t - lookback, t)
    (n_in_window) and, among them, rows still open at t, i.e. open_until is NaT or > t (n_open).
    Only timestamps <= t are compared against t, so no post-checkout information leaks in.
    """
    n_q = len(query_df)
    n_in_window = np.zeros(n_q, dtype=np.int32)
    n_open = np.zeros(n_q, dtype=np.int32)

    q_times_all = query_df[query_time_col].values.astype("datetime64[ns]").astype(np.int64)
    w_times_all = hist_df[window_time_col].values.astype("datetime64[ns]").astype(np.int64)
    o_raw = hist_df[open_until_col].values.astype("datetime64[ns]").astype(np.int64)
    o_times_all = np.where(o_raw == np.iinfo(np.int64).min, np.iinfo(np.int64).max, o_raw)
    win_ns = np.int64(lookback_days) * DAY_NS

    hist_groups: dict = {}
    for grp, idxs in hist_df.groupby(group_col, sort=False).indices.items():
        wt, ot = w_times_all[idxs], o_times_all[idxs]
        order = np.argsort(wt, kind="mergesort")
        hist_groups[grp] = (wt[order], ot[order])

    for grp, q_idxs in query_df.groupby(group_col, sort=False).indices.items():
        if grp not in hist_groups:
            continue
        wt_sorted, ot_sorted = hist_groups[grp]
        qt = q_times_all[q_idxs]
        rights = np.searchsorted(wt_sorted, qt, side="left")
        lefts = np.searchsorted(wt_sorted, qt - win_ns, side="left")
        n_in_window[q_idxs] = (rights - lefts).astype(np.int32)
        opn = np.zeros(len(q_idxs), dtype=np.int32)
        for pos, (l_i, r_i, t_val) in enumerate(zip(lefts, rights, qt)):
            if r_i > l_i:
                opn[pos] = int(np.count_nonzero(ot_sorted[l_i:r_i] > t_val))
        n_open[q_idxs] = opn
    return n_in_window, n_open


def _compute_seller_open_backlog(
    silver_all: pd.DataFrame, query_df: pd.DataFrame, lookback_days: int = 14
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Count seller open orders bought in [t-14d, t) not yet handed to carrier at checkout time t."""
    valid_src = silver_all[silver_all["lead_seller_id"].notna() & (silver_all["order_status"] != "unavailable")]
    _, backlog_14d = _window_open_count_by_group(
        query_df, valid_src, "lead_seller_id", "order_purchase_timestamp", "order_delivered_carrier_date", lookback_days
    )
    orders_7d, _ = _window_open_count_by_group(
        query_df, valid_src, "lead_seller_id", "order_purchase_timestamp", "order_delivered_carrier_date", 7
    )
    orders_30d, _ = _window_open_count_by_group(
        query_df, valid_src, "lead_seller_id", "order_purchase_timestamp", "order_delivered_carrier_date", 30
    )
    return backlog_14d, orders_7d, orders_30d


def attach_pit_features(silver_all: pd.DataFrame) -> pd.DataFrame:
    """Attach all strictly leak-free Point-in-Time features to the labelled Gold table."""
    gold = (
        silver_all[silver_all["is_labelled"] & (~silver_all["dq_no_items"])]
        .sort_values(["order_purchase_timestamp", "order_id"])
        .reset_index(drop=True)
        .copy()
    )
    for col in ["is_late", "is_late_ts", "is_refund_eligible", "days_late"]:
        gold[col] = gold[col].astype(int)

    # 1. Global trailing 30d & cumulative priors
    gold["_global_key"] = 1
    glob = _window_sum_by_group(gold, gold, "_global_key", "order_purchase_timestamp", "order_delivered_customer_date", ["is_late", "is_refund_eligible"], [30, None])
    gold["global_late_rate_30d"] = (glob[(30, "is_late")] + 20.0 * 0.05) / (glob[(30, "_count")] + 20.0)
    gold["global_refund_rate_30d"] = (glob[(30, "is_refund_eligible")] + 20.0 * 0.035) / (glob[(30, "_count")] + 20.0)
    glob_late_prior = (glob[(None, "is_late")] + 20.0 * 0.05) / (glob[(None, "_count")] + 20.0)
    glob_ref_prior = (glob[(None, "is_refund_eligible")] + 20.0 * 0.035) / (glob[(None, "_count")] + 20.0)

    # 2. Macro-region 90d fallback tier & quantiles
    macro = _window_sum_by_group(gold, gold, "macro_corridor", "order_purchase_timestamp", "order_delivered_customer_date", ["is_late", "is_refund_eligible"], [90])
    macro_late_90d = (macro[(90, "is_late")] + 30.0 * glob_late_prior) / (macro[(90, "_count")] + 30.0)
    macro_ref_90d = (macro[(90, "is_refund_eligible")] + 30.0 * glob_ref_prior) / (macro[(90, "_count")] + 30.0)
    g_p50, g_p90 = _window_quantiles_by_group(gold, gold, "_global_key", "order_purchase_timestamp", "order_delivered_customer_date", "actual_transit_days", 90, min_obs=10)
    m_p50, m_p90 = _window_quantiles_by_group(gold, gold, "macro_corridor", "order_purchase_timestamp", "order_delivered_customer_date", "actual_transit_days", 90, min_obs=10)
    g_p50, g_p90 = np.where(np.isnan(g_p50), 12.0, g_p50), np.where(np.isnan(g_p90), 22.0, g_p90)
    m_p50, m_p90 = np.where(np.isnan(m_p50), g_p50, m_p50), np.where(np.isnan(m_p90), g_p90, m_p90)

    # 3. State-pair corridor 30d & 90d stats + quantiles (WP2 >=30 fallback to macro-region)
    corr = _window_sum_by_group(gold, gold, "corridor_sk", "order_purchase_timestamp", "order_delivered_customer_date", ["is_late", "is_refund_eligible"], [30, 90])
    c_n30, c_n90 = corr[(30, "_count")], corr[(90, "_count")]
    gold["corridor_n_90d"] = c_n90
    gold["corridor_is_sparse"] = (c_n90 < 30).astype(int)
    gold["corridor_late_rate_90d_raw"] = np.where(c_n90 > 0, corr[(90, "is_late")] / np.maximum(c_n90, 1), np.nan)
    gold["corridor_late_rate_90d_shrunk"] = (corr[(90, "is_late")] + 30.0 * macro_late_90d) / (c_n90 + 30.0)
    gold["corridor_refund_rate_90d_shrunk"] = (corr[(90, "is_refund_eligible")] + 30.0 * macro_ref_90d) / (c_n90 + 30.0)
    gold["corridor_late_rate_30d_shrunk"] = (corr[(30, "is_late")] + 20.0 * gold["corridor_late_rate_90d_shrunk"]) / (c_n30 + 20.0)
    c_p50, c_p90 = _window_quantiles_by_group(gold, gold, "corridor_sk", "order_purchase_timestamp", "order_delivered_customer_date", "actual_transit_days", 90, min_obs=30)
    gold["corridor_transit_p50_90d"] = np.where(np.isnan(c_p50), m_p50, c_p50)
    gold["corridor_transit_p90_90d"] = np.where(np.isnan(c_p90), m_p90, c_p90)

    # 4. Destination state 30d & 90d
    dest = _window_sum_by_group(gold, gold, "customer_state", "order_purchase_timestamp", "order_delivered_customer_date", ["is_late"], [30, 90])
    gold["dest_state_late_rate_90d_shrunk"] = (dest[(90, "is_late")] + 30.0 * glob_late_prior) / (dest[(90, "_count")] + 30.0)
    gold["dest_state_late_rate_30d_shrunk"] = (dest[(30, "is_late")] + 20.0 * gold["dest_state_late_rate_90d_shrunk"]) / (dest[(30, "_count")] + 20.0)

    # 5. Seller 30/60/90d & all-time closed outcomes (WP2 cold-start m=20 shrinkage to corridor)
    sell = _window_sum_by_group(gold, gold, "lead_seller_id", "order_purchase_timestamp", "order_delivered_customer_date", ["is_late", "is_refund_eligible", "days_late"], [30, 60, 90, None])
    s_n30, s_n60, s_n90 = sell[(30, "_count")], sell[(60, "_count")], sell[(90, "_count")]
    gold["seller_n_30d"], gold["seller_n_60d"], gold["seller_n_90d"] = s_n30, s_n60, s_n90
    gold["seller_prior_delivered_all"] = sell[(None, "_count")]
    gold["seller_is_cold_start"] = (s_n90 < 20).astype(int)
    gold["seller_late_rate_90d_raw"] = np.where(s_n90 > 0, sell[(90, "is_late")] / np.maximum(s_n90, 1), np.nan)
    pr_l = gold["corridor_late_rate_90d_shrunk"].to_numpy()
    pr_r = gold["corridor_refund_rate_90d_shrunk"].to_numpy()
    gold["seller_late_rate_30d_shrunk"] = (sell[(30, "is_late")] + 20.0 * pr_l) / (s_n30 + 20.0)
    gold["seller_late_rate_60d_shrunk"] = (sell[(60, "is_late")] + 20.0 * pr_l) / (s_n60 + 20.0)
    gold["seller_late_rate_90d_shrunk"] = (sell[(90, "is_late")] + 20.0 * pr_l) / (s_n90 + 20.0)
    gold["seller_refund_rate_90d_shrunk"] = (sell[(90, "is_refund_eligible")] + 20.0 * pr_r) / (s_n90 + 20.0)
    gold["seller_mean_days_late_90d"] = (sell[(90, "days_late")] + 10.0 * (-11.0)) / (s_n90 + 10.0)

    # 6. Seller closed-handoff dispatch behavior (carrier_handoff_ts < purchase_ts)
    ho_hist = silver_all[
        (~silver_all["dq_chronology"]) & silver_all["order_delivered_carrier_date"].notna()
        & silver_all["seller_handoff_lag_days"].notna() & silver_all["lead_seller_id"].notna()
    ].copy()
    ho_hist["_is_late_handoff"] = (ho_hist["seller_handoff_lag_days"] > 0).astype(float)
    ho = _window_sum_by_group(gold, ho_hist, "lead_seller_id", "order_purchase_timestamp", "order_delivered_carrier_date", ["_is_late_handoff", "seller_handoff_lag_days"], [60])
    gold["seller_handoff_n_60d"] = ho[(60, "_count")]
    gold["seller_late_handoff_rate_60d"] = (ho[(60, "_is_late_handoff")] + 15.0 * 0.09) / (ho[(60, "_count")] + 15.0)
    gold["seller_mean_handoff_lag_60d"] = (ho[(60, "seller_handoff_lag_days")] + 15.0 * (-2.5)) / (ho[(60, "_count")] + 15.0)
    sla_p50, _ = _window_quantiles_by_group(gold, ho_hist[ho_hist["_past_handling_sla_days"].notna()], "lead_seller_id", "order_purchase_timestamp", "order_delivered_carrier_date", "_past_handling_sla_days", 90, min_obs=3)
    gold["seller_median_handling_sla_90d"] = np.where(np.isnan(sla_p50), 6.0, sla_p50)

    # 7. Exact PIT seller open backlog & surge + repeat buyer count + promise slack interactions
    bl_14d, ord_7d, ord_30d = _compute_seller_open_backlog(silver_all, gold, lookback_days=14)
    gold["seller_open_backlog_14d"], gold["seller_orders_last_7d"], gold["seller_orders_last_30d"] = bl_14d, ord_7d, ord_30d
    gold["seller_surge_ratio"] = ord_7d / (ord_30d / 4.2857 + 1.0)
    cust = _window_sum_by_group(gold, silver_all, "customer_unique_id", "order_purchase_timestamp", "order_purchase_timestamp", [], [None])
    gold["customer_prior_orders"] = cust[(None, "_count")]

    # 8. Overdue-undelivered pressure at checkout: orders whose promise expired in [t-30d, t)
    #    (due_ts = end of promised day) and that are still not delivered at t. Canceled orders
    #    are kept (no cancellation timestamp exists); only 'unavailable' is excluded, as in the backlog.
    od_src = silver_all[silver_all["order_status"] != "unavailable"].copy()
    od_src["_due_ts"] = od_src["promised_date"] + pd.Timedelta(days=1)
    od_src["_global_key"] = 1
    g_due, g_open = _window_open_count_by_group(gold, od_src, "_global_key", "_due_ts", "order_delivered_customer_date", 30)
    c_due, c_open = _window_open_count_by_group(gold, od_src, "corridor_sk", "_due_ts", "order_delivered_customer_date", 30)
    s_due, s_open = _window_open_count_by_group(
        gold, od_src[od_src["lead_seller_id"].notna()], "lead_seller_id", "_due_ts", "order_delivered_customer_date", 30
    )
    gold["global_due_n_30d"], gold["corridor_due_n_30d"], gold["seller_due_n_30d"] = g_due, c_due, s_due
    gold["global_overdue_rate_30d"] = (g_open + 20.0 * 0.05) / (g_due + 20.0)
    gold["corridor_overdue_open_30d"] = c_open
    gold["corridor_overdue_rate_30d_shrunk"] = (c_open + 30.0 * gold["global_overdue_rate_30d"]) / (c_due + 30.0)
    gold["seller_overdue_open_30d"] = s_open
    gold["seller_overdue_rate_30d_shrunk"] = (s_open + 20.0 * gold["corridor_overdue_rate_30d_shrunk"]) / (s_due + 20.0)

    gold["promise_slack_vs_p50"] = gold["promised_days"] - gold["corridor_transit_p50_90d"]
    gold["promise_slack_vs_p90"] = gold["promised_days"] - gold["corridor_transit_p90_90d"]
    gold["promise_ratio_vs_p90"] = gold["promised_days"] / (gold["corridor_transit_p90_90d"] + 1.0)

    return gold.drop(columns=["_global_key", "_past_handling_sla_days"])
