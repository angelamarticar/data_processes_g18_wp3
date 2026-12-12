"""
Automated WP2 Data Quality & WP3 Anti-Leakage Point-in-Time Test Suite.

Five verification gates:
  1. Population & WP1/WP2 target counts (96,470 labelled + 2,971 quarantined = 99,441).
  2. WP2 Silver quality rules (valid weights, non-null categories/coordinates, finite features).
  3. Strict checkout feature boundary (0 forbidden post-checkout columns in X).
  4. SHAP signal groups form an exact partition of the 81 checkout features.
  5. Brute-force PIT oracle on 50 random orders proving vectorized rolling stats, backlog and
     overdue-undelivered counts (seller, corridor, global) strictly use information known at
     purchase time t, with zero future leakage.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from olist_wp3.business.economics import (
    cutoff_col,
    daily_trailing_cutoffs,
    trailing_cutoffs,
    trailing_quantile_cutoffs,
)
from olist_wp3.config import (
    ALL_CHECKOUT_FEATURES,
    CHECKOUT_CATEGORICAL_FEATURES,
    CHECKOUT_NUMERIC_FEATURES,
    GOLD_PATH,
    OUT_DIR,
    POST_CHECKOUT_FORBIDDEN_COLUMNS,
    SIGNAL_GROUPS,
    TRAILING_CUTOFF_WINDOW_DAYS,
    UNLABELLED_PATH,
)

AUDIT_PATH = OUT_DIR / "phase1_gold_audit.json"


@pytest.fixture(scope="module")
def gold_df() -> pd.DataFrame:
    assert GOLD_PATH.exists(), "Run scripts/01_build_gold_pit_dataset.py before pytest."
    return pd.read_parquet(GOLD_PATH)


@pytest.fixture(scope="module")
def unlabelled_df() -> pd.DataFrame:
    assert UNLABELLED_PATH.exists(), "Run scripts/01_build_gold_pit_dataset.py before pytest."
    return pd.read_parquet(UNLABELLED_PATH)


@pytest.fixture(scope="module")
def audit() -> dict:
    return json.loads(AUDIT_PATH.read_text(encoding="utf-8"))


def test_population_and_wp1_wp2_targets(gold_df: pd.DataFrame, unlabelled_df: pd.DataFrame, audit: dict) -> None:
    """Population counts and targets reconcile with WP1/WP2 baselines."""
    assert len(gold_df) == 96_470
    assert len(unlabelled_df) == 2_971
    assert len(gold_df) + len(unlabelled_df) == 99_441
    assert gold_df["order_id"].is_unique and gold_df["order_id"].notna().all()

    assert int(gold_df["is_late"].sum()) == 6_534
    assert int(gold_df["is_late_ts"].sum()) == 7_826
    assert int(gold_df["is_refund_eligible"].sum()) == 4_664
    assert abs(float(gold_df["refund_amount_brl"].sum()) - 120_869.13) < 5.0
    assert abs(audit["avg_refund_brl"] - 25.92) < 0.05

    assert ((gold_df["days_late"] > 0).astype(int) == gold_df["is_late"]).all()
    assert ((gold_df["days_late"] > 3).astype(int) == gold_df["is_refund_eligible"]).all()


def test_wp2_silver_quality_gates(gold_df: pd.DataFrame) -> None:
    """WP2 physical, spatial, and completeness gates hold across all 81 features."""
    assert (gold_df["total_weight_g"] > 0).all()
    assert (gold_df["freight_value_brl"] >= 0).all()
    assert (gold_df["n_items"] >= 1).all() and (gold_df["n_sellers"] >= 1).all()
    assert (gold_df["haversine_km"] >= 0).all() and (gold_df["promised_days"] >= 1).all()

    for col in CHECKOUT_NUMERIC_FEATURES:
        assert gold_df[col].notna().all(), f"NaN in numeric feature: {col}"
        assert np.isfinite(gold_df[col].to_numpy()).all(), f"Non-finite value in {col}"
    for col in CHECKOUT_CATEGORICAL_FEATURES:
        assert gold_df[col].notna().all(), f"NaN in categorical feature: {col}"


def test_strict_checkout_feature_boundary() -> None:
    """Zero post-checkout or target columns appear in the checkout feature list."""
    selected = set(ALL_CHECKOUT_FEATURES)
    assert selected.isdisjoint(POST_CHECKOUT_FORBIDDEN_COLUMNS)
    assert {"max_shipping_limit_date", "shipping_limit_date", "order_approved_at"}.isdisjoint(selected)


def test_signal_groups_partition_features() -> None:
    """Every checkout feature belongs to exactly one SHAP signal group (Phase 5 grouping)."""
    grouped = [col for _, _, cols in SIGNAL_GROUPS for col in cols]
    assert len(grouped) == len(set(grouped)), "A feature appears in more than one signal group"
    assert set(grouped) == set(ALL_CHECKOUT_FEATURES)


def test_pit_rolling_features_match_bruteforce_oracle(
    gold_df: pd.DataFrame, unlabelled_df: pd.DataFrame
) -> None:
    """Brute-force oracle on 50 sampled orders proving exact PIT equivalence and zero leakage."""
    rng = np.random.default_rng(42)
    sample_indices = rng.choice(len(gold_df), size=50, replace=False)

    silver_all = pd.concat([gold_df, unlabelled_df], ignore_index=True)
    backlog_src = silver_all[silver_all["lead_seller_id"].notna() & (silver_all["order_status"] != "unavailable")]
    overdue_src = silver_all[silver_all["order_status"] != "unavailable"]
    overdue_due = overdue_src["promised_date"] + pd.Timedelta(days=1)
    overdue_deliv = overdue_src["order_delivered_customer_date"]

    for idx in sample_indices:
        row = gold_df.iloc[idx]
        t, seller, corridor = row["order_purchase_timestamp"], row["lead_seller_id"], row["corridor_sk"]

        # 1. Seller 90d strictly closed outcomes (delivered_ts < t)
        s_hist = gold_df[
            (gold_df["lead_seller_id"] == seller)
            & (gold_df["order_delivered_customer_date"] < t)
            & (gold_df["order_delivered_customer_date"] >= t - pd.Timedelta(days=90))
        ]
        assert int(row["seller_n_90d"]) == len(s_hist)
        assert row["order_id"] not in set(s_hist["order_id"])
        if len(s_hist) > 0:
            assert np.isclose(row["seller_late_rate_90d_raw"], s_hist["is_late"].mean(), rtol=1e-9)

        # 2. Corridor 90d strictly closed outcomes
        c_hist = gold_df[
            (gold_df["corridor_sk"] == corridor)
            & (gold_df["order_delivered_customer_date"] < t)
            & (gold_df["order_delivered_customer_date"] >= t - pd.Timedelta(days=90))
        ]
        assert int(row["corridor_n_90d"]) == len(c_hist)

        # 3. Seller 14d open backlog & 7d incoming orders at checkout timestamp t
        b_mask = (
            (backlog_src["lead_seller_id"] == seller)
            & (backlog_src["order_purchase_timestamp"] < t)
            & (backlog_src["order_purchase_timestamp"] >= t - pd.Timedelta(days=14))
            & (backlog_src["order_delivered_carrier_date"].isna() | (backlog_src["order_delivered_carrier_date"] > t))
        )
        assert int(row["seller_open_backlog_14d"]) == int(b_mask.sum())

        v7_mask = (
            (backlog_src["lead_seller_id"] == seller)
            & (backlog_src["order_purchase_timestamp"] < t)
            & (backlog_src["order_purchase_timestamp"] >= t - pd.Timedelta(days=7))
        )
        assert int(row["seller_orders_last_7d"]) == int(v7_mask.sum())

        v30_mask = (
            (backlog_src["lead_seller_id"] == seller)
            & (backlog_src["order_purchase_timestamp"] < t)
            & (backlog_src["order_purchase_timestamp"] >= t - pd.Timedelta(days=30))
        )
        assert int(row["seller_orders_last_30d"]) == int(v30_mask.sum())

        # 4. Overdue-undelivered orders at t: promise expired in [t-30d, t), not delivered by t
        in_window = (overdue_due >= t - pd.Timedelta(days=30)) & (overdue_due < t)
        still_open = overdue_deliv.isna() | (overdue_deliv > t)
        oracle = {}
        for level, grp_mask in (
            ("global", pd.Series(True, index=overdue_src.index)),
            ("corridor", overdue_src["corridor_sk"] == corridor),
            ("seller", overdue_src["lead_seller_id"] == seller),
        ):
            due_mask = grp_mask & in_window
            open_mask = due_mask & still_open
            assert int(row[f"{level}_due_n_30d"]) == int(due_mask.sum())
            assert row["order_id"] not in set(overdue_src.loc[open_mask, "order_id"])
            assert (overdue_src.loc[open_mask, "order_purchase_timestamp"] < t).all()
            oracle[level] = (int(due_mask.sum()), int(open_mask.sum()))

        assert int(row["corridor_overdue_open_30d"]) == oracle["corridor"][1]
        assert int(row["seller_overdue_open_30d"]) == oracle["seller"][1]

        g_due, g_open = oracle["global"]
        c_due, c_open = oracle["corridor"]
        s_due, s_open = oracle["seller"]
        g_rate = (g_open + 20.0 * 0.05) / (g_due + 20.0)
        c_rate = (c_open + 30.0 * g_rate) / (c_due + 30.0)
        s_rate = (s_open + 20.0 * c_rate) / (s_due + 20.0)
        assert np.isclose(row["global_overdue_rate_30d"], g_rate, rtol=1e-9)
        assert np.isclose(row["corridor_overdue_rate_30d_shrunk"], c_rate, rtol=1e-9)
        assert np.isclose(row["seller_overdue_rate_30d_shrunk"], s_rate, rtol=1e-9)


def _load_cutoff_stream(kind: str) -> tuple[pd.DataFrame, pd.DataFrame, str, str | None]:
    """(evaluation orders, seed orders, score column, model-month group column) as used in Phase 4."""
    if kind == "oot_test":
        path = OUT_DIR / "test_predictions.parquet"
        assert path.exists(), "Run scripts/03_train_compare_models.py before pytest."
        preds = pd.read_parquet(path)
        val = preds[preds["split"] == "validation"].reset_index(drop=True)
        oot = preds[preds["split"] == "oot_test"].reset_index(drop=True)
        for d in (val, oot):
            d["ev_score"] = d["prob_late_winner_platt"] * d["freight_value_brl"]
        return oot, val, "ev_score", None
    roll_path, seed_path = OUT_DIR / "rolling_cv_predictions.parquet", OUT_DIR / "rolling_cv_seed_scores.parquet"
    assert roll_path.exists() and seed_path.exists(), "Run scripts/03_train_compare_models.py before pytest."
    roll, seed = pd.read_parquet(roll_path), pd.read_parquet(seed_path)
    for d in (roll, seed):
        d["ev_score"] = d["rolling_lr_prob"] * d["freight_value_brl"]
    return roll, seed, "ev_score", "ym"


@pytest.mark.parametrize("kind", ["oot_test", "rolling_10m"])
def test_trailing_cutoff_uses_only_past_purchases(kind: str) -> None:
    """Brute-force oracle on 50 orders: the cutoff of day d uses only orders purchased in [d-30d, d)."""
    eval_df, seed_df, score_col, group_col = _load_cutoff_stream(kind)
    q = 0.90
    window = pd.Timedelta(days=TRAILING_CUTOFF_WINDOW_DAYS)
    vectorized = trailing_cutoffs(eval_df, score_col, seed_df, [q], group_col=group_col)[:, 0]
    table = daily_trailing_cutoffs(eval_df, score_col, seed_df, [q], group_col=group_col)
    keys = ["cutoff_date"] if group_col is None else [group_col, "cutoff_date"]
    table_lookup = table.set_index(keys)[cutoff_col(q)]
    eval_day = eval_df["order_purchase_timestamp"].dt.normalize()

    rng = np.random.default_rng(42)
    for idx in rng.choice(len(eval_df), size=50, replace=False):
        row = eval_df.iloc[idx]
        t = row["order_purchase_timestamp"]
        d = t.normalize()

        if group_col is None:
            stream = pd.concat([seed_df, eval_df], ignore_index=True)
            same_day = (eval_day == d).to_numpy()
            key = d
        else:
            g = row[group_col]
            stream = pd.concat([seed_df[seed_df[group_col] == g], eval_df[eval_df[group_col] == g]], ignore_index=True)
            same_day = ((eval_day == d) & (eval_df[group_col] == g)).to_numpy()
            key = (g, d)

        # 1. Brute force: p90 over orders purchased in [d-30d, d) with plain boolean filtering
        pool = stream[(stream["order_purchase_timestamp"] >= d - window) & (stream["order_purchase_timestamp"] < d)]
        assert len(pool) > 0
        assert (pool["order_purchase_timestamp"] < d).all()
        assert row["order_id"] not in set(pool["order_id"])
        oracle = float(np.quantile(pool[score_col].to_numpy(dtype=float), q))
        assert np.isclose(vectorized[idx], oracle, rtol=1e-12, atol=0.0)

        # 2. Seeding works: the window already starts within a day of d-30d
        assert pool["order_purchase_timestamp"].min() < d - window + pd.Timedelta(days=1)

        # 3. Counterfactual: scrambling every score purchased from 00:00 of day d onwards (earlier
        #    same-day orders, the order itself and every later order) leaves the cutoff unchanged.
        ts = stream["order_purchase_timestamp"].to_numpy()
        sc = stream[score_col].to_numpy(dtype=float).copy()
        future = ts >= np.datetime64(d)
        sc[future] = rng.uniform(0.0, 1e3, size=int(future.sum()))
        perturbed = trailing_quantile_cutoffs(ts, sc, np.array([d], dtype="datetime64[ns]"), [q])[0, 0]
        assert perturbed == vectorized[idx]

        # 4. Daily snapshot: every order of the same day and stream shares the cutoff of the daily table
        assert np.all(vectorized[same_day] == vectorized[idx])
        assert table_lookup.loc[key] == vectorized[idx]

        # 5. Flag decision is exactly score > cutoff
        assert (row[score_col] > vectorized[idx]) == (row[score_col] > oracle)
