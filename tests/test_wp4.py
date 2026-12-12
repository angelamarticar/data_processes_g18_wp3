"""WP4 prototype: API vs replay consistency, fallback, explanations, simulation and reconciliation.

Needs the WP4 build (scripts/07_build_wp4_replay.py), which in turn needs Phases 1, 3 and 4.
"""

from __future__ import annotations

import json
import logging
from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from olist_wp3.config import CHECKOUT_CATEGORICAL_FEATURES, CHECKOUT_NUMERIC_FEATURES
from olist_wp3.explainability.shap_analysis import (
    exact_linear_shap_by_feature,
    linear_shap_from_encoded,
)
from olist_wp3.exploitation.logic import decision as decision_module
from olist_wp3.exploitation.logic.simulation import CONTROL, NOT_FLAGGED, TREATMENT
from olist_wp3.exploitation.settings import GOLD_DIR, RECONCILIATION_PATH, SEED

N_ORDERS = 50


def _read_gold(name: str) -> pd.DataFrame:
    path = GOLD_DIR / f"{name}.parquet"
    assert path.exists(), "Run scripts/07_build_wp4_replay.py before pytest."
    return pd.read_parquet(path)


@pytest.fixture(scope="module")
def fact_orders() -> pd.DataFrame:
    return _read_gold("fact_orders")


@pytest.fixture(scope="module")
def client():
    from olist_wp3.scalability.serving import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def engine(client):
    eng = client.app.state.decision_engine
    assert eng is not None, "Decision engine not loaded: run scripts/07_build_wp4_replay.py."
    return eng


def _sample(fact_orders: pd.DataFrame) -> pd.DataFrame:
    """50 random orders (seed 42), half from each Playbook so both branches are exercised."""
    rng = np.random.default_rng(SEED)
    parts = [
        grp.iloc[rng.choice(len(grp), N_ORDERS // 2, replace=False)]
        for _, grp in fact_orders.groupby("playbook", sort=True)
    ]
    return pd.concat(parts)


def test_score_endpoint_matches_replay(client, fact_orders):
    sample = _sample(fact_orders)
    assert set(sample["playbook"]) == {"A", "B"}
    for row in sample.itertuples():
        resp = client.post("/score", json={"order_id": row.order_id})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["playbook"] == row.playbook, row.order_id
        assert body["fallback_used"] is False
        assert body["risk_score"] == pytest.approx(row.risk_score, abs=1e-12)
        assert body["expected_loss"] == pytest.approx(row.expected_loss, abs=1e-9)
        assert body["policy_cutoff"] == pytest.approx(row.policy_cutoff, abs=1e-12)
        assert body["promised_date_adjusted"] == str(pd.Timestamp(row.promised_date_adjusted).date())
        assert [r["signal"] for r in body["top_reasons"]] == [r["signal"] for r in row.top_reasons]
        assert body["model_version"] == row.model_version


def test_fallback_without_cutoff_is_playbook_b(client, fact_orders, caplog):
    order_id = fact_orders.loc[fact_orders["playbook"] == "A", "order_id"].iloc[0]
    with caplog.at_level(logging.WARNING, logger=decision_module.logger.name):
        body = client.post("/score", json={"order_id": order_id, "score_date": "2019-01-01"}).json()
    assert body["playbook"] == "B"
    assert body["fallback_used"] is True
    assert body["fallback_reason"] == "no_policy_cutoff"
    assert body["policy_cutoff"] is None
    assert body["promised_date_adjusted"] == body["promised_date"]
    assert any("Fallback" in rec.message for rec in caplog.records)


def test_fallback_without_features_is_playbook_b(client):
    body = client.post("/score", json={"order_id": "not-in-the-feature-store"}).json()
    assert (body["playbook"], body["fallback_used"], body["fallback_reason"]) == ("B", True, "features_unavailable")
    assert body["risk_score"] is None


def test_fallback_on_feature_store_timeout(engine, fact_orders, monkeypatch):
    monkeypatch.setattr(decision_module, "FEATURE_STORE_TIMEOUT_MS", -1.0)
    order_id = fact_orders.loc[fact_orders["playbook"] == "A", "order_id"].iloc[0]
    dec = engine.decide(order_id)
    assert (dec.playbook, dec.fallback_used, dec.fallback_reason) == ("B", True, "feature_store_timeout")


def test_benchmark_endpoint_unchanged(client, fact_orders):
    row = fact_orders.iloc[0]
    body = client.post(f"/score/{row['order_id']}").json()
    assert set(body) == {"order_id", "p_late", "expected_loss"}
    assert body["p_late"] == pytest.approx(row["risk_score"], abs=1e-12)


def test_serving_shap_equals_wp3_exact_shap(engine):
    from olist_wp3.exploitation.data.sources import load_replay_inputs

    inputs = load_replay_inputs()
    target = inputs.oot.iloc[:300]
    idx = [engine.scoring.index[o] for o in target["order_id"]]
    phi_serving = linear_shap_from_encoded(engine.scoring.X[idx], engine.shap_ref)
    phi_wp3, base, _ = exact_linear_shap_by_feature(
        engine.scoring.pipeline, inputs.train, target, CHECKOUT_NUMERIC_FEATURES, CHECKOUT_CATEGORICAL_FEATURES
    )
    np.testing.assert_allclose(phi_serving, phi_wp3, rtol=0, atol=1e-10)
    assert engine.shap_ref.base_value == pytest.approx(base, abs=1e-12)


def test_ab_groups_split_flagged_orders_only(fact_orders):
    flagged = fact_orders["playbook"] == "A"
    assert set(fact_orders.loc[~flagged, "ab_group"]) == {NOT_FLAGGED}
    counts = fact_orders.loc[flagged, "ab_group"].value_counts()
    assert set(counts.index) == {TREATMENT, CONTROL}
    assert abs(counts[TREATMENT] - counts[CONTROL]) <= 1


def test_simulated_outcomes_differ_only_in_treatment(fact_orders):
    pairs = [("sim_is_late", "is_late"), ("sim_refund_amount_brl", "refund_amount_brl"),
             ("sim_review_score", "review_score")]
    changed = np.zeros(len(fact_orders), dtype=bool)
    for sim, obs in pairs:
        a, b = fact_orders[sim], fact_orders[obs]
        changed |= ~((a == b) | (a.isna() & b.isna())).to_numpy()
    assert changed.any()
    assert set(fact_orders.loc[changed, "ab_group"]) == {TREATMENT}
    assert not (fact_orders.loc[changed, "sim_is_late"].astype(bool)).any()


def test_decisions_log_matches_orders(fact_orders):
    decisions = _read_gold("fact_checkout_decisions")
    merged = fact_orders[["order_id", "playbook"]].merge(decisions, on="order_id", suffixes=("", "_dec"))
    assert len(merged) == len(fact_orders) == len(decisions)
    assert (merged["playbook"] == merged["playbook_dec"]).all()
    assert merged["fallback_used"].mean() < 0.01


def test_daily_cutoff_table_covers_replay(fact_orders):
    cutoffs = _read_gold("feat_policy_cutoff_daily")
    days = set(pd.to_datetime(fact_orders["purchase_ts"]).dt.date)
    assert days <= set(pd.to_datetime(cutoffs["cutoff_date"]).dt.date)
    assert cutoffs["policy_cutoff"].notna().all()
    assert (pd.to_datetime(cutoffs["window_end"]) - pd.to_datetime(cutoffs["window_start"])).dt.days.eq(30).all()


def test_replay_reconciles_with_phase4():
    assert RECONCILIATION_PATH.exists(), "Run scripts/07_build_wp4_replay.py before pytest."
    report = json.loads(RECONCILIATION_PATH.read_text(encoding="utf-8"))
    assert report["all_ok"] is True
    failed = [k for k, v in report.items() if isinstance(v, dict) and v.get("ok") is False]
    assert not failed, failed
    assert report["flag_rate_pct"]["replay"] == 10.58
    assert report["refund_capture_pct"]["replay"] == 44.69
    assert report["net_impact_brl_mo"]["replay"] == -5844.0
    assert report["orders_flagged_differently_vs_phase4_mask"]["replay"] == 0


def test_score_date_reads_that_days_cutoff(engine, fact_orders):
    cutoffs = _read_gold("feat_policy_cutoff_daily").set_index("cutoff_date")["policy_cutoff"]
    order_id = fact_orders["order_id"].iloc[0]
    day = date(2018, 7, 18)
    dec = engine.decide(order_id, score_date=day)
    assert dec.cutoff_date == day
    assert dec.policy_cutoff == pytest.approx(float(cutoffs[day]), abs=1e-12)
