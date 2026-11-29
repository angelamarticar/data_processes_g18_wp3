"""Phase 1 CLI runner: build Silver quarantine & strict PIT Gold dataset from data/raw/."""

from __future__ import annotations

import json

from olist_wp3.config import (
    ALL_CHECKOUT_FEATURES,
    CHECKOUT_CATEGORICAL_FEATURES,
    CHECKOUT_NUMERIC_FEATURES,
    DATA_DIR,
    GOLD_PATH,
    OUT_DIR,
    POST_CHECKOUT_FORBIDDEN_COLUMNS,
    UNLABELLED_PATH,
    ensure_utf8_stdout,
)
from olist_wp3.data import attach_pit_features, build_silver_orders, load_raw_tables


def run_phase1() -> dict:
    ensure_utf8_stdout()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    raw, source_used = load_raw_tables()
    print(f"[Phase 1] Loaded 9 raw Olist tables from: {source_used}")

    silver_all, audit = build_silver_orders(raw)
    unlabelled = silver_all[~silver_all["is_labelled"]].drop(columns=["_past_handling_sla_days"])
    unlabelled.to_parquet(UNLABELLED_PATH, index=False)

    gold = attach_pit_features(silver_all)

    overlap = set(ALL_CHECKOUT_FEATURES) & POST_CHECKOUT_FORBIDDEN_COLUMNS
    if overlap:
        raise RuntimeError(f"LEAKAGE DETECTED in feature list: {overlap}")

    gold.to_parquet(GOLD_PATH, index=False)

    audit.update({
        "raw_source_used": source_used,
        "gold_rows": int(len(gold)),
        "is_late_count": int(gold["is_late"].sum()),
        "is_late_rate": round(float(gold["is_late"].mean()), 6),
        "is_late_ts_count": int(gold["is_late_ts"].sum()),
        "is_late_ts_rate": round(float(gold["is_late_ts"].mean()), 6),
        "is_refund_eligible_count": int(gold["is_refund_eligible"].sum()),
        "is_refund_eligible_rate": round(float(gold["is_refund_eligible"].mean()), 6),
        "total_refund_brl": round(float(gold["refund_amount_brl"].sum()), 2),
        "avg_refund_brl": round(float(gold.loc[gold["is_refund_eligible"] == 1, "refund_amount_brl"].mean()), 2),
        "n_checkout_numeric_features": len(CHECKOUT_NUMERIC_FEATURES),
        "n_checkout_categorical_features": len(CHECKOUT_CATEGORICAL_FEATURES),
        "checkout_numeric_features": CHECKOUT_NUMERIC_FEATURES,
        "checkout_categorical_features": CHECKOUT_CATEGORICAL_FEATURES,
        "forbidden_post_checkout_columns": sorted(POST_CHECKOUT_FORBIDDEN_COLUMNS),
    })

    monthly = (
        gold.assign(ym=gold["order_purchase_timestamp"].dt.to_period("M").astype(str))
        .groupby("ym")
        .agg(
            n_orders=("order_id", "count"),
            late_rate=("is_late", "mean"),
            refund_rate=("is_refund_eligible", "mean"),
            avg_promised_days=("promised_days", "mean"),
            avg_actual_days=("actual_transit_days", "mean"),
            refund_brl=("refund_amount_brl", "sum"),
        )
        .reset_index()
    )
    monthly.to_csv(OUT_DIR / "monthly_regime_summary.csv", index=False)
    (OUT_DIR / "phase1_gold_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(
        f"  -> Gold PIT: {len(gold):,} rows x {gold.shape[1]} cols | Quarantined: {len(unlabelled):,}\n"
        f"  -> is_late={audit['is_late_count']:,} ({audit['is_late_rate']*100:.2f}%), "
        f"is_refund={audit['is_refund_eligible_count']:,} ({audit['is_refund_eligible_rate']*100:.2f}%), "
        f"Refunds=R$ {audit['total_refund_brl']:,.2f}"
    )
    return audit


if __name__ == "__main__":
    run_phase1()
