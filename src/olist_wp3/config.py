"""Central configuration: paths, temporal splits, business parameters, and feature schemas."""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd

# Project directory hierarchy (standalone portable)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
FALLBACK_ZIP_CANDIDATES: tuple[Path, ...] = (
    RAW_DATA_DIR / "archive.zip",
    RAW_DATA_DIR / "data.zip",
    DATA_DIR / "data.zip",
    PROJECT_ROOT / "data.zip",
)
GOLD_PATH = DATA_DIR / "gold_orders_pit.parquet"
UNLABELLED_PATH = DATA_DIR / "silver_orders_unlabelled.parquet"
OUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = PROJECT_ROOT / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Expected raw Olist CSV filenames inside data/raw/
RAW_CSV_FILES: dict[str, str] = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "geo": "olist_geolocation_dataset.csv",
    "cat_trans": "product_category_name_translation.csv",
}

# Spatial bounds & Brazilian IBGE macro-regions (WP2 Silver rules)
BR_LAT_MIN, BR_LAT_MAX = -33.75, 5.27
BR_LNG_MIN, BR_LNG_MAX = -73.99, -34.79

STATE_TO_REGION: dict[str, str] = {
    "AC": "Norte", "AM": "Norte", "AP": "Norte", "PA": "Norte",
    "RO": "Norte", "RR": "Norte", "TO": "Norte",
    "AL": "Nordeste", "BA": "Nordeste", "CE": "Nordeste", "MA": "Nordeste",
    "PB": "Nordeste", "PE": "Nordeste", "PI": "Nordeste", "RN": "Nordeste",
    "SE": "Nordeste",
    "DF": "Centro-Oeste", "GO": "Centro-Oeste", "MS": "Centro-Oeste", "MT": "Centro-Oeste",
    "ES": "Sudeste", "MG": "Sudeste", "RJ": "Sudeste", "SP": "Sudeste",
    "PR": "Sul", "RS": "Sul", "SC": "Sul",
}

EXTRA_CATEGORY_TRANSLATIONS: dict[str, str] = {
    "pc_gamer": "pc_gamer",
    "portateis_cozinha_e_preparadores_de_alimentos_e_bebidas": "portable_kitchen_food_preparers",
}

# Temporal validation cutoffs (Phase 3 & 5)
TRAIN_START = pd.Timestamp("2017-01-01")
VAL_START = pd.Timestamp("2018-04-01")
TEST_START = pd.Timestamp("2018-06-01")
ROLLING_EVAL_MONTHS: list[str] = [
    "2017-11", "2017-12", "2018-01", "2018-02", "2018-03",
    "2018-04", "2018-05", "2018-06", "2018-07", "2018-08",
]

# Business & infrastructure parameters (aligned with WP1, WP2, and Phase 2)
BASE_ALPHA = 0.50                   # Playbook A delay resolution rate
OPS_ALERT_COST_BRL = 0.50           # Automated seller alert + buyer comms cost per flagged order
OLIST_TAKE_RATE = 0.15              # Marketplace commission rate on order price
BASE_CONV_DROP = 0.015              # Conservative relative checkout conversion drop (1.5%)
NEG_REVIEW_DELTA = 0.5315           # Verified H1 delta (62.42% late - 9.27% on-time)
PROD_ORDERS_PER_MONTH = 150_000     # WP2 production baseline (5,000 orders/day * 30d)
AWS_PLATFORM_COST_BRL_MO = 3_100.0  # WP2 AWS platform baseline (~US$ 580/month)
FLAG_CAPACITY_FRAC = 0.10           # WP1 Playbook A capacity: ~10% of checkout orders
TRAILING_CUTOFF_WINDOW_DAYS = 30    # Daily checkout cutoff (00:00 snapshot) = p90 of scores purchased in [d-30d, d)

# Auditable checkout-safe feature schema (75 numeric + 6 categorical = 81)
CHECKOUT_NUMERIC_FEATURES: list[str] = [
    "total_price_brl", "freight_value_brl", "gmv_brl", "freight_to_price_ratio",
    "total_weight_g", "log_total_weight_g", "total_volume_cm3", "log_total_volume_cm3",
    "max_item_dim_cm", "freight_per_kg", "n_items", "n_sellers", "n_products",
    "lead_product_photos_qty", "lead_product_desc_len", "has_zero_freight",
    "is_boleto", "payment_installments_max", "n_payment_methods",
    "haversine_km", "log_haversine_km", "freight_per_100km", "is_interstate",
    "same_macro_region", "same_zip_prefix3", "is_geo_state_fallback",
    "promised_days", "promised_business_days", "n_br_holidays_in_promise",
    "purchase_month", "purchase_dow", "purchase_hour", "is_weekend", "is_month_end",
    "is_black_friday_week", "is_christmas_peak", "is_carnival_window",
    "customer_prior_orders",
    "seller_n_30d", "seller_n_60d", "seller_n_90d", "seller_prior_delivered_all",
    "seller_is_cold_start", "seller_late_rate_30d_shrunk", "seller_late_rate_60d_shrunk",
    "seller_late_rate_90d_shrunk", "seller_refund_rate_90d_shrunk", "seller_mean_days_late_90d",
    "seller_handoff_n_60d", "seller_late_handoff_rate_60d", "seller_mean_handoff_lag_60d",
    "seller_median_handling_sla_90d", "seller_open_backlog_14d", "seller_orders_last_7d",
    "seller_orders_last_30d", "seller_surge_ratio",
    "seller_overdue_open_30d", "seller_overdue_rate_30d_shrunk",
    "corridor_n_90d", "corridor_is_sparse", "corridor_late_rate_30d_shrunk",
    "corridor_late_rate_90d_shrunk", "corridor_refund_rate_90d_shrunk",
    "corridor_transit_p50_90d", "corridor_transit_p90_90d",
    "dest_state_late_rate_30d_shrunk", "dest_state_late_rate_90d_shrunk",
    "corridor_overdue_open_30d", "corridor_overdue_rate_30d_shrunk",
    "global_late_rate_30d", "global_refund_rate_30d", "global_overdue_rate_30d",
    "promise_slack_vs_p50", "promise_slack_vs_p90", "promise_ratio_vs_p90",
]

CHECKOUT_CATEGORICAL_FEATURES: list[str] = [
    "primary_payment_type", "lead_product_category",
    "seller_state", "customer_state", "corridor_sk", "macro_corridor",
]

ALL_CHECKOUT_FEATURES: list[str] = CHECKOUT_NUMERIC_FEATURES + CHECKOUT_CATEGORICAL_FEATURES

POST_CHECKOUT_FORBIDDEN_COLUMNS: set[str] = {
    "order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date",
    "max_shipping_limit_date", "seller_handoff_lag_days", "actual_transit_days",
    "carrier_transit_days", "days_late", "is_late", "is_late_ts", "is_refund_eligible",
    "refund_amount_brl", "review_score", "review_comment_title", "review_comment_message",
    "review_creation_date", "review_answer_timestamp",
}

# 12 Collinear-Free Operational Risk Signals (exact partition of all 81 features for SHAP)
SIGNAL_GROUPS: list[tuple[str, str, list[str]]] = [
    ("Promise Window & Corridor Slack", "Promise & Calendar", [
        "promised_days", "promised_business_days", "promise_slack_vs_p50",
        "promise_slack_vs_p90", "promise_ratio_vs_p90",
    ]),
    ("Corridor & State Delay History (30-90d)", "Corridor & Route", [
        "corridor_n_90d", "corridor_is_sparse", "corridor_late_rate_30d_shrunk",
        "corridor_late_rate_90d_shrunk", "corridor_refund_rate_90d_shrunk",
        "corridor_transit_p50_90d", "corridor_transit_p90_90d",
        "dest_state_late_rate_30d_shrunk", "dest_state_late_rate_90d_shrunk",
        "corridor_overdue_open_30d", "corridor_overdue_rate_30d_shrunk",
    ]),
    ("Origin-Destination Route & States", "Corridor & Route", [
        "seller_state", "customer_state", "corridor_sk", "macro_corridor",
        "is_interstate", "same_macro_region", "same_zip_prefix3", "is_geo_state_fallback",
    ]),
    ("Shipment Distance (Haversine km)", "Corridor & Route", [
        "haversine_km", "log_haversine_km",
    ]),
    ("Seller Delay History (30-90d)", "Seller Performance", [
        "seller_late_rate_30d_shrunk", "seller_late_rate_60d_shrunk",
        "seller_late_rate_90d_shrunk", "seller_refund_rate_90d_shrunk",
        "seller_mean_days_late_90d",
    ]),
    ("Seller Dispatch Lag & Handling SLA", "Seller Performance", [
        "seller_handoff_n_60d", "seller_late_handoff_rate_60d",
        "seller_mean_handoff_lag_60d", "seller_median_handling_sla_90d",
    ]),
    ("Seller Live Backlog & Volume Surge", "Seller Performance", [
        "seller_n_30d", "seller_n_60d", "seller_n_90d", "seller_prior_delivered_all",
        "seller_is_cold_start", "seller_open_backlog_14d",
        "seller_orders_last_7d", "seller_orders_last_30d", "seller_surge_ratio",
        "seller_overdue_open_30d", "seller_overdue_rate_30d_shrunk",
    ]),
    ("Parcel Weight, Volume & Freight", "Parcel & Basket", [
        "freight_value_brl", "freight_to_price_ratio", "total_weight_g", "log_total_weight_g",
        "total_volume_cm3", "log_total_volume_cm3", "max_item_dim_cm",
        "freight_per_kg", "freight_per_100km", "has_zero_freight",
    ]),
    ("Basket Composition & Product Category", "Parcel & Basket", [
        "total_price_brl", "gmv_brl", "n_items", "n_sellers", "n_products",
        "lead_product_category", "lead_product_photos_qty", "lead_product_desc_len",
    ]),
    ("Calendar Seasonality & BR Holidays", "Promise & Calendar", [
        "n_br_holidays_in_promise", "purchase_month", "purchase_dow", "purchase_hour",
        "is_weekend", "is_month_end", "is_black_friday_week",
        "is_christmas_peak", "is_carnival_window",
    ]),
    ("Platform 30d Delay Climate", "Macro Climate", [
        "global_late_rate_30d", "global_refund_rate_30d", "global_overdue_rate_30d",
    ]),
    ("Payment Method (Boleto / Installments)", "Payment & Buyer", [
        "is_boleto", "primary_payment_type", "payment_installments_max",
        "n_payment_methods", "customer_prior_orders",
    ]),
]


def ensure_utf8_stdout() -> None:
    """Prevent UnicodeEncodeError on Windows terminals when printing stars or accents."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
