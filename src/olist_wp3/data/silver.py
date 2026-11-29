"""WP2 deterministic Silver entity curation, cleaning, geolocation, and quality flags."""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from olist_wp3.config import (
    BR_LAT_MAX,
    BR_LAT_MIN,
    BR_LNG_MAX,
    BR_LNG_MIN,
    EXTRA_CATEGORY_TRANSLATIONS,
    STATE_TO_REGION,
)


def haversine_km_vec(
    lat1: np.ndarray, lng1: np.ndarray, lat2: np.ndarray, lng2: np.ndarray
) -> np.ndarray:
    """Vectorized great-circle distance in kilometers."""
    r = 6371.0088
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = np.radians(lat2 - lat1), np.radians(lng2 - lng1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlmb / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def clean_products(products: pd.DataFrame, cat_trans: pd.DataFrame) -> pd.DataFrame:
    """Apply WP2 product rules: category translation + physical range imputation."""
    prod = products.copy()
    trans_map = dict(zip(cat_trans["product_category_name"], cat_trans["product_category_name_english"]))
    trans_map.update(EXTRA_CATEGORY_TRANSLATIONS)

    prod["product_category_english"] = (
        prod["product_category_name"].map(trans_map).fillna(prod["product_category_name"]).fillna("unknown")
    )

    invalid_weight = (
        prod["product_weight_g"].isna()
        | (prod["product_weight_g"] <= 0)
        | (prod["product_weight_g"] > 50_000)
    )
    prod["dq_weight_imputed"] = invalid_weight
    prod["dq_weight_low_lt10g"] = (
        prod["product_weight_g"].notna() & (prod["product_weight_g"] > 0) & (prod["product_weight_g"] < 10)
    )

    prod.loc[invalid_weight, "product_weight_g"] = np.nan
    for dim_col in ["product_length_cm", "product_height_cm", "product_width_cm"]:
        prod.loc[prod[dim_col] <= 0, dim_col] = np.nan

    for col in ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]:
        cat_med = prod.groupby("product_category_english")[col].transform("median")
        prod[col] = prod[col].fillna(cat_med).fillna(prod[col].median())

    prod["product_volume_cm3"] = prod["product_length_cm"] * prod["product_height_cm"] * prod["product_width_cm"]
    prod["product_max_dim_cm"] = prod[["product_length_cm", "product_height_cm", "product_width_cm"]].max(axis=1)
    prod["product_photos_qty"] = prod["product_photos_qty"].fillna(0)
    prod["product_description_lenght"] = prod["product_description_lenght"].fillna(0)
    return prod


def build_geo_centroids(geo: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Collapse 1M+ raw coordinates inside Brazil bounding box into median zip centroids."""
    in_br = geo["geolocation_lat"].between(BR_LAT_MIN, BR_LAT_MAX) & geo["geolocation_lng"].between(
        BR_LNG_MIN, BR_LNG_MAX
    )
    geo_br = geo.loc[in_br]
    zip_cent = geo_br.groupby("geolocation_zip_code_prefix", as_index=False).agg(
        zip_lat=("geolocation_lat", "median"), zip_lng=("geolocation_lng", "median")
    )
    state_cent = geo_br.groupby("geolocation_state", as_index=False).agg(
        state_lat=("geolocation_lat", "median"), state_lng=("geolocation_lng", "median")
    )
    stats = {
        "raw_geo_rows": int(len(geo)),
        "in_brazil_rows": int(len(geo_br)),
        "out_of_brazil_rows": int((~in_br).sum()),
        "zip_prefixes_in_brazil": int(len(zip_cent)),
    }
    return zip_cent, state_cent, stats


def build_silver_orders(raw: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    """Assemble order-grain Silver table strictly following WP2 cleaning and flag rules."""
    orders = raw["orders"].copy()
    for col in [
        "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
        "order_delivered_customer_date", "order_estimated_delivery_date",
    ]:
        orders[col] = pd.to_datetime(orders[col])

    orders["purchase_date"] = orders["order_purchase_timestamp"].dt.normalize()
    orders["promised_date"] = orders["order_estimated_delivery_date"].dt.normalize()
    orders["delivered_date"] = orders["order_delivered_customer_date"].dt.normalize()
    orders["is_labelled"] = (orders["order_status"] == "delivered") & orders["order_delivered_customer_date"].notna()

    # Chronology & status quality flags
    orders["dq_missing_approval"] = orders["order_approved_at"].isna()
    orders["dq_handoff_before_approval"] = (
        orders["order_delivered_carrier_date"].notna()
        & orders["order_approved_at"].notna()
        & (orders["order_delivered_carrier_date"] < orders["order_approved_at"])
    )
    orders["dq_handoff_before_purchase"] = (
        orders["order_delivered_carrier_date"].notna()
        & (orders["order_delivered_carrier_date"] < orders["order_purchase_timestamp"])
    )
    orders["dq_delivered_before_handoff"] = (
        orders["order_delivered_customer_date"].notna()
        & orders["order_delivered_carrier_date"].notna()
        & (orders["order_delivered_customer_date"] < orders["order_delivered_carrier_date"])
    )
    orders["dq_chronology"] = (
        orders["dq_handoff_before_approval"]
        | orders["dq_handoff_before_purchase"]
        | orders["dq_delivered_before_handoff"]
    )
    orders["dq_status_date_mismatch"] = (
        ((orders["order_status"] == "delivered") & orders["order_delivered_customer_date"].isna())
        | ((orders["order_status"] != "delivered") & orders["order_delivered_customer_date"].notna())
    )

    # Targets & post-outcome columns (null for unlabelled orders)
    orders["days_late"] = np.where(orders["is_labelled"], (orders["delivered_date"] - orders["promised_date"]).dt.days, np.nan)
    orders["is_late"] = np.where(orders["is_labelled"], (orders["days_late"] > 0).astype(float), np.nan)
    orders["is_late_ts"] = np.where(
        orders["is_labelled"],
        (orders["order_delivered_customer_date"] > orders["order_estimated_delivery_date"]).astype(float),
        np.nan,
    )
    orders["is_refund_eligible"] = np.where(orders["is_labelled"], (orders["days_late"] > 3).astype(float), np.nan)
    orders["actual_transit_days"] = np.where(
        orders["is_labelled"],
        (orders["order_delivered_customer_date"] - orders["order_purchase_timestamp"]).dt.total_seconds() / 86400.0,
        np.nan,
    )
    valid_ct = orders["is_labelled"] & (~orders["dq_chronology"]) & orders["order_delivered_carrier_date"].notna()
    orders["carrier_transit_days"] = np.where(
        valid_ct,
        (orders["order_delivered_customer_date"] - orders["order_delivered_carrier_date"]).dt.total_seconds() / 86400.0,
        np.nan,
    )

    # Items -> Order grain (lead seller = merchant of highest-value item)
    prod = clean_products(raw["products"], raw["cat_trans"])
    items = raw["items"].copy()
    items["shipping_limit_date"] = pd.to_datetime(items["shipping_limit_date"])
    items = items.merge(
        prod[[
            "product_id", "product_category_english", "product_weight_g", "product_volume_cm3",
            "product_max_dim_cm", "product_photos_qty", "product_description_lenght",
            "dq_weight_imputed", "dq_weight_low_lt10g",
        ]],
        on="product_id",
        how="left",
    )

    lead_item = (
        items.sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True])
        .drop_duplicates("order_id", keep="first")[[
            "order_id", "seller_id", "product_id", "product_category_english",
            "product_photos_qty", "product_description_lenght",
        ]]
        .rename(columns={
            "seller_id": "lead_seller_id",
            "product_id": "lead_product_id",
            "product_category_english": "lead_product_category",
            "product_photos_qty": "lead_product_photos_qty",
            "product_description_lenght": "lead_product_desc_len",
        })
    )
    item_agg = items.groupby("order_id", as_index=False).agg(
        total_price_brl=("price", "sum"),
        freight_value_brl=("freight_value", "sum"),
        total_weight_g=("product_weight_g", "sum"),
        total_volume_cm3=("product_volume_cm3", "sum"),
        max_item_dim_cm=("product_max_dim_cm", "max"),
        n_items=("order_item_id", "count"),
        n_sellers=("seller_id", "nunique"),
        n_products=("product_id", "nunique"),
        max_shipping_limit_date=("shipping_limit_date", "max"),
        has_zero_freight=("freight_value", lambda s: int((s == 0).any())),
        dq_any_weight_imputed=("dq_weight_imputed", "any"),
    )
    item_agg["gmv_brl"] = item_agg["total_price_brl"] + item_agg["freight_value_brl"]

    # Payments & latest review per order_id
    pay = raw["payments"].copy()
    primary_pay = (
        pay.sort_values(["order_id", "payment_value", "payment_sequential"], ascending=[True, False, True])
        .drop_duplicates("order_id", keep="first")[["order_id", "payment_type"]]
        .rename(columns={"payment_type": "primary_payment_type"})
    )
    pay_agg = (
        pay.groupby("order_id", as_index=False)
        .agg(
            payment_value_total=("payment_value", "sum"),
            payment_installments_max=("payment_installments", "max"),
            n_payment_methods=("payment_type", "nunique"),
        )
        .merge(primary_pay, on="order_id", how="left")
    )

    rev = raw["reviews"].copy()
    rev["review_creation_date"] = pd.to_datetime(rev["review_creation_date"])
    rev["review_answer_timestamp"] = pd.to_datetime(rev["review_answer_timestamp"])
    rev_latest = (
        rev.sort_values(["order_id", "review_answer_timestamp", "review_creation_date"])
        .drop_duplicates("order_id", keep="last")[[
            "order_id", "review_score", "review_comment_title",
            "review_comment_message", "review_creation_date", "review_answer_timestamp",
        ]]
    )

    df = (
        orders.merge(item_agg, on="order_id", how="left")
        .merge(lead_item, on="order_id", how="left")
        .merge(pay_agg, on="order_id", how="left")
        .merge(rev_latest, on="order_id", how="left")
        .merge(raw["customers"], on="customer_id", how="left")
        .merge(raw["sellers"].rename(columns={"seller_id": "lead_seller_id"}), on="lead_seller_id", how="left")
    )

    df["dq_no_items"] = df["n_items"].isna()
    df["dq_no_payment"] = df["payment_value_total"].isna()
    df["dq_payment_diff_gt_1"] = (
        df["payment_value_total"].notna() & df["gmv_brl"].notna()
        & ((df["payment_value_total"] - df["gmv_brl"]).abs() > 1.0)
    )
    df["primary_payment_type"] = df["primary_payment_type"].fillna("missing")
    df["payment_installments_max"] = df["payment_installments_max"].fillna(1).clip(lower=1)
    df["n_payment_methods"] = df["n_payment_methods"].fillna(0)
    df["is_boleto"] = (df["primary_payment_type"] == "boleto").astype(int)
    df["refund_amount_brl"] = np.where(df["is_refund_eligible"] == 1.0, df["freight_value_brl"], 0.0)

    valid_ho = (~df["dq_chronology"]) & df["order_delivered_carrier_date"].notna() & df["max_shipping_limit_date"].notna()
    df["seller_handoff_lag_days"] = np.where(
        valid_ho,
        (df["order_delivered_carrier_date"] - df["max_shipping_limit_date"]).dt.total_seconds() / 86400.0,
        np.nan,
    )
    dispatch_start = df["order_approved_at"].fillna(df["order_purchase_timestamp"])
    valid_sla = (~df["dq_chronology"]) & df["max_shipping_limit_date"].notna() & (df["max_shipping_limit_date"] >= dispatch_start)
    df["_past_handling_sla_days"] = np.where(
        valid_sla, (df["max_shipping_limit_date"] - dispatch_start).dt.total_seconds() / 86400.0, np.nan
    )

    # Spatial centroids & corridor geography
    zip_cent, state_cent, geo_stats = build_geo_centroids(raw["geo"])
    df = df.merge(
        zip_cent.rename(columns={"geolocation_zip_code_prefix": "customer_zip_code_prefix", "zip_lat": "cust_lat", "zip_lng": "cust_lng"}),
        on="customer_zip_code_prefix", how="left",
    ).merge(
        zip_cent.rename(columns={"geolocation_zip_code_prefix": "seller_zip_code_prefix", "zip_lat": "sell_lat", "zip_lng": "sell_lng"}),
        on="seller_zip_code_prefix", how="left",
    )
    st_lat = dict(zip(state_cent["geolocation_state"], state_cent["state_lat"]))
    st_lng = dict(zip(state_cent["geolocation_state"], state_cent["state_lng"]))
    df["is_geo_state_fallback"] = (df["cust_lat"].isna() | df["sell_lat"].isna()).astype(int)
    df["cust_lat"] = df["cust_lat"].fillna(df["customer_state"].map(st_lat))
    df["cust_lng"] = df["cust_lng"].fillna(df["customer_state"].map(st_lng))
    df["sell_lat"] = df["sell_lat"].fillna(df["seller_state"].map(st_lat))
    df["sell_lng"] = df["sell_lng"].fillna(df["seller_state"].map(st_lng))

    df["haversine_km"] = haversine_km_vec(df["sell_lat"].to_numpy(), df["sell_lng"].to_numpy(), df["cust_lat"].to_numpy(), df["cust_lng"].to_numpy())
    df["log_haversine_km"] = np.log1p(np.maximum(df["haversine_km"], 0.0))

    df["seller_region"] = df["seller_state"].map(STATE_TO_REGION).fillna("Unknown")
    df["customer_region"] = df["customer_state"].map(STATE_TO_REGION).fillna("Unknown")
    df["corridor_sk"] = df["seller_state"].fillna("UNK") + "-" + df["customer_state"].fillna("UNK")
    df["macro_corridor"] = df["seller_region"] + "-" + df["customer_region"]
    df["is_interstate"] = (df["seller_state"] != df["customer_state"]).astype(int)
    df["same_macro_region"] = (df["seller_region"] == df["customer_region"]).astype(int)
    df["same_zip_prefix3"] = ((df["seller_zip_code_prefix"].fillna(-1) // 100) == (df["customer_zip_code_prefix"].fillna(-2) // 100)).astype(int)

    # Checkout-safe ratios & Brazilian calendar/holiday counts
    df["log_total_weight_g"] = np.log1p(df["total_weight_g"].clip(lower=0))
    df["log_total_volume_cm3"] = np.log1p(df["total_volume_cm3"].clip(lower=0))
    df["freight_to_price_ratio"] = df["freight_value_brl"] / (df["total_price_brl"] + 1.0)
    df["freight_per_kg"] = df["freight_value_brl"] / ((df["total_weight_g"] / 1000.0).clip(lower=0.05))
    df["freight_per_100km"] = df["freight_value_brl"] / (df["haversine_km"].clip(lower=0.0) / 100.0 + 0.5)

    df["promised_days"] = (df["promised_date"] - df["purchase_date"]).dt.days
    df["purchase_month"] = df["order_purchase_timestamp"].dt.month
    df["purchase_dow"] = df["order_purchase_timestamp"].dt.day_of_week
    df["purchase_hour"] = df["order_purchase_timestamp"].dt.hour
    df["is_weekend"] = (df["purchase_dow"] >= 5).astype(int)
    df["is_month_end"] = (df["order_purchase_timestamp"].dt.day >= 25).astype(int)
    df["is_black_friday_week"] = ((df["purchase_month"] == 11) & (df["order_purchase_timestamp"].dt.day.between(20, 30))).astype(int)
    df["is_christmas_peak"] = ((df["purchase_month"] == 12) & (df["order_purchase_timestamp"].dt.day <= 20)).astype(int)
    df["is_carnival_window"] = ((df["purchase_month"] == 2) | ((df["purchase_month"] == 3) & (df["order_purchase_timestamp"].dt.day <= 15))).astype(int)

    hol_dates = np.array(sorted(holidays.Brazil(years=[2016, 2017, 2018, 2019]).keys()), dtype="datetime64[D]")
    p_d = df["purchase_date"].values.astype("datetime64[D]")
    e_d = df["promised_date"].values.astype("datetime64[D]")
    df["n_br_holidays_in_promise"] = np.maximum(np.searchsorted(hol_dates, e_d, side="right") - np.searchsorted(hol_dates, p_d, side="right"), 0)
    df["promised_business_days"] = np.busday_count(p_d, np.maximum(e_d, p_d), holidays=hol_dates)

    audit = {
        "total_silver_orders": int(len(df)),
        "labelled_delivered_orders": int(df["is_labelled"].sum()),
        "unlabelled_quarantined_orders": int((~df["is_labelled"]).sum()),
        "dq_no_items_orders": int(df["dq_no_items"].sum()),
        "dq_no_payment_orders": int(df["dq_no_payment"].sum()),
        "dq_payment_diff_gt_1_orders": int(df["dq_payment_diff_gt_1"].sum()),
        "dq_chronology_orders": int(df["dq_chronology"].sum()),
        "dq_handoff_before_approval": int(df["dq_handoff_before_approval"].sum()),
        "dq_handoff_before_purchase": int(df["dq_handoff_before_purchase"].sum()),
        "dq_delivered_before_handoff": int(df["dq_delivered_before_handoff"].sum()),
        "dq_missing_approval": int(df["dq_missing_approval"].sum()),
        "dq_status_date_mismatch": int(df["dq_status_date_mismatch"].sum()),
        "geo_stats": geo_stats,
    }
    return df, audit
