"""H3 validation: seller/corridor monthly persistence and dispatch vs. carrier delay decomposition."""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy import stats

warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer shap values output has changed")


def _monthly_persistence(df: pd.DataFrame, entity_col: str, min_orders: int, rate_col: str = "is_late") -> dict:
    valid = df[df[rate_col].notna()].copy()
    m_mean = valid.groupby("ym")[rate_col].mean().rename("platform_m_rate")
    agg = (
        valid.groupby([entity_col, "ym"], as_index=False)
        .agg(n_orders=("order_id", "count"), rate=(rate_col, "mean"))
        .merge(m_mean, on="ym", how="left")
    )
    agg["excess_rate"] = agg["rate"] - agg["platform_m_rate"]
    agg["next_ym"] = agg["ym"] + 1

    pairs = agg.merge(
        agg[[entity_col, "ym", "n_orders", "rate", "excess_rate"]],
        left_on=[entity_col, "next_ym"],
        right_on=[entity_col, "ym"],
        suffixes=("_m", "_m1"),
    )
    pairs = pairs[(pairs["n_orders_m"] >= min_orders) & (pairs["n_orders_m1"] >= min_orders)].copy()

    r_raw, _ = stats.pearsonr(pairs["rate_m"], pairs["rate_m1"])
    rho_raw, _ = stats.spearmanr(pairs["rate_m"], pairs["rate_m1"])
    r_exc, p_exc = stats.pearsonr(pairs["excess_rate_m"], pairs["excess_rate_m1"])
    rho_exc, _ = stats.spearmanr(pairs["excess_rate_m"], pairs["excess_rate_m1"])

    pairs["risk_tier_m"] = pd.cut(
        pairs["rate_m"],
        bins=[-0.001, 0.0001, 0.05, 0.15, 1.01],
        labels=["0% (Clean)", "0-5% (Low)", "5-15% (Elevated)", ">15% (High Risk)"],
    )
    tiers = [
        {
            "tier_month_m": str(tier),
            "n_entity_months": int(len(sub)),
            "mean_rate_m_pct": round(float(sub["rate_m"].mean() * 100), 2),
            "mean_rate_m1_pct": round(float(sub["rate_m1"].mean() * 100), 2),
            "mean_excess_m1_pp": round(float(sub["excess_rate_m1"].mean() * 100), 2),
        }
        for tier, sub in pairs.groupby("risk_tier_m", observed=True)
    ]
    return {
        "entity": entity_col,
        "metric": rate_col,
        "min_orders_per_month": min_orders,
        "n_consecutive_pairs": int(len(pairs)),
        "n_unique_entities": int(pairs[entity_col].nunique()),
        "pearson_raw": round(float(r_raw), 4),
        "spearman_raw": round(float(rho_raw), 4),
        "pearson_shock_adjusted": round(float(r_exc), 4),
        "spearman_shock_adjusted": round(float(rho_exc), 4),
        "p_value_shock_adjusted": float(p_exc),
        "next_month_by_tier": tiers,
    }


def validate_h3(gold: pd.DataFrame) -> dict:
    """Measure shock-adjusted temporal persistence and separate seller handoff vs. carrier transit delays."""
    df = gold.copy()
    df["ym"] = df["order_purchase_timestamp"].dt.to_period("M")
    df["is_late_handoff"] = np.where(df["seller_handoff_lag_days"].notna(), (df["seller_handoff_lag_days"] > 0).astype(float), np.nan)

    s_late_5 = _monthly_persistence(df, "lead_seller_id", 5, "is_late")
    s_late_10 = _monthly_persistence(df, "lead_seller_id", 10, "is_late")
    s_ho_10 = _monthly_persistence(df, "lead_seller_id", 10, "is_late_handoff")
    c_late_10 = _monthly_persistence(df, "corridor_sk", 10, "is_late")

    s_tot = df.groupby("lead_seller_id")["is_late"].agg(["count", "sum"]).sort_values("sum", ascending=False)
    top5_n = int(np.ceil(len(s_tot) * 0.05))
    top5_delay_share = float(s_tot.head(top5_n)["sum"].sum() / s_tot["sum"].sum())
    top5_vol_share = float(s_tot.head(top5_n)["count"].sum() / s_tot["count"].sum())

    y17 = df[df["order_purchase_timestamp"].dt.year == 2017].groupby("lead_seller_id")["is_late"].agg(["count", "mean"])
    y18 = df[df["order_purchase_timestamp"].dt.year == 2018].groupby("lead_seller_id")["is_late"].agg(["count", "mean"])
    both = y17[y17["count"] >= 15].merge(y18[y18["count"] >= 15], left_index=True, right_index=True, suffixes=("_2017", "_2018"))
    r_yoy, p_yoy = stats.pearsonr(both["mean_2017"], both["mean_2018"])
    rho_yoy, _ = stats.spearmanr(both["mean_2017"], both["mean_2018"])

    # Delay origin decomposition (valid chronology orders)
    vc = df[(~df["dq_chronology"]) & df["seller_handoff_lag_days"].notna() & df["carrier_transit_days"].notna()].copy()
    vc["late_handoff"] = vc["seller_handoff_lag_days"] > 0
    share_ho = float(vc.loc[vc["is_late"] == 1, "late_handoff"].mean())
    rate_late_ho = float(vc.loc[vc["late_handoff"], "is_late"].mean())
    rate_on_ho = float(vc.loc[~vc["late_handoff"], "is_late"].mean())

    dec_feats = ["seller_handoff_lag_days", "carrier_transit_days", "promised_days", "haversine_km", "is_interstate"]
    X_dec = vc[dec_feats].astype(float)
    mdl = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1).fit(X_dec, vc["is_late"])
    idx_s = np.random.default_rng(42).choice(len(X_dec), size=min(15_000, len(X_dec)), replace=False)
    sv = shap.TreeExplainer(mdl).shap_values(X_dec.iloc[idx_s])
    sv = (sv[1] if len(sv) > 1 else sv[0]) if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
    abs_dec = np.abs(sv).mean(axis=0)
    decomp_shap = {f: round(float(v / abs_dec.sum() * 100), 1) for f, v in zip(dec_feats, abs_dec)}

    return {
        "verdict": "PARTIALLY CONFIRMED (NUANCED)",
        "summary_note": (
            f"Seller dispatch delays (shock-adj. rho={s_ho_10['spearman_shock_adjusted']:.2f}), "
            f"seller late rates (rho={s_late_10['spearman_shock_adjusted']:.2f}), and corridor late rates "
            f"(rho={c_late_10['spearman_shock_adjusted']:.2f}) persist across months. Top 5% sellers generate "
            f"{top5_delay_share*100:.1f}% of delays and {top5_vol_share*100:.1f}% of volume; "
            f"{share_ho*100:.1f}% of late deliveries involved late seller handoff and "
            f"{(1-share_ho)*100:.1f}% failed purely during carrier transit."
        ),
        "concentration_check": {
            "top_5pct_seller_count": top5_n,
            "top_5pct_share_of_delays_pct": round(top5_delay_share * 100, 2),
            "top_5pct_share_of_order_volume_pct": round(top5_vol_share * 100, 2),
        },
        "seller_persistence_min5": s_late_5,
        "seller_persistence_min10": s_late_10,
        "seller_handoff_persistence_min10": s_ho_10,
        "corridor_persistence_min10": c_late_10,
        "cross_year_2017_to_2018": {
            "n_sellers_active_both_years": int(len(both)),
            "pearson_r": round(float(r_yoy), 4),
            "spearman_rho": round(float(rho_yoy), 4),
            "p_value": float(p_yoy),
            "y2018_late_rate_for_2017_high_risk_pct": round(float(both[both["mean_2017"] >= 0.10]["mean_2018"].mean() * 100), 2),
            "y2018_late_rate_for_2017_low_risk_pct": round(float(both[both["mean_2017"] < 0.03]["mean_2018"].mean() * 100), 2),
        },
        "delay_source_decomposition": {
            "n_valid_chronology_orders": int(len(vc)),
            "late_rate_when_handoff_late_pct": round(rate_late_ho * 100, 2),
            "late_rate_when_handoff_ontime_pct": round(rate_on_ho * 100, 2),
            "pct_of_late_orders_with_late_seller_handoff": round(share_ho * 100, 1),
            "pct_of_late_orders_carrier_transit_only": round((1.0 - share_ho) * 100, 1),
            "shap_share_posthoc_pct": decomp_shap,
        },
    }
