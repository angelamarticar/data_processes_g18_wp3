"""Phase 2 CLI runner: empirically validate WP1 hypotheses H1, H3, and H4."""

from __future__ import annotations

import json

import pandas as pd

from olist_wp3.config import GOLD_PATH, OUT_DIR, ensure_utf8_stdout
from olist_wp3.hypotheses import make_hypothesis_figures, validate_h1, validate_h3, validate_h4


def run_phase2() -> dict:
    ensure_utf8_stdout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gold = pd.read_parquet(GOLD_PATH)
    print(f"[Phase 2] Validating H1, H3, H4 on {len(gold):,} Gold PIT orders ...")

    h1 = validate_h1(gold)
    h3 = validate_h3(gold)
    h4 = validate_h4(gold)
    make_hypothesis_figures(h1, h3, h4)

    summary = {
        "H1_delays_drive_negative_reviews": h1,
        "H3_seller_and_corridor_persistence": h3,
        "H4_expectation_effect_dynamic_promises": h4,
    }
    (OUT_DIR / "phase2_hypotheses_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"  -> H1: {h1['verdict']} (ATE >3d = +{h1['multivariate_logit']['delay_gt_3d_ate_pp']} pp, "
        f"PT NLP delay = {h1['nlp_portuguese_reviews']['late_negative_with_text']['any_delay_pct']}%)\n"
        f"  -> H3: {h3['verdict']} (handoff rho={h3['seller_handoff_persistence_min10']['spearman_shock_adjusted']:.2f}, "
        f"carrier-only={h3['delay_source_decomposition']['pct_of_late_orders_carrier_transit_only']}%)\n"
        f"  -> H4: {h4['verdict']} (18d equal transit: {h4['spotlight_18d_actual_transit']['ontime']['mean_score']}★ vs "
        f"{h4['spotlight_18d_actual_transit']['late_gt_3d']['mean_score']}★)"
    )
    return summary


if __name__ == "__main__":
    run_phase2()
