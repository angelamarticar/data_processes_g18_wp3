"""Generate the executive walkthrough Jupyter notebook (`notebooks/WP3_Olist_Late_Delivery.ipynb`)."""

from __future__ import annotations

import nbformat as nbf

from olist_wp3.config import NOTEBOOKS_DIR, ensure_utf8_stdout

NB_PATH = NOTEBOOKS_DIR / "WP3_Olist_Late_Delivery.ipynb"


def build_notebook() -> None:
    ensure_utf8_stdout()
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Work Package 3 (Data Science): Predicting Late Deliveries at Checkout\n\n"
            "**Team 18** — Master in Data Science, Universidad Politécnica de Madrid (UPM)  \n"
            "Andrea López Cerro, Ángela Martínez Carrasco, Mario Fernández Fernández, Pablo Bolaños Martínez, Javier Sánchez Mayoral\n\n"
            "---\n\n"
            "## Executive Purpose\n"
            "This notebook walks end-to-end through the modular, reproducible WP3 Data Science pipeline (`src/olist_wp3/` + `scripts/`):\n"
            "1. **Phase 1 — Gold Point-in-Time Dataset & Zero-Leakage Audit** (`scripts/01_build_gold_pit_dataset.py`, `pytest`)\n"
            "2. **Phase 2 — Formal Empirical Validation of WP1 Hypotheses H1, H3, and H4** (`scripts/02_validate_hypotheses.py`)\n"
            "3. **Phase 3 — 5-Model Benchmark, Strict Label-Maturity Temporal Validation, Calibration & Serving Latency (H2)** (`scripts/03_train_compare_models.py`)\n"
            "4. **Phase 4 — Business Cost Matrix (R$ & 1–2★ Reviews), Decision Threshold Defense & Bootstrap Uncertainty** (`scripts/04_business_threshold.py`)\n"
            "5. **Phase 5 — Collinear-Free Grouped SHAP Explainability, Local Order Waterfalls, Subgroup/Error Audit & PSI Drift Governance** (`scripts/05_explainability_errors.py`)\n\n"
            "To reproduce every table and figure from the 9 Kaggle CSVs placed in `data/raw/`:\n"
            "```bash\n"
            "git clone https://github.com/javisan17/data_processes_g18_wp3.git\n"
            "cd data_processes_g18_wp3\n"
            "uv sync\n"
            "uv run python run_pipeline.py\n"
            "uv run pytest -v\n"
            "```"
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n\n"
            "ROOT = Path('..').resolve()\n"
            "OUT, FIG = ROOT / 'outputs', ROOT / 'figures'\n\n"
            "p1 = json.loads((OUT / 'phase1_gold_audit.json').read_text(encoding='utf-8'))\n"
            "p2 = json.loads((OUT / 'phase2_hypotheses_results.json').read_text(encoding='utf-8'))\n"
            "p3 = json.loads((OUT / 'phase3_model_comparison.json').read_text(encoding='utf-8'))\n"
            "p4 = json.loads((OUT / 'phase4_business_impact.json').read_text(encoding='utf-8'))\n"
            "p5 = json.loads((OUT / 'phase5_explainability_and_mlops.json').read_text(encoding='utf-8'))\n"
            "print('All 5 verified WP3 phase artifacts loaded successfully.')"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Curated Gold Dataset & Zero-Leakage Point-in-Time Boundary\n"
            "- Reads raw CSV tables from `data/raw/` applying WP2 Silver/Gold rules: `96,470` delivered orders (`2,971` unlabelled quarantined).\n"
            "- `81` strictly checkout-safe features (`75` numeric + `6` categorical); raw `shipping_limit_date` excluded because 78.8% are anchored to `order_approved_at`.\n"
            "- Rolling seller & corridor features strictly enforce `delivered_ts < purchase_ts` (proven by brute-force oracle in `tests/test_pit_and_quality.py`)."
        ),
        nbf.v4.new_code_cell(
            "pd.Series({\n"
            "    'Raw Data Source': p1.get('raw_source_used', 'data/raw'),\n"
            "    'Total Silver Orders': p1['total_silver_orders'],\n"
            "    'Gold Labelled Delivered Orders': p1['gold_rows'],\n"
            "    'Quarantined Unlabelled Orders': p1['unlabelled_quarantined_orders'],\n"
            "    'Calendar-Day Late (is_late)': f\"{p1['is_late_count']:,} ({p1['is_late_rate']*100:.2f}%)\",\n"
            "    'Refund-Eligible (>3d Late)': f\"{p1['is_refund_eligible_count']:,} ({p1['is_refund_eligible_rate']*100:.2f}%)\",\n"
            "    'Baseline Cash Refunds (R$)': f\"R$ {p1['total_refund_brl']:,.2f} (avg R$ {p1['avg_refund_brl']:.2f})\",\n"
            "    'Checkout-Safe Features': f\"{p1['n_checkout_numeric_features']} num + {p1['n_checkout_categorical_features']} cat = {p1['n_checkout_numeric_features']+p1['n_checkout_categorical_features']}\",\n"
            "}, name='Phase 1 Audit').to_frame()"
        ),
        nbf.v4.new_markdown_cell("## 2. Empirical Validation of WP1 Hypotheses (H1, H3, H4)"),
        nbf.v4.new_code_cell(
            "h1, h3, h4 = p2['H1_delays_drive_negative_reviews'], p2['H3_seller_and_corridor_persistence'], p2['H4_expectation_effect_dynamic_promises']\n"
            "display(pd.DataFrame([\n"
            "    {'Hypothesis': 'H1: Delays -> Bad Reviews', 'Verdict': h1['verdict'],\n"
            "     'Key Proof': f\"Adjusted >3d ATE: +{h1['multivariate_logit']['delay_gt_3d_ate_pp']} pp (OR={h1['multivariate_logit']['delay_gt_3d_odds_ratio']}x); SHAP={h1['shap_negative_review_drivers']['delivery_timing_total_pct']}%; PT NLP={h1['nlp_portuguese_reviews']['late_negative_with_text']['any_delay_pct']}% delay vs {h1['nlp_portuguese_reviews']['late_negative_with_text']['defect_only_pct']}% defect-only\"},\n"
            "    {'Hypothesis': 'H3: Seller/Corridor Persistence', 'Verdict': h3['verdict'],\n"
            "     'Key Proof': f\"Shock-adj. lag-1 rho: Seller handoff={h3['seller_handoff_persistence_min10']['spearman_shock_adjusted']:.2f}, Corridor={h3['corridor_persistence_min10']['spearman_shock_adjusted']:.2f}; {h3['delay_source_decomposition']['pct_of_late_orders_carrier_transit_only']}% failed purely in carrier transit\"},\n"
            "    {'Hypothesis': 'H4: Dynamic Promise Buffer', 'Verdict': h4['verdict'],\n"
            "     'Key Proof': f\"At identical 17-19d actual transit: {h4['spotlight_18d_actual_transit']['ontime']['mean_score']}★ On-Time vs {h4['spotlight_18d_actual_transit']['late_gt_3d']['mean_score']}★ >3d Late; Fixed-Effects penalty={h4['fixed_effects_regression']['penalty_gt_3d_late_stars']}★ (~{h4['fixed_effects_regression']['equivalent_actual_days_for_gt3d_miss']:.0f} actual transit days)\"},\n"
            "]))\n"
            "for fn in ['fig_h1_confounder_and_nlp.png', 'fig_h3_persistence_and_decomposition.png', 'fig_h4_expectation_effect.png']:\n"
            "    display(Image(filename=str(FIG / fn), width=920))"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Model Selection, Label-Maturity Validation, Calibration & Latency (H2)\n"
            "Training rows strictly satisfy `delivered_ts < 2018-04-01` (`60,201` mature orders; `3,852` in-transit orders embargoed). "
            "Validation runs on `Apr–May 2018` (`13,547` orders) and untouched OOT Test runs on `Jun–Aug 2018` (`18,603` orders)."
        ),
        nbf.v4.new_code_cell(
            "rows = []\n"
            "for m in ['Heuristic_Distance', 'Logistic_Regression', 'Random_Forest', 'LightGBM', 'XGBoost']:\n"
            "    vm, tm = p3['target_is_late']['val_metrics'][m], p3['target_is_late']['test_metrics'][m]\n"
            "    rows.append({\n"
            "        'Model': m, 'Val_AUC': vm['roc_auc'], 'OOT_Test_AUC': tm['roc_auc'],\n"
            "        'OOT_PR_AUC': tm['pr_auc'], 'OOT_Brier': tm['brier_score'], 'OOT_ECE': tm['ece'],\n"
            "        'Top10_Late_%': tm['top10_late_capture_pct'], 'Top10_Refund_R$_%': tm['top10_refund_brl_capture_pct'],\n"
            "        'p95_Latency_ms': p3['target_is_late']['latencies_ms'][m]['p95_ms'],\n"
            "    })\n"
            "display(pd.DataFrame(rows))\n"
            "for fn in ['fig_p3_model_comparison.png', 'fig_p3_roc_pr_calibration.png', 'fig_p3_monthly_rolling_stability.png']:\n"
            "    display(Image(filename=str(FIG / fn), width=920))"
        ),
        nbf.v4.new_markdown_cell("## 4. Business Cost Matrix, Decision Threshold Defense & Bootstrap Uncertainty"),
        nbf.v4.new_code_cell(
            "pol_rows = []\n"
            "for k, v in p4['production_cycle_10m_policies'].items():\n"
            "    pm = v['prod_150k_mo']\n"
            "    pol_rows.append({\n"
            "        'Policy (10-Mo Cycle)': k, 'Flag_%': v['flag_rate_pct'], 'Late_Cap_%': v['recall_late_pct'],\n"
            "        'Refund_R$_Cap_%': v['captured_refund_brl_pct'], 'Net_After_AWS_R$/mo': pm['net_cash_after_aws_brl'],\n"
            "        'Annual_Net_R$': pm['annual_net_cash_after_aws_brl'], 'Avoided_1-2★/mo': pm['avoided_neg_reviews_per_month'],\n"
            "        'BreakEven_ConvDrop_%': v['breakeven_conv_drop_pct'],\n"
            "    })\n"
            "display(pd.DataFrame(pol_rows))\n"
            "b = p4['bootstrap_95ci_10m_cycle']['policy_d_trailing_p90_ev_freight']['prod_net_after_aws_brl_mo']\n"
            "print(f\"Policy D 1,000x Bootstrap 95% CI: R$ {b['mean']:,.0f}/mo [R$ {b['ci95_low']:,.0f}, R$ {b['ci95_high']:,.0f}]\")\n"
            "for fn in ['fig_p4_threshold_and_policies.png', 'fig_p4_sensitivity_and_roi.png']:\n"
            "    display(Image(filename=str(FIG / fn), width=920))"
        ),
        nbf.v4.new_markdown_cell("## 5. Explainability (12 Collinear-Free SHAP Signals), Error Analysis & MLOps Drift"),
        nbf.v4.new_code_cell(
            "display(pd.DataFrame(p5['global_explainability']['operational_signals_12']))\n"
            "print('Recommendation:', p5['recommendation']['verdict'])\n"
            "for i, cond in enumerate(p5['recommendation']['conditions'], 1):\n"
            "    print(f'  {i}. {cond}')\n"
            "for fn in ['fig_p5_shap_global_and_pillars.png', 'fig_p5_waterfalls_and_psi.png']:\n"
            "    display(Image(filename=str(FIG / fn), width=920))"
        ),
    ]
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote executive notebook to {NB_PATH}")


if __name__ == "__main__":
    build_notebook()
