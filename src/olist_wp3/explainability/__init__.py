"""Phase 5 explainability subpackage (grouped SHAP, local cases, subgroup audit, PSI drift, plots)."""

from olist_wp3.explainability.plots import make_explainability_figures
from olist_wp3.explainability.shap_analysis import (
    aggregate_to_operational_signals,
    audit_subgroups_and_fn,
    compute_monthly_psi,
    exact_linear_shap_by_feature,
    extract_order_cases,
    run_grouped_shap_comparison,
    summarize_order_context,
)

__all__ = [
    "exact_linear_shap_by_feature",
    "aggregate_to_operational_signals",
    "summarize_order_context",
    "run_grouped_shap_comparison",
    "extract_order_cases",
    "audit_subgroups_and_fn",
    "compute_monthly_psi",
    "make_explainability_figures",
]
