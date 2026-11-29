"""Phase 4 business economics subpackage (cost matrix, policy rules, bootstrap CIs, plots)."""

from olist_wp3.business.economics import (
    bootstrap_ci,
    build_monthly_resilience,
    build_threshold_sweep,
    compute_policy_economics,
    compute_sensitivity_matrix,
    evaluate_four_policies,
    top_k_mask_by_month,
    top_k_mask_global,
    tune_static_threshold_on_val,
)
from olist_wp3.business.plots import make_business_figures

__all__ = [
    "compute_policy_economics",
    "top_k_mask_by_month",
    "top_k_mask_global",
    "tune_static_threshold_on_val",
    "evaluate_four_policies",
    "build_threshold_sweep",
    "build_monthly_resilience",
    "compute_sensitivity_matrix",
    "bootstrap_ci",
    "make_business_figures",
]
