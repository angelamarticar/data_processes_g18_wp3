"""Phase 2 empirical hypothesis validation subpackage (H1, H3, H4)."""

from olist_wp3.hypotheses.h1_reviews import validate_h1
from olist_wp3.hypotheses.h3_persistence import validate_h3
from olist_wp3.hypotheses.h4_expectations import validate_h4
from olist_wp3.hypotheses.plots import make_hypothesis_figures

__all__ = ["validate_h1", "validate_h3", "validate_h4", "make_hypothesis_figures"]
