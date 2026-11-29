"""Phase 3 modeling subpackage (candidate benchmarks, calibration, latency, rolling CV, plots)."""

from olist_wp3.modeling.candidates import (
    build_lr_pipeline,
    calibrate_winner,
    fit_and_predict_all_models,
    prepare_categorical_frame,
)
from olist_wp3.modeling.plots import make_modeling_figures
from olist_wp3.modeling.rolling_cv import run_monthly_rolling_cv

__all__ = [
    "build_lr_pipeline",
    "prepare_categorical_frame",
    "fit_and_predict_all_models",
    "calibrate_winner",
    "run_monthly_rolling_cv",
    "make_modeling_figures",
]
