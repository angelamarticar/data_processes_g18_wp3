"""Optional Phase 6: local scalability simulation for order-of-magnitude estimates (not part of
run_pipeline.py; timings depend on the machine; the real deployment follows the WP2 architecture).

  * Training: PIT feature build time on 10-100% of the real orders, and LR / LightGBM fit time from
    10k rows up to 1.8M rows (one year at the WP2 production volume of 150k orders/month; rows beyond
    the real 96k are resampled with replacement).
  * Serving: a uvicorn + FastAPI scoring service under 1..64 concurrent clients, with 1 and 4 workers,
    for the fast dot-product path and the sklearn-pipeline path.

Requires Phases 1 and 3 outputs and the bench dependency group:
    uv sync --group bench
    uv run python scripts/06_scalability_benchmark.py            # full run
    uv run python scripts/06_scalability_benchmark.py --quick    # smoke run (sizes <= 200k, clients <= 16)
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from olist_wp3.config import GOLD_PATH, OUT_DIR, ensure_utf8_stdout
from olist_wp3.data import build_silver_orders, load_raw_tables
from olist_wp3.scalability import (
    bench_feature_build,
    bench_model_training,
    fit_scaling_exponent,
    machine_metadata,
)
from olist_wp3.scalability.load import run_load_test
from olist_wp3.scalability.plots import make_scalability_figure
from olist_wp3.scalability.serving import ScoringService

OUT_PATH = OUT_DIR / "phase6_scalability_benchmark.json"


def _check_fast_path_matches_sklearn(n_orders: int = 20) -> dict:
    """The fast path must return the same calibrated probability as the sklearn pipeline."""
    svc = ScoringService()
    ids = svc.order_ids[:n_orders]
    fast = np.array([svc.score_fast(o)["p_late"] for o in ids])
    slow = np.array([svc.score_sklearn(o)["p_late"] for o in ids])
    max_abs = float(np.max(np.abs(fast - slow)))
    if not np.allclose(fast, slow, rtol=1e-9, atol=1e-12):
        raise AssertionError(f"Fast path differs from sklearn pipeline (max abs diff {max_abs:.3e})")
    return {"orders_checked": n_orders, "max_abs_diff": max_abs, "order_ids": svc.order_ids}


def run_training(quick: bool) -> dict:
    print("[Phase 6] Training scalability", flush=True)
    raw, _ = load_raw_tables()
    silver_all, _ = build_silver_orders(raw)
    del raw
    fractions = (0.1, 0.5, 1.0) if quick else (0.1, 0.25, 0.5, 0.75, 1.0)
    fb = bench_feature_build(silver_all, fractions)
    del silver_all

    gold = pd.read_parquet(GOLD_PATH)
    n_real = len(gold)
    p3 = json.loads((OUT_DIR / "phase3_model_comparison.json").read_text(encoding="utf-8"))
    lgb_iters = int(p3["target_is_late"]["latencies_ms"]["LightGBM"].get("best_iteration", 200))
    sizes = [10_000, 25_000, 50_000, n_real, 200_000] if quick else [10_000, 25_000, 50_000, n_real, 200_000, 500_000, 1_000_000, 1_800_000]
    mt = bench_model_training(gold, sizes, lgb_iters)
    del gold

    scaling = {"feature_build": fit_scaling_exponent([r["silver_orders"] for r in fb], [r["seconds"] for r in fb])}
    for model in ("Logistic_Regression", "LightGBM"):
        pts = [r for r in mt if r["model"] == model and not r["skipped"]]
        scaling[model] = fit_scaling_exponent([r["n_rows"] for r in pts], [r["seconds_median"] for r in pts])
    return {"n_real_gold_rows": n_real, "lightgbm_n_estimators": lgb_iters,
            "feature_build": fb, "model_training": mt, "scaling": scaling}


def run_serving(quick: bool) -> dict:
    print("[Phase 6] Serving under concurrent load", flush=True)
    check = _check_fast_path_matches_sklearn()
    order_ids = check.pop("order_ids")
    levels = [1, 4, 16] if quick else [1, 2, 4, 8, 16, 32, 64]
    endpoints = {"score": 500, "score_sklearn": 100} if quick else {"score": 2000, "score_sklearn": 400}
    runs = [run_load_test(w, endpoints, levels, order_ids) for w in ((1,) if quick else (1, 4))]
    return {"fast_path_vs_sklearn_check": check, "concurrency_levels": levels,
            "requests_per_level": endpoints, "sla_ms": 150, "runs": runs}


def main() -> None:
    ensure_utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="Smaller sizes and concurrency levels (smoke run).")
    ap.add_argument("--skip-training", action="store_true")
    ap.add_argument("--skip-serving", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    results: dict = {"mode": "quick" if args.quick else "full", "machine": machine_metadata()}
    if not args.skip_training:
        results["training"] = run_training(args.quick)
    if not args.skip_serving:
        results["serving"] = run_serving(args.quick)
    results["total_seconds"] = round(time.perf_counter() - t0, 1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    make_scalability_figure(results)
    print(f"[Phase 6] Done in {results['total_seconds']:.0f}s -> {OUT_PATH.name}, figures/fig_p6_scalability.png")


if __name__ == "__main__":
    main()
