"""Training-side scalability: PIT feature build time and model fit time as data volume grows."""

from __future__ import annotations

import gc
import platform
import threading
import time
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil

from olist_wp3.config import ALL_CHECKOUT_FEATURES
from olist_wp3.data import attach_pit_features
from olist_wp3.modeling.candidates import build_lr_pipeline, prepare_categorical_frame

MB = 1024.0 * 1024.0


def machine_metadata() -> dict:
    """Hardware and library versions: every timing in this benchmark depends on them."""
    vm = psutil.virtual_memory()
    libs = {}
    for pkg in ["numpy", "pandas", "scikit-learn", "lightgbm", "fastapi", "uvicorn", "httpx"]:
        try:
            libs[pkg] = version(pkg)
        except PackageNotFoundError:
            libs[pkg] = None
    return {
        "os": f"{platform.system()} {platform.release()}",
        "processor": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / 1e9, 1),
        "ram_available_gb_at_start": round(vm.available / 1e9, 1),
        "cpu_busy_pct_at_start": psutil.cpu_percent(interval=1.0),
        "python": platform.python_version(),
        "libraries": libs,
    }


def measure(fn: Callable[[], object], poll_s: float = 0.02) -> tuple[float, float]:
    """Run fn and return (wall seconds, peak RSS increase in MB over the pre-call baseline)."""
    proc = psutil.Process()
    gc.collect()
    base = proc.memory_info().rss
    peak = [base]
    stop = threading.Event()

    def _poll() -> None:
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            time.sleep(poll_s)

    th = threading.Thread(target=_poll, daemon=True)
    th.start()
    t0 = time.perf_counter()
    try:
        fn()
    finally:
        elapsed = time.perf_counter() - t0
        stop.set()
        th.join()
    peak[0] = max(peak[0], proc.memory_info().rss)
    return elapsed, (peak[0] - base) / MB


def fit_scaling_exponent(sizes: list[int], seconds: list[float]) -> dict:
    """Fit t = a * N^k on a log-log scale; k ~ 1 means linear growth."""
    x, y = np.log10(np.asarray(sizes, dtype=float)), np.log10(np.asarray(seconds, dtype=float))
    if len(x) < 2:
        return {"k": None, "r2": None}
    k, log_a = np.polyfit(x, y, 1)
    pred = k * x + log_a
    ss_res, ss_tot = float(np.sum((y - pred) ** 2)), float(np.sum((y - y.mean()) ** 2))
    extrap = {str(n): round(float(10 ** (k * np.log10(n) + log_a)), 2) for n in (1_800_000, 5_000_000)}
    return {
        "k": round(float(k), 3),
        "r2": round(1.0 - ss_res / ss_tot, 4) if ss_tot > 0 else None,
        "extrapolated_seconds": extrap,
    }


def bench_feature_build(silver_all: pd.DataFrame, fractions: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 1.0)) -> list[dict]:
    """Time `attach_pit_features` on random order subsamples of the real Silver table (seed 42)."""
    rows = []
    for frac in fractions:
        sub = silver_all if frac >= 1.0 else silver_all.sample(frac=frac, random_state=42)
        sub = sub.sort_values(["order_purchase_timestamp", "order_id"]).reset_index(drop=True)
        out: dict = {}
        secs, peak_mb = measure(lambda: out.setdefault("gold", attach_pit_features(sub)))
        rows.append({
            "fraction": frac,
            "silver_orders": int(len(sub)),
            "gold_orders": int(len(out["gold"])),
            "seconds": round(secs, 3),
            "peak_rss_increase_mb": round(peak_mb, 1),
        })
        print(f"    feature build {frac:>4.0%}: {len(sub):>7,} orders -> {secs:6.2f}s, +{peak_mb:,.0f} MB", flush=True)
        del out
        gc.collect()
    return rows


def _fit_lr(df: pd.DataFrame) -> None:
    build_lr_pipeline().fit(df[ALL_CHECKOUT_FEATURES], df["is_late"].to_numpy(dtype=int))


def _fit_lgb(df: pd.DataFrame, n_estimators: int) -> None:
    X, _ = prepare_categorical_frame(df)
    lgb.LGBMClassifier(
        objective="binary", n_estimators=n_estimators, learning_rate=0.03, num_leaves=31, max_depth=6,
        min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        reg_alpha=1.0, reg_lambda=5.0, random_state=42, n_jobs=-1, verbose=-1,
    ).fit(X, df["is_late"].to_numpy(dtype=int))


def bench_model_training(
    gold: pd.DataFrame,
    sizes: list[int],
    lgb_n_estimators: int,
    repeats_small: int = 3,
    small_cutoff: int = 200_000,
    ram_safety: float = 0.8,
) -> list[dict]:
    """
    Time LR and LightGBM fits at growing row counts. Sizes up to the real table are random real
    subsamples; larger sizes resample real rows with replacement (synthetic=True). Before each size
    the peak memory per row observed so far is extrapolated, and the size is skipped (and recorded)
    if it would exceed `ram_safety` of the currently available RAM.
    """
    base = gold[ALL_CHECKOUT_FEATURES + ["is_late"]].copy()
    n_real = len(base)
    rows: list[dict] = []
    mb_per_row = 0.0

    for n in sizes:
        synthetic = n > n_real
        avail_mb = psutil.virtual_memory().available / MB
        est_mb = mb_per_row * n * 1.25  # data copy + 25% margin
        if mb_per_row > 0 and est_mb > ram_safety * avail_mb:
            for model in ("Logistic_Regression", "LightGBM"):
                rows.append({"model": model, "n_rows": n, "synthetic": synthetic, "skipped": True,
                             "reason": f"estimated {est_mb:,.0f} MB > {ram_safety:.0%} of {avail_mb:,.0f} MB available"})
            print(f"    {n:>9,} rows: skipped (est. {est_mb:,.0f} MB, available {avail_mb:,.0f} MB)", flush=True)
            continue

        df = base.sample(n=n, replace=synthetic, random_state=42).reset_index(drop=True)
        reps = repeats_small if n <= small_cutoff else 1
        for model, fn in (("Logistic_Regression", lambda: _fit_lr(df)), ("LightGBM", lambda: _fit_lgb(df, lgb_n_estimators))):
            times, peaks = [], []
            for _ in range(reps):
                s, p = measure(fn)
                times.append(s)
                peaks.append(p)
            data_mb = df.memory_usage(deep=True).sum() / MB
            mb_per_row = max(mb_per_row, (max(peaks) + data_mb) / n)
            rows.append({
                "model": model, "n_rows": n, "synthetic": synthetic, "skipped": False, "repeats": reps,
                "seconds_median": round(float(np.median(times)), 3),
                "seconds_all": [round(t, 3) for t in times],
                "peak_rss_increase_mb": round(float(max(peaks)), 1),
            })
            print(f"    {n:>9,} rows {'(synthetic)' if synthetic else '(real)     '} {model:<20} {np.median(times):7.2f}s  +{max(peaks):,.0f} MB", flush=True)
        del df
        gc.collect()
    return rows
