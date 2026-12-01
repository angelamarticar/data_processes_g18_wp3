"""Figure for the optional scalability benchmark (training vs volume, latency and throughput vs concurrency)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from olist_wp3.config import FIG_DIR
from olist_wp3.plotting import AMBER, BLUE, GRID_COL, NAVY, SLATE, TEAL, apply_style, clean_axes

SLA_MS = 150.0
PROD_YEAR_ROWS = 1_800_000
ENDPOINT_STYLE = {"score": (BLUE, "Fast path (dot product)"), "score_sklearn": (AMBER, "sklearn pipeline")}


def _extrapolate(ax, xs: list[float], ys: list[float], k: float | None, color: str) -> None:
    """Dashed power-law continuation from the last measured point to one production year of rows."""
    if k is None or not xs or xs[-1] >= PROD_YEAR_ROWS:
        return
    x_end = np.array([xs[-1], PROD_YEAR_ROWS], dtype=float)
    ax.plot(x_end, ys[-1] * (x_end / xs[-1]) ** k, ls=":", color=color, lw=1.4)
    ax.plot([PROD_YEAR_ROWS], [ys[-1] * (PROD_YEAR_ROWS / xs[-1]) ** k], marker="o", mfc="white", color=color, ms=5)


def _training_panel(ax, tr: dict) -> None:
    n_real = tr["n_real_gold_rows"]
    series = [("feature_build", TEAL, "PIT feature build",
               [r["silver_orders"] for r in tr["feature_build"]], [r["seconds"] for r in tr["feature_build"]])]
    for model, color, label in (("Logistic_Regression", BLUE, "Logistic regression fit"), ("LightGBM", AMBER, "LightGBM fit")):
        pts = [r for r in tr["model_training"] if r["model"] == model and not r["skipped"]]
        series.append((model, color, label, [r["n_rows"] for r in pts], [r["seconds_median"] for r in pts]))

    for key, color, label, xs, ys in series:
        k = tr["scaling"][key]["k"]
        ax.plot(xs, ys, "o-", color=color, ms=5, label=f"{label} (t ∝ N^{k})")
        _extrapolate(ax, xs, ys, k, color)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(7_000, 3_000_000)
    y0, y1 = ax.get_ylim()
    ax.axvspan(n_real, 3_000_000, color=GRID_COL, alpha=0.3, lw=0)
    ax.axvline(PROD_YEAR_ROWS, color=SLATE, ls="--", lw=1)
    y_mid = float(y0 * 6.0)
    ax.text(PROD_YEAR_ROWS * 0.72, y_mid, "1.8M rows =\n1 year at\n150k/month", color=SLATE, fontsize=7.5, ha="right", va="center")
    ax.text(n_real * 1.08, y0 * 1.15, "beyond the real data:\nresampled rows", color=SLATE, fontsize=7.5, va="bottom")
    ax.set_xlabel("Rows (orders)")
    ax.set_ylabel("Wall time (s, log)")
    ax.set_title("Training time grows about linearly with volume")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    clean_axes(ax, "both")


def make_scalability_figure(results: dict) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    if results.get("training"):
        _training_panel(axes[0], results["training"])
    else:
        axes[0].set_axis_off()

    sv = results.get("serving")
    handles, labels = [], []
    for ax, metric, ylabel, title in (
        (axes[1], "p95_ms", "p95 latency (ms, log)", "p95 latency vs concurrent clients"),
        (axes[2], "throughput_rps", "Requests per second", "Throughput vs concurrent clients"),
    ):
        if not sv:
            ax.set_axis_off()
            continue
        for run in sv["runs"]:
            ls = "-" if run["workers"] == 1 else "--"
            for endpoint, rows in run["endpoints"].items():
                color, label = ENDPOINT_STYLE[endpoint]
                (h,) = ax.plot([r["concurrency"] for r in rows], [r[metric] for r in rows], "o", ls=ls, color=color, ms=4)
                if metric == "p95_ms":
                    handles.append(h)
                    labels.append(f"{label}, {run['workers']} worker{'s' if run['workers'] > 1 else ''}")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sv["concurrency_levels"])
        ax.set_xticklabels([str(c) for c in sv["concurrency_levels"]])
        ax.set_xlabel("Concurrent clients")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if metric == "p95_ms":
            ax.set_yscale("log")
            ax.axhline(SLA_MS, color=NAVY, lw=1.2)
            ax.text(sv["concurrency_levels"][0], SLA_MS * 1.1, "150 ms checkout SLA", color=NAVY, fontsize=7.5)
        clean_axes(ax, "both")

    tr = results.get("training")
    skipped = sorted({r["n_rows"] for r in tr["model_training"] if r["skipped"]}) if tr else []
    if skipped:
        fig.text(0.01, 0.015, "Open circles and dotted lines: power-law extrapolation; "
                 f"{', '.join(f'{n / 1e6:g}M' for n in skipped)} rows were skipped (not enough free RAM).",
                 fontsize=7.5, color=SLATE, ha="left", va="bottom")
    if handles:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.68, 0.0), ncol=2, fontsize=8, frameon=False)
    plt.tight_layout(rect=(0, 0.09, 1, 1))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig_p6_scalability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
