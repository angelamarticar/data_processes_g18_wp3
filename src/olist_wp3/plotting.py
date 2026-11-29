"""Shared matplotlib visual identity (Team 18 Olist executive palette)."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY = "#0F172A"
BLUE = "#1E3A8A"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#DC2626"
SLATE = "#64748B"
PURPLE = "#6D28D9"
LIGHT_BG = "#F8FAFC"
GRID_COL = "#CBD5E1"


def apply_style() -> None:
    """Apply uniform publication styling across all WP3 figures."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.edgecolor": GRID_COL,
        "axes.linewidth": 0.9,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })


def clean_axes(ax, grid_axis: str | None = "y") -> None:
    """Remove top/right spines and apply subtle dashed grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis == "both":
        ax.grid(True, linestyle="--", alpha=0.35)
    elif grid_axis in {"x", "y"}:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.35)


def save_figure(fig: plt.Figure, dst_path: Path, dpi: int = 300) -> None:
    """Tight-layout and save figure cleanly."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(dst_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
