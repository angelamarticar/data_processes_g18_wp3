"""Single CLI entry point to run any or all phases of the WP3 Olist Data Science pipeline.

Examples:
    uv run python run_pipeline.py                 # Run phases 1 -> 5 + build notebook
    uv run python run_pipeline.py --phases 1 2    # Run only Phase 1 and Phase 2
    uv run python run_pipeline.py --skip-notebook # Run phases 1 -> 5 without rebuilding notebook
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from olist_wp3.config import PROJECT_ROOT, ensure_utf8_stdout

PHASE_SCRIPTS: dict[int, tuple[str, Path]] = {
    1: ("Phase 1: Build Gold Point-in-Time Dataset", PROJECT_ROOT / "scripts" / "01_build_gold_pit_dataset.py"),
    2: ("Phase 2: Validate WP1 Hypotheses (H1, H3, H4)", PROJECT_ROOT / "scripts" / "02_validate_hypotheses.py"),
    3: ("Phase 3: Train & Compare Models (H2)", PROJECT_ROOT / "scripts" / "03_train_compare_models.py"),
    4: ("Phase 4: Business Cost Matrix & Thresholds", PROJECT_ROOT / "scripts" / "04_business_threshold.py"),
    5: ("Phase 5: Grouped SHAP, Error Audit & PSI Drift", PROJECT_ROOT / "scripts" / "05_explainability_errors.py"),
}
NOTEBOOK_SCRIPT = PROJECT_ROOT / "scripts" / "build_executive_notebook.py"


def run_step(label: str, script_path: Path) -> None:
    print(f"\n{'=' * 78}\n>> {label} ({script_path.relative_to(PROJECT_ROOT)})\n{'=' * 78}", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run([sys.executable, "-u", str(script_path)], cwd=str(PROJECT_ROOT))
    if res.returncode != 0:
        raise SystemExit(f"Step failed ({res.returncode}): {label}")
    print(f"-- Completed {label} in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    ensure_utf8_stdout()
    parser = argparse.ArgumentParser(description="Run the modular WP3 Olist late-delivery pipeline.")
    parser.add_argument(
        "--phases",
        type=int,
        nargs="+",
        choices=[1, 2, 3, 4, 5],
        default=[1, 2, 3, 4, 5],
        help="Phases to execute in order (default: 1 2 3 4 5).",
    )
    parser.add_argument(
        "--skip-notebook",
        action="store_true",
        help="Skip regenerating notebooks/WP3_Olist_Late_Delivery.ipynb.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    for p in args.phases:
        label, script = PHASE_SCRIPTS[p]
        run_step(label, script)

    if not args.skip_notebook:
        run_step("Build Executive Walkthrough Notebook", NOTEBOOK_SCRIPT)

    print(f"\nAll requested WP3 pipeline steps finished cleanly in {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
