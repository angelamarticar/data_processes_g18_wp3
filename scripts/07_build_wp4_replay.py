"""WP4 build: replay the OOT test (Jun-Aug 2018) through the checkout decision engine.

Writes the Gold tables to data/wp4/gold/*.parquet and data/wp4/wp4.duckdb, and the reconciliation
against Phase 3/4 to outputs/wp4_replay_reconciliation.json. Stops without writing the tables if
the replay does not reproduce Phase 4 Policy D on the OOT test.

Run: uv run python scripts/07_build_wp4_replay.py   (needs Phases 1, 3 and 4)
"""

from __future__ import annotations

import logging
import sys

from olist_wp3.exploitation.data.sources import load_replay_inputs
from olist_wp3.exploitation.data.store import write_gold
from olist_wp3.exploitation.logging_utils import configure_logging
from olist_wp3.exploitation.replay import (
    ReconciliationError,
    build_replay,
    reconciliation_json,
)
from olist_wp3.exploitation.settings import RECONCILIATION_PATH

logger = logging.getLogger("wp4.build")


def main() -> int:
    """Build the replay; return the process exit code."""
    configure_logging()
    inputs = load_replay_inputs()
    try:
        result = build_replay(inputs)
    except ReconciliationError as err:
        RECONCILIATION_PATH.write_text(reconciliation_json(err.report), encoding="utf-8")
        logger.error("%s. Report: %s. Gold tables NOT written.", err, RECONCILIATION_PATH)
        return 1
    write_gold(result.tables, result.engine.shap_ref)
    RECONCILIATION_PATH.write_text(reconciliation_json(result.reconciliation), encoding="utf-8")
    logger.info("Reconciliation report: %s", RECONCILIATION_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
