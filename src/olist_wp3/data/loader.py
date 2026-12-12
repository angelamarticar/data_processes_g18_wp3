"""Raw Olist CSV loader reading from `data/raw/`."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from olist_wp3.config import PROJECT_ROOT, RAW_CSV_FILES, RAW_DATA_DIR


def _portable_label(path: Path) -> str:
    """Format path relative to repository root so audit JSON never leaks local machine paths."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def load_raw_tables(raw_dir: Path = RAW_DATA_DIR) -> tuple[dict[str, pd.DataFrame], str]:
    """Load all 9 Olist CSV tables from `data/raw/`."""
    missing_in_dir = [fname for fname in RAW_CSV_FILES.values() if not (raw_dir / fname).exists()]
    if missing_in_dir:
        raise FileNotFoundError(
            f"Missing raw Olist CSV files in '{_portable_label(raw_dir)}': {missing_in_dir}. "
            "Download the Brazilian E-Commerce Public Dataset by Olist from Kaggle "
            "(https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and extract all 9 CSVs into `data/raw/`."
        )

    tables = {key: pd.read_csv(raw_dir / fname) for key, fname in RAW_CSV_FILES.items()}
    return tables, _portable_label(raw_dir)
