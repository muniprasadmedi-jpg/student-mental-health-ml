"""Secure download, loading and validation of the dataset."""
import hashlib
import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

log = logging.getLogger(__name__)


class DataError(Exception):
    """Raised when the dataset is missing, tampered with or malformed."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_data(path: Path = config.DATA_PATH) -> Path:
    """Download the CSV if absent and verify its checksum (HTTPS only)."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        try:
            with urllib.request.urlopen(config.DATA_URL, timeout=60) as resp:
                tmp.write_bytes(resp.read())
        except OSError as exc:
            raise DataError(f"Download failed: {exc}") from exc
        if _sha256(tmp) != config.DATA_SHA256:
            tmp.unlink()
            raise DataError("Checksum mismatch on downloaded file")
        tmp.replace(path)
    elif _sha256(path) != config.DATA_SHA256:
        raise DataError(f"Checksum mismatch: {path.name}. Delete it and rerun.")
    return path


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Validate columns, keep answered targets and fix non-ordinal codes."""
    needed = config.FEATURES + [config.TARGET, config.WEIGHT, config.GROUP]
    missing = sorted(set(needed) - set(df.columns))
    if missing:
        raise DataError(f"Missing columns: {missing}")
    df = df.loc[df[config.TARGET].notna(), needed].copy()
    if df.empty:
        raise DataError("No rows with an answered target")
    if not df[config.TARGET].between(1, 5).all():
        raise DataError("Target outside 1-5")
    if not (df[config.WEIGHT] > 0).all():
        raise DataError("Survey weights must be positive")
    # Grades 6 ("none of these") and 7 ("not sure") have no rank.
    grades = "q87_self_reported_grades"
    df[grades] = df[grades].where(~df[grades].isin([6, 7]), np.nan)
    return df.reset_index(drop=True)


def load_dataset() -> pd.DataFrame:
    path = ensure_data()
    try:
        raw = pd.read_csv(path)
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataError(f"Could not parse CSV: {exc}") from exc
    df = prepare(raw)
    log.info("Loaded %d answered rows", len(df))
    return df
