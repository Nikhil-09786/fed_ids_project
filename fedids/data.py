"""Loading, cleaning, splitting and preprocessing TON-IoT network data.

Two protocols:

* ``v1``    – reproduces the original internship pipeline: drops IPs + text columns only,
              keeps duplicates, keeps ``ts``/ports, fits encoders and scaler on the *full*
              dataset before the train/test split.
* ``clean`` – v2 protocol: additionally drops ``ts``/``src_port``/``dst_port``, removes duplicate
              rows *before* splitting, and fits every preprocessing step on the training split only.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from .config import LABEL_COLUMN, META_COLUMNS, TYPE_COLUMN, Config

log = logging.getLogger(__name__)


@dataclass
class DataBundle:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list
    class_names: list
    meta_train: pd.DataFrame          # src_ip / dst_ip / type for the training rows (partitioning only)
    stats: dict = field(default_factory=dict)

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    def select_features(self, names: list) -> "DataBundle":
        idx = [self.feature_names.index(n) for n in names]
        return DataBundle(
            self.X_train[:, idx], self.y_train, self.X_val[:, idx], self.y_val,
            self.X_test[:, idx], self.y_test, list(names), self.class_names,
            self.meta_train, dict(self.stats, n_features=len(names)),
        )


def read_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")  # TON-IoT ships with a BOM
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"'{LABEL_COLUMN}' column not found in {path}")
    return df


def _split_column_types(df: pd.DataFrame) -> tuple[list, list]:
    """Numeric if (almost) every non-'-' value parses as a number, else categorical."""
    numeric, categorical = [], []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            numeric.append(c)
            continue
        parsed = pd.to_numeric(s.replace("-", np.nan), errors="coerce")
        non_missing = s.replace("-", np.nan).notna().sum()
        if non_missing > 0 and parsed.notna().sum() >= 0.99 * non_missing:
            numeric.append(c)
        else:
            categorical.append(c)
    return numeric, categorical


class Preprocessor:
    """Ordinal-encodes categoricals (unknown -> -1) and standardises everything."""

    def __init__(self, log_transform: bool = False):
        self.log_transform = log_transform
        self.numeric: list = []
        self.categorical: list = []
        self.encoder: Optional[OrdinalEncoder] = None
        self.scaler = StandardScaler()

    def _numeric_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[self.numeric].replace("-", np.nan).apply(pd.to_numeric, errors="coerce").fillna(0.0)
        if self.log_transform:  # byte/packet/duration counts are heavy-tailed
            out = np.sign(out) * np.log1p(np.abs(out))
        return out

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        self.numeric, self.categorical = _split_column_types(df)
        if self.categorical:
            self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            self.encoder.fit(df[self.categorical].astype(str))
        self.scaler.fit(self._raw_matrix(df))
        return self

    def _raw_matrix(self, df: pd.DataFrame) -> np.ndarray:
        parts = [self._numeric_frame(df).to_numpy(dtype=np.float64)]
        if self.categorical:
            parts.append(self.encoder.transform(df[self.categorical].astype(str)))
        return np.hstack(parts)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(self._raw_matrix(df)).astype(np.float32)

    @property
    def feature_names(self) -> list:
        return self.numeric + self.categorical


def prepare(cfg: Config, seed: int, df: Optional[pd.DataFrame] = None) -> DataBundle:
    """Return train/val/test arrays for one seed under cfg.protocol and cfg.task."""
    raw = read_raw(cfg.data_path) if df is None else df.copy()
    stats = {"raw_rows": len(raw), "raw_columns": raw.shape[1], "protocol": cfg.protocol}

    target_col = LABEL_COLUMN if cfg.task == "binary" else TYPE_COLUMN
    if target_col not in raw.columns:
        raise ValueError(f"task={cfg.task} needs a '{target_col}' column")

    meta = pd.DataFrame(index=raw.index)
    for c in META_COLUMNS + [TYPE_COLUMN]:
        meta[c] = raw[c].astype(str) if c in raw.columns else "unknown"

    drop = [c for c in cfg.drop_columns() if c in raw.columns]
    features = raw.drop(columns=drop + [c for c in (LABEL_COLUMN, TYPE_COLUMN) if c in raw.columns])
    y_raw = raw[target_col].astype(str)
    stats["dropped_columns"] = drop
    stats["n_features"] = features.shape[1]

    if cfg.protocol == "clean":
        key = pd.concat([features.astype(str), y_raw.rename("__target__")], axis=1)
        dup_mask = key.duplicated(keep="first")
        # rows whose features are identical but whose labels disagree cannot be learned; report them
        stats["conflicting_feature_rows"] = int(
            features.astype(str).duplicated(keep=False).sum() - key.duplicated(keep=False).sum()
        )
        stats["duplicates_removed"] = int(dup_mask.sum())
        keep = ~dup_mask
        features, y_raw, meta = features[keep], y_raw[keep], meta[keep]
    else:
        stats["duplicates_removed"] = 0

    if cfg.task == "binary":
        class_names = ["normal", "attack"]
        y = y_raw.astype(float).astype(int).to_numpy()
    else:
        class_names = sorted(y_raw.unique().tolist())
        lookup = {c: i for i, c in enumerate(class_names)}
        y = y_raw.map(lookup).to_numpy()

    idx = np.arange(len(y))
    idx_trv, idx_test = train_test_split(idx, test_size=cfg.test_size, random_state=seed, stratify=y)
    idx_train, idx_val = train_test_split(
        idx_trv, test_size=cfg.val_size, random_state=seed, stratify=y[idx_trv]
    )

    pre = Preprocessor(log_transform=cfg.log_transform and cfg.protocol == "clean")
    stats["log_transform"] = pre.log_transform
    if cfg.protocol == "v1":
        pre.fit(features)                       # v1: fit on everything (leaks test statistics)
    else:
        pre.fit(features.iloc[idx_train])       # clean: fit on training rows only

    def tx(ix):
        return pre.transform(features.iloc[ix])

    stats.update(
        rows_after_cleaning=len(y), train=len(idx_train), val=len(idx_val), test=len(idx_test),
        class_counts={class_names[k]: int(v) for k, v in zip(*np.unique(y, return_counts=True))},
    )
    log.info("data: %s", stats)
    return DataBundle(
        tx(idx_train), y[idx_train], tx(idx_val), y[idx_val], tx(idx_test), y[idx_test],
        pre.feature_names, class_names, meta.iloc[idx_train].reset_index(drop=True), stats,
    )
