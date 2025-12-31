"""
Data preprocessing utilities for Anchor ML pipelines.
"""

from __future__ import annotations

from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd


def handle_missing(df: pd.DataFrame, fill_values: dict | None = None) -> pd.DataFrame:
    """Fill missing values with provided defaults or column means."""
    df = df.copy()
    if fill_values:
        df.fillna(fill_values, inplace=True)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col].fillna(df[col].mean(), inplace=True)
    df.fillna("unknown", inplace=True)
    return df


def min_max_scale(
    df: pd.DataFrame, feature_ranges: dict[str, Tuple[float, float]], columns: Iterable[str]
) -> pd.DataFrame:
    """Apply min-max scaling to selected columns using provided ranges."""
    df = df.copy()
    for col in columns:
        min_val, max_val = feature_ranges.get(col, (df[col].min(), df[col].max()))
        if max_val == min_val:
            df[col] = 0.0
        else:
            df[col] = (df[col] - min_val) / (max_val - min_val)
    return df


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Convenience wrapper for a standard cleaning pass."""
    df = handle_missing(df)
    df = df.drop_duplicates()
    return df.reset_index(drop=True)

