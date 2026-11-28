from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def detect_target_column(df: pd.DataFrame, requested: Optional[str] = None) -> Optional[str]:
    """Identify the classification target column if present."""
    if requested and requested in df.columns:
        return requested
    priority_names = ("target", "outcome", "diagnosis", "diabetes", "label", "class", "y")
    lower_map = {str(c).lower(): str(c) for c in df.columns}
    for name in priority_names:
        if name in lower_map:
            col = lower_map[name]
            if 2 <= df[col].dropna().nunique() <= 15:
                return col
    for col in reversed(list(df.columns)):
        nunique = df[col].dropna().nunique()
        if 2 <= nunique <= 10:
            return str(col)
    return None


def split_tabular_train_val_test(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Optional[str]]:
    """Deterministically split tabular data 60/20/20 (Train/Val/Test) without leakage."""
    work_df = df.drop_duplicates().reset_index(drop=True)
    target = detect_target_column(work_df, target_column)

    if len(work_df) < 15:
        return work_df.copy(), work_df.iloc[:0].copy(), work_df.iloc[:0].copy(), target

    strat_all = None
    if target is not None:
        y_vals = work_df[target].astype(str)
        counts = y_vals.value_counts()
        if len(counts) >= 2 and counts.min() >= 5:
            strat_all = y_vals

    train_val_df, test_df = train_test_split(
        work_df, test_size=0.20, random_state=seed, stratify=strat_all
    )

    strat_tv = None
    if target is not None and strat_all is not None:
        y_tv = train_val_df[target].astype(str)
        if y_tv.value_counts().min() >= 3:
            strat_tv = y_tv

    train_df, val_df = train_test_split(
        train_val_df, test_size=0.25, random_state=seed, stratify=strat_tv
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
        target,
    )


def split_imaging_train_val_test(
    items: List[Dict[str, str]],
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    """Deterministically split imaging manifest entries 60/20/20 stratified by label."""
    if len(items) < 10:
        return list(items), [], []

    labels = [it.get("label", "Normal") for it in items]
    unique_labels, counts = np.unique(labels, return_counts=True)
    strat_all = labels if (len(unique_labels) >= 2 and counts.min() >= 5) else None

    indices = np.arange(len(items))
    tv_idx, test_idx = train_test_split(
        indices, test_size=0.20, random_state=seed, stratify=strat_all
    )

    tv_labels = [labels[i] for i in tv_idx]
    u_tv, c_tv = np.unique(tv_labels, return_counts=True)
    strat_tv = tv_labels if (len(u_tv) >= 2 and c_tv.min() >= 3) else None

    tr_idx, val_idx = train_test_split(
        tv_idx, test_size=0.25, random_state=seed, stratify=strat_tv
    )
    return (
        [items[i] for i in tr_idx],
        [items[i] for i in val_idx],
        [items[i] for i in test_idx],
    )
