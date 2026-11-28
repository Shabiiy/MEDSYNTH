"""Baseline CTGAN and TVAE tabular synthesizers fitted strictly on the Train split."""
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from ctgan import CTGAN, TVAE

from backend.app.ml.medgan import postprocess_synthetic_dataframe
from backend.app.services.inspection_service import (
    BIOLOGICAL_ZERO_MISSING_COLS,
    _detect_identifier_columns,
)


def prepare_tabular_train_frame(
    train_df: pd.DataFrame, target_column: Optional[str] = None
) -> Tuple[pd.DataFrame, List[str]]:
    """Drop identifiers and impute biological zeros strictly using Train medians."""
    id_cols = _detect_identifier_columns(train_df)
    clean = train_df.drop(
        columns=[c for c in train_df.columns if str(c) in id_cols], errors="ignore"
    ).copy()
    for col in clean.columns:
        if pd.api.types.is_numeric_dtype(clean[col]):
            s = pd.to_numeric(clean[col], errors="coerce")
            if str(col).strip().lower() in BIOLOGICAL_ZERO_MISSING_COLS and s.gt(0).any():
                s = s.mask(s == 0, np.nan)
            med = float(s.median()) if s.notna().any() else 0.0
            clean[col] = s.fillna(med)
        else:
            clean[col] = clean[col].fillna("Unknown").astype(str)

    discrete_cols: List[str] = []
    for col in clean.columns:
        if not pd.api.types.is_numeric_dtype(clean[col]):
            discrete_cols.append(col)
        elif col == target_column or clean[col].nunique() <= 6:
            clean[col] = clean[col].astype(int)
            discrete_cols.append(col)
    return clean, discrete_cols


def fit_and_sample_baseline(
    model_kind: str,
    train_df: pd.DataFrame,
    sample_count: int,
    target_column: Optional[str] = None,
    epochs: int = 120,
    batch_size: int = 40,
    seed: int = 42,
    cuda: bool = False,
) -> pd.DataFrame:
    """Train CTGAN or TVAE strictly on Train and return post-processed synthetic records."""
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    clean_tr, discrete_cols = prepare_tabular_train_frame(train_df, target_column=target_column)
    bs = max(10, (min(batch_size, max(len(clean_tr), 10)) // 10) * 10)
    if model_kind == "ctgan":
        synth = CTGAN(epochs=epochs, batch_size=bs, pac=10, verbose=False, enable_gpu=cuda)
    elif model_kind == "tvae":
        synth = TVAE(epochs=epochs, batch_size=bs, enable_gpu=cuda)
    else:
        raise ValueError(f"Unsupported baseline kind: {model_kind}")

    synth.fit(clean_tr, discrete_columns=discrete_cols)
    syn_df = synth.sample(sample_count)
    return postprocess_synthetic_dataframe(syn_df, clean_tr, target_column=target_column)
