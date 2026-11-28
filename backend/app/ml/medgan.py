from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from backend.app.services.inspection_service import _detect_identifier_columns


@dataclass
class ColumnSpec:
    name: str
    kind: str  # "numeric" | "categorical"
    is_integer: bool = False
    min_val: float = 0.0
    max_val: float = 1.0
    fill_val: float = 0.0
    categories: List[str] = field(default_factory=list)
    start_idx: int = 0
    end_idx: int = 0


class TabularTransform:
    """Fits strictly on Train split and transforms/inverse-transforms mixed clinical CSVs into [0, 1]."""

    def __init__(self, target_column: Optional[str] = None):
        self.specs: List[ColumnSpec] = []
        self.input_dim: int = 0
        self.target_column: Optional[str] = target_column
        self.target_classes: List[str] = []
        self.dropped_id_cols: List[str] = []

    def fit_transform(self, train_df: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        id_cols = _detect_identifier_columns(train_df)
        self.dropped_id_cols = sorted(id_cols)
        work_df = train_df.drop(
            columns=[c for c in train_df.columns if str(c) in id_cols], errors="ignore"
        )
        if work_df.empty:
            work_df = train_df.copy()

        y_indices: Optional[np.ndarray] = None
        if self.target_column and self.target_column in work_df.columns:
            y_series = work_df[self.target_column].fillna("0").astype(str)
            self.target_classes = sorted(y_series.unique().tolist())
            cls_map = {c: i for i, c in enumerate(self.target_classes)}
            y_indices = y_series.map(cls_map).to_numpy(dtype=np.int64)
            feature_df = work_df.drop(columns=[self.target_column])
        else:
            feature_df = work_df

        self.specs = []
        arrays: List[np.ndarray] = []
        cursor = 0

        for col in feature_df.columns:
            series = feature_df[col]
            col_name = str(col)

            if pd.api.types.is_bool_dtype(series):
                vals = series.fillna(False).astype(int).astype(str).tolist()
                cats = sorted(set(vals)) or ["0", "1"]
                encoded = np.zeros((len(feature_df), len(cats)), dtype=np.float32)
                cat_idx = {c: i for i, c in enumerate(cats)}
                for r, v in enumerate(vals):
                    encoded[r, cat_idx[v]] = 1.0
                self.specs.append(
                    ColumnSpec(
                        name=col_name,
                        kind="categorical",
                        categories=cats,
                        start_idx=cursor,
                        end_idx=cursor + len(cats),
                    )
                )
                arrays.append(encoded)
                cursor += len(cats)
                continue

            if pd.api.types.is_numeric_dtype(series):
                numeric = pd.to_numeric(series, errors="coerce")
                fill_val = float(numeric.median()) if numeric.notna().any() else 0.0
                numeric = numeric.fillna(fill_val)
                arr = numeric.to_numpy(dtype=np.float32)
                is_int = bool(np.all(np.isclose(arr, np.round(arr))))
                c_min = float(np.min(arr))
                c_max = float(np.max(arr))
                span = (c_max - c_min) if (c_max - c_min) > 1e-8 else 1.0
                normed = np.clip((arr - c_min) / span, 0.0, 1.0).reshape(-1, 1)
                self.specs.append(
                    ColumnSpec(
                        name=col_name,
                        kind="numeric",
                        is_integer=is_int,
                        min_val=c_min,
                        max_val=c_max,
                        fill_val=fill_val,
                        start_idx=cursor,
                        end_idx=cursor + 1,
                    )
                )
                arrays.append(normed)
                cursor += 1
            else:
                filled = series.fillna("Unknown").astype(str)
                top_cats = filled.value_counts().head(20).index.tolist()
                cats = sorted(top_cats) if top_cats else ["Unknown"]
                cat_idx = {c: i for i, c in enumerate(cats)}
                encoded = np.zeros((len(feature_df), len(cats)), dtype=np.float32)
                for r, v in enumerate(filled):
                    encoded[r, cat_idx.get(v, 0)] = 1.0
                self.specs.append(
                    ColumnSpec(
                        name=col_name,
                        kind="categorical",
                        categories=cats,
                        start_idx=cursor,
                        end_idx=cursor + len(cats),
                    )
                )
                arrays.append(encoded)
                cursor += len(cats)

        self.input_dim = cursor
        if not arrays:
            raise ValueError("Dataset contains no usable feature columns for MedGAN synthesis.")
        return np.hstack(arrays).astype(np.float32), y_indices

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Transform validation/test rows using parameters fitted exclusively on Train."""
        y_indices: Optional[np.ndarray] = None
        if self.target_column and self.target_column in df.columns and self.target_classes:
            cls_map = {c: i for i, c in enumerate(self.target_classes)}
            y_indices = (
                df[self.target_column].fillna("0").astype(str).map(cls_map).fillna(0).to_numpy(dtype=np.int64)
            )

        arrays: List[np.ndarray] = []
        for spec in self.specs:
            if spec.name not in df.columns:
                width = spec.end_idx - spec.start_idx
                arrays.append(np.zeros((len(df), width), dtype=np.float32))
                continue

            series = df[spec.name]
            if spec.kind == "numeric":
                numeric = pd.to_numeric(series, errors="coerce").fillna(spec.fill_val)
                arr = numeric.to_numpy(dtype=np.float32)
                span = (spec.max_val - spec.min_val) if (spec.max_val - spec.min_val) > 1e-8 else 1.0
                normed = np.clip((arr - spec.min_val) / span, 0.0, 1.0).reshape(-1, 1)
                arrays.append(normed)
            else:
                filled = series.fillna("Unknown").astype(str)
                cat_idx = {c: i for i, c in enumerate(spec.categories)}
                encoded = np.zeros((len(df), len(spec.categories)), dtype=np.float32)
                for r, v in enumerate(filled):
                    encoded[r, cat_idx.get(v, 0)] = 1.0
                arrays.append(encoded)
        return np.hstack(arrays).astype(np.float32), y_indices

    def inverse_transform(
        self, matrix: np.ndarray, y_indices: Optional[np.ndarray] = None
    ) -> pd.DataFrame:
        out: Dict[str, Any] = {}
        for spec in self.specs:
            block = matrix[:, spec.start_idx : spec.end_idx]
            if spec.kind == "numeric":
                vals = np.clip(block[:, 0], 0.0, 1.0)
                span = (spec.max_val - spec.min_val) if (spec.max_val - spec.min_val) > 1e-8 else 0.0
                scaled = vals * span + spec.min_val
                if spec.is_integer:
                    scaled = np.round(scaled).astype(int)
                else:
                    scaled = np.round(scaled, 4)
                out[spec.name] = scaled
            else:
                indices = np.argmax(block, axis=1)
                out[spec.name] = [spec.categories[int(i)] for i in indices]

        if self.target_column and y_indices is not None and self.target_classes:
            raw_labels = [self.target_classes[int(i) % len(self.target_classes)] for i in y_indices]
            try:
                out[self.target_column] = [int(float(v)) if float(v).is_integer() else float(v) for v in raw_labels]
            except ValueError:
                out[self.target_column] = raw_labels
        return pd.DataFrame(out)

    def to_state_dict(self) -> Dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "target_column": self.target_column,
            "target_classes": self.target_classes,
            "dropped_id_cols": self.dropped_id_cols,
            "specs": [
                {
                    "name": s.name,
                    "kind": s.kind,
                    "is_integer": s.is_integer,
                    "min_val": s.min_val,
                    "max_val": s.max_val,
                    "fill_val": s.fill_val,
                    "categories": s.categories,
                    "start_idx": s.start_idx,
                    "end_idx": s.end_idx,
                }
                for s in self.specs
            ],
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "TabularTransform":
        obj = cls(target_column=state.get("target_column"))
        obj.input_dim = int(state["input_dim"])
        obj.target_classes = list(state.get("target_classes", []))
        obj.dropped_id_cols = list(state.get("dropped_id_cols", []))
        obj.specs = [ColumnSpec(**s) for s in state["specs"]]
        return obj


class MedGANAutoencoder(nn.Module):
    """Autoencoder projecting mixed EHR features into a smooth continuous latent space."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, num_classes: int = 0):
        super().__init__()
        self.num_classes = num_classes
        mid_dim = max(96, min(256, (input_dim + num_classes) * 3))
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + num_classes, mid_dim),
            nn.Tanh(),
            nn.Linear(mid_dim, hidden_dim),
            nn.Tanh(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim + num_classes, mid_dim),
            nn.Tanh(),
            nn.Linear(mid_dim, input_dim),
            nn.Sigmoid(),
        )

    def forward(
        self, x: torch.Tensor, y_onehot: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        enc_in = torch.cat([x, y_onehot], dim=1) if (self.num_classes > 0 and y_onehot is not None) else x
        z = self.encoder(enc_in)
        dec_in = torch.cat([z, y_onehot], dim=1) if (self.num_classes > 0 and y_onehot is not None) else z
        recon = self.decoder(dec_in)
        return recon, z

    def decode(
        self, z: torch.Tensor, y_onehot: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        dec_in = torch.cat([z, y_onehot], dim=1) if (self.num_classes > 0 and y_onehot is not None) else z
        return self.decoder(dec_in)


class MedGANGenerator(nn.Module):
    """Class-conditioned residual generator producing latent codes for MedGAN's decoder."""

    def __init__(self, latent_dim: int = 64, hidden_dim: int = 64, num_classes: int = 0):
        super().__init__()
        self.num_classes = num_classes
        self.proj = nn.Linear(latent_dim + num_classes, hidden_dim)
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )

    def forward(
        self, z: torch.Tensor, y_onehot: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        inp = torch.cat([z, y_onehot], dim=1) if (self.num_classes > 0 and y_onehot is not None) else z
        h = torch.tanh(self.proj(inp))
        h = h + self.block1(h)
        h = h + self.block2(h)
        return torch.tanh(h)


class MedGANDiscriminator(nn.Module):
    """Class-conditioned discriminator with minibatch averaging."""

    def __init__(self, input_dim: int, num_classes: int = 0):
        super().__init__()
        self.num_classes = num_classes
        in_features = input_dim * 2 + num_classes
        self.net = nn.Sequential(
            nn.Linear(in_features, 160),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.15),
            nn.Linear(160, 80),
            nn.LeakyReLU(0.2),
            nn.Linear(80, 1),
        )

    def forward(
        self, x: torch.Tensor, y_onehot: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_mean = x.mean(dim=0, keepdim=True).expand_as(x)
        parts = [x, batch_mean]
        if self.num_classes > 0 and y_onehot is not None:
            parts.append(y_onehot)
        return self.net(torch.cat(parts, dim=1))
