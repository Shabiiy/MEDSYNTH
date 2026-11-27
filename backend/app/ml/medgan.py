from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple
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
    categories: List[str] = field(default_factory=list)
    start_idx: int = 0
    end_idx: int = 0


class TabularTransform:
    """Fits and inverse-transforms mixed numeric/categorical clinical CSVs into [0, 1] tensors."""

    def __init__(self):
        self.specs: List[ColumnSpec] = []
        self.input_dim: int = 0

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        id_cols = _detect_identifier_columns(df)
        work_df = df.drop(columns=[c for c in df.columns if str(c) in id_cols], errors="ignore")
        if work_df.empty:
            work_df = df.copy()

        arrays: List[np.ndarray] = []
        cursor = 0
        self.specs = []

        for col in work_df.columns:
            series = work_df[col]
            col_name = str(col)

            if pd.api.types.is_bool_dtype(series):
                vals = series.fillna(False).astype(int).astype(str).tolist()
                cats = sorted(set(vals))
                if len(cats) == 0:
                    cats = ["0", "1"]
                encoded = np.zeros((len(work_df), len(cats)), dtype=np.float32)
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
                normed = ((arr - c_min) / span).reshape(-1, 1)
                self.specs.append(
                    ColumnSpec(
                        name=col_name,
                        kind="numeric",
                        is_integer=is_int,
                        min_val=c_min,
                        max_val=c_max,
                        start_idx=cursor,
                        end_idx=cursor + 1,
                    )
                )
                arrays.append(normed)
                cursor += 1
            else:
                filled = series.fillna("Unknown").astype(str)
                # Cap very high-cardinality text columns to top 20 categories
                top_cats = filled.value_counts().head(20).index.tolist()
                cats = sorted(top_cats) if top_cats else ["Unknown"]
                cat_idx = {c: i for i, c in enumerate(cats)}
                encoded = np.zeros((len(work_df), len(cats)), dtype=np.float32)
                for r, v in enumerate(filled):
                    idx = cat_idx.get(v, 0)
                    encoded[r, idx] = 1.0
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
            raise ValueError("Dataset contains no usable columns for MedGAN synthesis.")
        return np.hstack(arrays).astype(np.float32)

    def inverse_transform(self, matrix: np.ndarray) -> pd.DataFrame:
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
        return pd.DataFrame(out)

    def to_state_dict(self) -> Dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "specs": [
                {
                    "name": s.name,
                    "kind": s.kind,
                    "is_integer": s.is_integer,
                    "min_val": s.min_val,
                    "max_val": s.max_val,
                    "categories": s.categories,
                    "start_idx": s.start_idx,
                    "end_idx": s.end_idx,
                }
                for s in self.specs
            ],
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "TabularTransform":
        obj = cls()
        obj.input_dim = int(state["input_dim"])
        obj.specs = [ColumnSpec(**s) for s in state["specs"]]
        return obj


class MedGANAutoencoder(nn.Module):
    """Autoencoder projecting mixed EHR features into a smooth continuous latent space."""

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        mid_dim = max(64, min(256, input_dim * 2))
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, mid_dim),
            nn.Tanh(),
            nn.Linear(mid_dim, hidden_dim),
            nn.Tanh(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, mid_dim),
            nn.Tanh(),
            nn.Linear(mid_dim, input_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z


class MedGANGenerator(nn.Module):
    """Residual generator producing latent codes decoded via MedGAN's pretrained decoder."""

    def __init__(self, latent_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        self.proj = nn.Linear(latent_dim, hidden_dim)
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.proj(z))
        h = h + self.block1(h)
        h = h + self.block2(h)
        return torch.tanh(h)


class MedGANDiscriminator(nn.Module):
    """Discriminator with minibatch averaging to mitigate mode collapse on EHR data."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim * 2, 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_mean = x.mean(dim=0, keepdim=True).expand_as(x)
        augmented = torch.cat([x, batch_mean], dim=1)
        return self.net(augmented)
