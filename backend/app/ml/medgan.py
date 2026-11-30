from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from backend.app.services.inspection_service import (
    BIOLOGICAL_ZERO_MISSING_COLS,
    _detect_identifier_columns,
)


def postprocess_synthetic_dataframe(
    syn_df: pd.DataFrame, train_df: pd.DataFrame, target_column: Optional[str] = None
) -> pd.DataFrame:
    """Clip synthetic numeric columns strictly to real Train [min, max] and round integer columns."""
    out = syn_df.copy()
    for col in out.columns:
        if col not in train_df.columns or col == "synthetic_id":
            continue
        if pd.api.types.is_numeric_dtype(train_df[col]) and pd.api.types.is_numeric_dtype(out[col]):
            real_vals = pd.to_numeric(train_df[col], errors="coerce")
            if str(col).strip().lower() in BIOLOGICAL_ZERO_MISSING_COLS and real_vals.gt(0).any():
                real_vals = real_vals.mask(real_vals == 0, np.nan)
            real_valid = real_vals.dropna().to_numpy(dtype=np.float64)
            if len(real_valid) == 0:
                continue
            r_min = float(np.min(real_valid))
            r_max = float(np.max(real_valid))
            clipped = np.clip(pd.to_numeric(out[col], errors="coerce").fillna(float(np.median(real_valid))).to_numpy(dtype=np.float64), r_min, r_max)
            is_int = bool(np.all(np.isclose(real_valid, np.round(real_valid))))
            if is_int:
                out[col] = np.round(clipped).astype(int)
            else:
                out[col] = np.round(clipped, 4)
    if target_column and target_column in out.columns and target_column in train_df.columns:
        if pd.api.types.is_numeric_dtype(train_df[target_column]):
            tv = pd.to_numeric(train_df[target_column], errors="coerce").dropna().to_numpy()
            if len(tv) > 0 and np.all(np.isclose(tv, np.round(tv))):
                out[target_column] = np.round(pd.to_numeric(out[target_column], errors="coerce").fillna(0)).astype(int)
    return out


@dataclass
class ColumnSpec:
    name: str
    kind: str  # "numeric" | "categorical"
    is_integer: bool = False
    min_val: float = 0.0
    max_val: float = 1.0
    fill_val: float = 0.0
    quantile_knots: List[float] = field(default_factory=list)
    categories: List[str] = field(default_factory=list)
    start_idx: int = 0
    end_idx: int = 0


class TabularTransform:
    """Fits strictly on Train split and transforms/inverse-transforms mixed clinical CSVs via smooth quantiles into [0, 1]."""

    def __init__(self, target_column: Optional[str] = None, n_quantiles: int = 17):
        self.specs: List[ColumnSpec] = []
        self.input_dim: int = 0
        self.target_column: Optional[str] = target_column
        self.target_classes: List[str] = []
        self.dropped_id_cols: List[str] = []
        self.n_quantiles: int = n_quantiles

    def fit_transform(
        self, train_df: pd.DataFrame, dp_quantile_sigma: float = 0.0
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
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
        rng_q = np.random.default_rng(42)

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
                # Treat biologically invalid 0s as missing in PIMA-style clinical columns before computing Train stats
                if col_name.strip().lower() in BIOLOGICAL_ZERO_MISSING_COLS and numeric.gt(0).any():
                    numeric = numeric.mask(numeric == 0, np.nan)
                fill_val = float(numeric.median()) if numeric.notna().any() else 0.0
                numeric = numeric.fillna(fill_val)
                arr = numeric.to_numpy(dtype=np.float32)
                is_int = bool(np.all(np.isclose(arr, np.round(arr))))
                c_min = float(np.min(arr))
                c_max = float(np.max(arr))
                span = (c_max - c_min) if (c_max - c_min) > 1e-8 else 1.0

                q_grid = np.linspace(0.0, 1.0, self.n_quantiles)
                knots = np.quantile(arr, q_grid).astype(np.float64)
                if dp_quantile_sigma > 0.0 and len(arr) > 4:
                    noise_scale = (dp_quantile_sigma * span) / max(len(arr), 16)
                    knots = np.clip(knots + rng_q.normal(0.0, noise_scale, size=len(knots)), c_min, c_max)
                    knots = np.sort(knots)
                knots_mono = knots + np.linspace(0.0, 1e-6 * span, len(knots))
                normed = np.clip(np.interp(arr, knots_mono, q_grid), 0.0, 1.0).reshape(-1, 1)

                self.specs.append(
                    ColumnSpec(
                        name=col_name,
                        kind="numeric",
                        is_integer=is_int,
                        min_val=c_min,
                        max_val=c_max,
                        fill_val=fill_val,
                        quantile_knots=[round(float(k), 6) for k in knots],
                        start_idx=cursor,
                        end_idx=cursor + 1,
                    )
                )
                arrays.append(normed.astype(np.float32))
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
                numeric = pd.to_numeric(series, errors="coerce")
                if spec.name.strip().lower() in BIOLOGICAL_ZERO_MISSING_COLS and spec.min_val > 0:
                    numeric = numeric.mask(numeric == 0, np.nan)
                numeric = numeric.fillna(spec.fill_val)
                arr = numeric.to_numpy(dtype=np.float32)
                span = (spec.max_val - spec.min_val) if (spec.max_val - spec.min_val) > 1e-8 else 1.0
                if spec.quantile_knots and len(spec.quantile_knots) >= 2:
                    knots = np.array(spec.quantile_knots, dtype=np.float64)
                    q_grid = np.linspace(0.0, 1.0, len(knots))
                    knots_mono = knots + np.linspace(0.0, 1e-6 * span, len(knots))
                    normed = np.clip(np.interp(arr, knots_mono, q_grid), 0.0, 1.0).reshape(-1, 1)
                else:
                    normed = np.clip((arr - spec.min_val) / span, 0.0, 1.0).reshape(-1, 1)
                arrays.append(normed.astype(np.float32))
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
                if spec.quantile_knots and len(spec.quantile_knots) >= 2:
                    knots = np.array(spec.quantile_knots, dtype=np.float64)
                    q_grid = np.linspace(0.0, 1.0, len(knots))
                    scaled = np.interp(vals, q_grid, knots)
                else:
                    span = (spec.max_val - spec.min_val) if (spec.max_val - spec.min_val) > 1e-8 else 0.0
                    scaled = vals * span + spec.min_val
                scaled = np.clip(scaled, spec.min_val, spec.max_val)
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
            "n_quantiles": self.n_quantiles,
            "specs": [
                {
                    "name": s.name,
                    "kind": s.kind,
                    "is_integer": s.is_integer,
                    "min_val": s.min_val,
                    "max_val": s.max_val,
                    "fill_val": s.fill_val,
                    "quantile_knots": s.quantile_knots,
                    "categories": s.categories,
                    "start_idx": s.start_idx,
                    "end_idx": s.end_idx,
                }
                for s in self.specs
            ],
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "TabularTransform":
        obj = cls(
            target_column=state.get("target_column"),
            n_quantiles=int(state.get("n_quantiles", 17)),
        )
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
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        mid_dim = max(32, min(96, (input_dim + num_classes) * 3))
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
        # Skip path from latent dims lets G pass clean correlated marginals without AE bottleneck collapse
        self.dec_skip = nn.Linear(hidden_dim + num_classes, input_dim)

    def forward(
        self, x: torch.Tensor, y_onehot: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        enc_in = torch.cat([x, y_onehot], dim=1) if (self.num_classes > 0 and y_onehot is not None) else x
        z = self.encoder(enc_in)
        recon = self.decode(z, y_onehot)
        return recon, z

    def decode(
        self, z: torch.Tensor, y_onehot: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        dec_in = torch.cat([z, y_onehot], dim=1) if (self.num_classes > 0 and y_onehot is not None) else z
        raw_dec = self.decoder[0:3](dec_in)
        return torch.sigmoid(raw_dec + 2.2 * self.dec_skip(dec_in))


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
    """Class-conditioned discriminator with minibatch averaging for dynamic adversarial signal."""

    def __init__(self, input_dim: int, num_classes: int = 0):
        super().__init__()
        self.num_classes = num_classes
        in_features = input_dim * 2 + num_classes
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 1),
        )

    def forward(
        self, x: torch.Tensor, y_onehot: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_mean = x.mean(dim=0, keepdim=True).expand_as(x)
        parts = [x, batch_mean]
        if self.num_classes > 0 and y_onehot is not None:
            parts.append(y_onehot)
        return self.net(torch.cat(parts, dim=1))
