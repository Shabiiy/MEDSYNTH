import copy
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


class XRayCNN(nn.Module):
    """Regularized CNN classifier for 64x64 grayscale chest radiographs."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64 * 4 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def _augment_batch(xb: torch.Tensor) -> torch.Tensor:
    """Apply label-preserving horizontal flip and mild brightness jitter on training batches."""
    if torch.rand(1).item() < 0.5:
        xb = torch.flip(xb, dims=[3])
    jitter = 1.0 + (torch.rand(xb.size(0), 1, 1, 1, device=xb.device) - 0.5) * 0.1
    return torch.clamp(xb * jitter, -1.0, 1.0)


def _compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, probs: Optional[np.ndarray], num_classes: int
) -> Dict[str, object]:
    acc = round(float(accuracy_score(y_true, y_pred)), 4)
    prec = round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4)
    rec = round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4)
    f1 = round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes))).tolist()

    auc: Optional[float] = None
    if probs is not None and len(np.unique(y_true)) >= 2:
        try:
            if num_classes == 2:
                auc = round(float(roc_auc_score(y_true, probs[:, 1])), 4)
            elif len(np.unique(y_true)) == num_classes:
                auc = round(float(roc_auc_score(y_true, probs, multi_class="ovr", average="weighted")), 4)
        except Exception:
            auc = None

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": auc,
        "confusion_matrix": cm,
    }


def train_and_evaluate_xray_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int = 3,
    epochs: int = 35,
    seed: int = 42,
) -> Dict[str, object]:
    """Train XRayCNN strictly on Train, select best checkpoint on Val, evaluate once on Test."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    if len(X_train) < 4 or len(np.unique(y_train)) < 2:
        empty = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_score": 0.0, "roc_auc": None, "confusion_matrix": []}
        return {"train": empty, "validation": empty, "test": empty, "best_epoch": 0}

    # Normalize [0, 1] -> [-1, 1] using fixed pixel scale (no leakage)
    def _prep(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy((arr.astype(np.float32) * 2.0 - 1.0)[:, np.newaxis, :, :])

    tr_x = _prep(X_train)
    tr_y = torch.tensor(y_train, dtype=torch.long)
    val_x = _prep(X_val) if len(X_val) > 0 else tr_x
    val_y = y_val if len(y_val) > 0 else y_train
    te_x = _prep(X_test) if len(X_test) > 0 else val_x
    te_y = y_test if len(y_test) > 0 else val_y

    # Class weights for imbalanced cohorts
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = torch.tensor(counts.sum() / (num_classes * counts), dtype=torch.float32)

    model = XRayCNN(num_classes=num_classes)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    loader = DataLoader(TensorDataset(tr_x, tr_y), batch_size=min(16, len(tr_x)), shuffle=True)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    patience = 10
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(_augment_batch(xb))
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x)
            val_loss = float(criterion(val_logits, torch.tensor(val_y, dtype=torch.long)).item())
            val_preds = torch.argmax(val_logits, dim=1).numpy()
            val_acc = float(accuracy_score(val_y, val_preds))

        if (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience and epoch >= 15:
                break

    model.load_state_dict(best_state)
    model.eval()

    def _eval_split(x_t: torch.Tensor, y_arr: np.ndarray) -> Dict[str, object]:
        with torch.no_grad():
            logits = model(x_t)
            probs = torch.softmax(logits, dim=1).numpy()
            preds = np.argmax(probs, axis=1)
        return _compute_metrics(y_arr, preds, probs, num_classes)

    return {
        "train": _eval_split(tr_x, y_train),
        "validation": _eval_split(val_x, val_y),
        "test": _eval_split(te_x, te_y),
        "best_epoch": best_epoch,
    }
