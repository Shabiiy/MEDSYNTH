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
            nn.Dropout(0.25),
            nn.Linear(64 * 4 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def _augment_batch(xb: torch.Tensor) -> torch.Tensor:
    """Apply label-preserving flip, mild brightness jitter, and sensor noise regularization on Train."""
    if torch.rand(1).item() < 0.5:
        xb = torch.flip(xb, dims=[3])
    jitter = 1.0 + (torch.rand(xb.size(0), 1, 1, 1, device=xb.device) - 0.5) * 0.08
    sensor_noise = torch.randn_like(xb) * 0.03
    return torch.clamp(xb * jitter + sensor_noise, -1.0, 1.0)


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


def bootstrap_ci(values: List[float], n_boot: int = 1000, seed: int = 42) -> Tuple[float, float]:
    """Compute percentile bootstrap 95% confidence interval for scalar values."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0
    if len(arr) == 1:
        v = round(float(arr[0]), 4)
        return v, v
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)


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
    """Train XRayCNN strictly on Train, select best checkpoint on Val (post-warmup loss+acc), evaluate once on Test."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if len(X_train) < 4 or len(np.unique(y_train)) < 2:
        empty = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_score": 0.0, "roc_auc": None, "confusion_matrix": []}
        return {"train": empty, "validation": empty, "test": empty, "best_epoch": 0}

    def _prep(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy((arr.astype(np.float32) * 2.0 - 1.0)[:, np.newaxis, :, :]).to(device)

    tr_x = _prep(X_train)
    tr_y = torch.tensor(y_train, dtype=torch.long, device=device)
    val_x = _prep(X_val) if len(X_val) > 0 else tr_x
    val_y = y_val if len(y_val) > 0 else y_train
    te_x = _prep(X_test) if len(X_test) > 0 else val_x
    te_y = y_test if len(y_test) > 0 else val_y

    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = torch.tensor(counts.sum() / (num_classes * counts), dtype=torch.float32, device=device)

    model = XRayCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    loader = DataLoader(TensorDataset(tr_x, tr_y), batch_size=min(32, len(tr_x)), shuffle=True)

    best_val_loss = float("inf")
    best_val_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    patience = 12
    no_improve = 0
    min_select_epoch = min(10, max(epochs // 3, 1))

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
            val_loss = float(criterion(val_logits, torch.tensor(val_y, dtype=torch.long, device=device)).item())
            val_preds = torch.argmax(val_logits, dim=1).cpu().numpy()
            val_acc = float(accuracy_score(val_y, val_preds))

        # Wait past initial warmup epochs so both Train and Val representations stabilize cleanly
        if epoch >= min_select_epoch and (
            (val_acc > best_val_acc) or (val_acc >= best_val_acc - 0.005 and val_loss < best_val_loss)
        ):
            best_val_acc = max(best_val_acc, val_acc)
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        elif epoch >= min_select_epoch:
            no_improve += 1
            if no_improve >= patience and epoch >= 20:
                break

    if best_epoch == 0:
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = epochs

    model.load_state_dict(best_state)
    model.eval()

    def _eval_split(x_t: torch.Tensor, y_arr: np.ndarray) -> Dict[str, object]:
        with torch.no_grad():
            logits = model(x_t)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
        return _compute_metrics(y_arr, preds, probs, num_classes)

    return {
        "train": _eval_split(tr_x, y_train),
        "validation": _eval_split(val_x, val_y),
        "test": _eval_split(te_x, te_y),
        "best_epoch": best_epoch,
    }


def evaluate_xray_multiseed(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int = 3,
    seeds: Optional[List[int]] = None,
    epochs: int = 25,
) -> Dict[str, object]:
    """Run XRayCNN across multiple seeds and return mean ± std + bootstrap 95% CIs on Test."""
    seeds_list = seeds or [42, 7, 13, 21, 99]
    accs: List[float] = []
    f1s: List[float] = []
    aucs: List[float] = []
    per_seed = []

    for sd in seeds_list:
        res = train_and_evaluate_xray_cnn(
            X_train, y_train, X_val, y_val, X_test, y_test, num_classes=num_classes, epochs=epochs, seed=sd
        )
        te = res["test"]
        accs.append(float(te["accuracy"]))
        f1s.append(float(te["f1_score"]))
        if te.get("roc_auc") is not None:
            aucs.append(float(te["roc_auc"]))
        per_seed.append({"seed": sd, "val_acc": res["validation"]["accuracy"], "test_acc": te["accuracy"], "test_f1": te["f1_score"], "test_auc": te.get("roc_auc")})

    acc_ci = bootstrap_ci(accs)
    f1_ci = bootstrap_ci(f1s)
    auc_ci = bootstrap_ci(aucs) if aucs else (0.0, 0.0)
    return {
        "seeds": seeds_list,
        "per_seed": per_seed,
        "test_accuracy_mean": round(float(np.mean(accs)), 4),
        "test_accuracy_std": round(float(np.std(accs)), 4),
        "test_accuracy_ci95": [acc_ci[0], acc_ci[1]],
        "test_f1_mean": round(float(np.mean(f1s)), 4),
        "test_f1_std": round(float(np.std(f1s)), 4),
        "test_f1_ci95": [f1_ci[0], f1_ci[1]],
        "test_auc_mean": round(float(np.mean(aucs)), 4) if aucs else None,
        "test_auc_std": round(float(np.std(aucs)), 4) if aucs else None,
        "test_auc_ci95": [auc_ci[0], auc_ci[1]] if aucs else None,
    }
