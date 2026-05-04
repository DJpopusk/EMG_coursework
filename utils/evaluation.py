"""Evaluation helpers used by the training notebooks."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


def seed_everything(seed: int = 42) -> None:
    """Fix random generators for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device) -> dict[str, float]:
    """Compute loss, accuracy, and macro-F1 on one DataLoader."""
    model.eval()
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_items = 0
    y_true = []
    y_pred = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)

            total_loss += float(loss_fn(logits, y).item())
            total_items += y.numel()
            y_true.append(y.cpu().numpy())
            y_pred.append(logits.argmax(dim=1).cpu().numpy())

    if total_items == 0:
        return {"loss": float("nan"), "accuracy": float("nan"), "f1_macro": float("nan")}

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    return {
        "loss": total_loss / total_items,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def aggregate(rows: list[dict]) -> dict[str, float]:
    """Aggregate fold metrics with mean and standard deviation."""
    summary = {}
    for key in ("val_acc", "val_f1", "test_acc", "test_f1"):
        values = [row[key] for row in rows if key in row]
        if values:
            summary[f"{key}_mean"] = float(np.mean(values))
            summary[f"{key}_std"] = float(np.std(values))
    return summary


def save_results(out_dir, rows: list[dict], extra: dict | None = None) -> Path:
    """Save fold rows and summary JSON files inside one report folder."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = dict(extra or {})
    summary["aggregate"] = aggregate(rows)

    (out_dir / "folds.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out_dir
