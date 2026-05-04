"""Small training helpers for the experiment notebooks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from utils.dataset import EMGDataset
from utils.evaluation import evaluate


def resolve_device(prefer: str | None = None) -> torch.device:
    """Select CUDA, MPS, or CPU."""
    if prefer:
        # If the notebook asks for a specific device, fail early when it is not available.
        device = torch.device(prefer)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but it is not available")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested, but it is not available")
        return device

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    """Return a readable device name."""
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
        gb = torch.cuda.get_device_properties(device).total_memory / 1024**3
        return f"cuda: {name} ({gb:.1f} GB)"
    if device.type == "mps":
        return "mps: Apple Metal GPU"
    return "cpu"


@dataclass
class TrainConfig:
    """Main hyperparameters for one training run."""

    max_epochs: int = 500
    early_stopping_patience: int = 60
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    monitor: str = "f1_macro"
    batch_size: int = 128
    eval_batch_size: int = 256
    num_workers: int = 0
    cosine_t_max: int | None = None


FREEZE_MODES = ("none", "all_except_head", "all_except_head_and_transformer")


def freeze_model(model, mode: str = "none") -> None:
    """Choose which layers are trainable during fine-tuning."""
    if mode == "none":
        # Full fine-tuning: every layer receives gradients.
        for param in model.parameters():
            param.requires_grad = True
        return

    # First freeze the full pretrained model, then unfreeze only selected blocks.
    for param in model.parameters():
        param.requires_grad = False

    if mode == "all_except_head":
        # Linear classifier only: tests whether pretrained features transfer as-is.
        trainable_parts = [model.cls]
    elif mode == "all_except_head_and_transformer":
        # Adapt temporal dependencies and the classifier, keep lower CNN features fixed.
        trainable_parts = [model.tr, model.norm, model.cls]
    else:
        raise ValueError(f"Unknown freeze mode: {mode}")

    for part in trainable_parts:
        for param in part.parameters():
            param.requires_grad = True


def _loader(X, y, batch_size: int, shuffle: bool, device: torch.device, workers: int):
    """Create a DataLoader from numpy arrays."""
    return DataLoader(
        EMGDataset(X, y),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        # Faster host-to-GPU copies when CUDA is used; harmlessly disabled otherwise.
        pin_memory=device.type == "cuda",
    )


def train_one_fold(model, X, y, fold, cfg: TrainConfig, device, *, label="train", checkpoint_path=None):
    """Train one fold and return validation/test metrics."""
    train_loader = _loader(X[fold.train_idx], y[fold.train_idx], cfg.batch_size, True, device, cfg.num_workers)
    val_loader = _loader(X[fold.val_idx], y[fold.val_idx], cfg.eval_batch_size, False, device, cfg.num_workers)
    test_loader = _loader(X[fold.test_idx], y[fold.test_idx], cfg.eval_batch_size, False, device, cfg.num_workers)

    model.to(device)
    # Freeze modes mark some parameters as requires_grad=False, so optimize only trainable ones.
    params = [param for param in model.parameters() if param.requires_grad]
    if not params:
        raise RuntimeError("No trainable parameters. Check freeze_mode.")

    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.cosine_t_max)
        if cfg.cosine_t_max
        else None
    )
    loss_fn = nn.CrossEntropyLoss()

    # Validation decides which epoch is "best"; test is evaluated only after training.
    best_score = -float("inf")
    best_epoch = -1
    best_state = None
    bad_epochs = 0

    start_epoch = 0
    checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None

    if checkpoint_path is not None and checkpoint_path.exists():
        # Resume long GPU runs from the last saved epoch without losing early-stopping state.
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        if scheduler and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        best_score = ckpt["best_score"]
        best_epoch = ckpt["best_epoch"]
        best_state = ckpt["best_state_dict"]
        bad_epochs = ckpt["bad_epochs"]
        start_epoch = ckpt["epoch"] + 1

        print(f"Resumed {label} from epoch {start_epoch}")

    for epoch in tqdm(range(start_epoch, cfg.max_epochs), desc=label, leave=False):
        model.train()
        for xb, yb in train_loader:
            # non_blocking can overlap CUDA copies with compute when pin_memory=True.
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            if cfg.grad_clip:
                # Transformers can produce large gradients; clipping keeps updates stable.
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            optimizer.step()

        if scheduler:
            scheduler.step()

        val = evaluate(model, val_loader, device)
        score = val[cfg.monitor]
        if score > best_score:
            # Store best weights on CPU so the final model is selected by validation quality.
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            # Save both current state and best state: current state is for resume, best is for final evaluation.
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "best_state_dict": best_state,
                    "bad_epochs": bad_epochs,
                },
                checkpoint_path,
            )

        if bad_epochs >= cfg.early_stopping_patience:
            # Stop when validation has not improved for several epochs.
            break

    # Report validation/test metrics from the best validation epoch, not from the last epoch.
    model.load_state_dict(best_state)
    val = evaluate(model, val_loader, device)
    test = evaluate(model, test_loader, device)

    return {
        "best_epoch": best_epoch,
        "best_val_score": best_score,
        "val_acc": val["accuracy"],
        "val_f1": val["f1_macro"],
        "test_acc": test["accuracy"],
        "test_f1": test["f1_macro"],
        "state_dict": best_state,
    }

def run_folds(folds, X, y, build_model, cfg: TrainConfig, device, *, init_state=None, freeze_mode="none", checkpoint_dir=None):
    """Train one fresh model for every fold."""
    rows = []
    for fold in tqdm(folds, desc="folds"):
        # Each fold starts from a new model; optional init_state is used for transfer learning.
        model = build_model()
        if init_state is not None:
            # strict=False allows small head/name differences while loading pretrained weights.
            model.load_state_dict(init_state, strict=False)
        freeze_model(model, freeze_mode)
        ckpt_path = None
        if checkpoint_dir is not None:
            ckpt_path = Path(checkpoint_dir) / f"{fold.name}.pt"
        result = train_one_fold(model, X, y, fold, cfg, device, label=fold.name, checkpoint_path=ckpt_path)
        rows.append(
            {
                "fold_id": fold.fold_id,
                "fold": fold.name,
                "freeze_mode": freeze_mode,
                "metadata": fold.metadata,
                "best_epoch": result["best_epoch"],
                "best_val_score": result["best_val_score"],
                "val_acc": result["val_acc"],
                "val_f1": result["val_f1"],
                "test_acc": result["test_acc"],
                "test_f1": result["test_f1"],
            }
        )
    return rows


def pretrain_on_dataset(X, y, build_model, cfg: TrainConfig, device, *, val_ratio=0.1, seed=42):
    """Pretrain on one dataset using a small stratified validation split."""
    from sklearn.model_selection import StratifiedShuffleSplit

    split = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    train_idx, val_idx = next(split.split(X, y))
    # During pretraining there is no separate test set; validation is used only to pick best weights.
    fold = type("Fold", (), {"train_idx": train_idx, "val_idx": val_idx, "test_idx": val_idx, "name": "pretrain"})

    model = build_model()
    freeze_model(model, "none")
    return train_one_fold(model, X, y, fold, cfg, device, label="pretrain")
