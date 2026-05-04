"""Dataset loading and cross-validation fold helpers."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import Dataset


class EMGDataset(Dataset):
    """Small PyTorch Dataset for arrays shaped as (trials, channels, time)."""

    def __init__(self, X, y):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(np.asarray(y), dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def flatten_npz(path):
    """Load npz and flatten subject dimension into a trial table."""
    data = np.load(Path(path), allow_pickle=False)
    X = data["X"]
    y = data["y"]
    subjects = data["subjects"].astype(str)
    sfreq = int(data["sfreq"]) if "sfreq" in data.files else None

    n_subjects, n_trials, n_channels, n_time = X.shape
    return {
        "X": X.reshape(n_subjects * n_trials, n_channels, n_time).astype(np.float32),
        "y": y.reshape(n_subjects * n_trials).astype(np.int64),
        "subjects": np.repeat(subjects, n_trials),
        "subject_names": subjects,
        "sfreq": sfreq,
    }


@dataclass
class FoldSpec:
    """One train/validation/test split."""

    fold_id: int
    name: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    metadata: dict


def _max_stratified_splits(y):
    """Maximum possible K for StratifiedKFold."""
    _, counts = np.unique(y, return_counts=True)
    return int(counts.min())


def build_within_subject_folds(
    y,
    subjects,
    *,
    subjects_to_use=None,
    outer_splits="max",
    inner_val_ratio=0.2,
    seed=42,
    max_folds=None,
):
    """Build trial-level CV folds inside each subject."""
    subjects_to_use = list(np.unique(subjects)) if subjects_to_use is None else list(subjects_to_use)
    folds = []
    fold_id = 0

    for subject in subjects_to_use:
        subject_idx = np.flatnonzero(subjects == subject)
        subject_y = y[subject_idx]
        n_splits = _max_stratified_splits(subject_y) if outer_splits == "max" else int(outer_splits)
        if n_splits < 2:
            continue

        outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for split_id, (train_val_local, test_local) in enumerate(outer.split(subject_idx, subject_y)):
            train_val_idx = subject_idx[train_val_local]
            test_idx = subject_idx[test_local]

            inner = StratifiedShuffleSplit(
                n_splits=1, test_size=inner_val_ratio, random_state=seed + split_id
            )
            train_local, val_local = next(inner.split(train_val_idx, y[train_val_idx]))

            folds.append(
                FoldSpec(
                    fold_id=fold_id,
                    name=f"within_{subject}_{split_id}",
                    train_idx=train_val_idx[train_local],
                    val_idx=train_val_idx[val_local],
                    test_idx=test_idx,
                    metadata={"protocol": "within_subject", "subject": str(subject)},
                )
            )
            fold_id += 1
            if max_folds is not None and fold_id >= max_folds:
                return folds
    return folds


def build_joint_subject_folds(y, subjects, *, subjects_to_use=None, seed=42, max_folds=None):
    """Build ordered validation/test subject pairs; all remaining subjects are train."""
    subjects_to_use = list(np.unique(subjects)) if subjects_to_use is None else list(subjects_to_use)
    folds = []

    for fold_id, (val_subject, test_subject) in enumerate(itertools.permutations(subjects_to_use, 2)):
        if max_folds is not None and fold_id >= max_folds:
            break
        train_idx = np.flatnonzero(~np.isin(subjects, [val_subject, test_subject]))
        val_idx = np.flatnonzero(subjects == val_subject)
        test_idx = np.flatnonzero(subjects == test_subject)
        folds.append(
            FoldSpec(
                fold_id=fold_id,
                name=f"joint_val_{val_subject}_test_{test_subject}",
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                metadata={
                    "protocol": "joint_training",
                    "val_subject": str(val_subject),
                    "test_subject": str(test_subject),
                },
            )
        )
    return folds


# Short alias used in notebooks.
build_joint_folds = build_joint_subject_folds

def build_halves_folds(
    y,
    subjects,
    *,
    subjects_to_use=None,
    held_out_train_ratio=0.5,
    seed=42,
    max_folds=None,
):
    """Halves protocol: for each ordered pair (val_subject, test_subject),
    split each held-out subject's trials in two halves; one half goes into
    val/test, the other half is added to train (calibration) on top of all
    remaining subjects."""
    subjects_to_use = list(np.unique(subjects)) if subjects_to_use is None else list(subjects_to_use)
    folds = []

    for fold_id, (val_subject, test_subject) in enumerate(itertools.permutations(subjects_to_use, 2)):
        if max_folds is not None and fold_id >= max_folds:
            break

        base_train_idx = np.flatnonzero(~np.isin(subjects, [val_subject, test_subject]))

        val_subject_idx = np.flatnonzero(subjects == val_subject)
        val_split = StratifiedShuffleSplit(
            n_splits=1, train_size=held_out_train_ratio, random_state=seed + fold_id
        )
        val_train_local, val_eval_local = next(val_split.split(val_subject_idx, y[val_subject_idx]))
        val_train_extra = val_subject_idx[val_train_local]
        val_idx = val_subject_idx[val_eval_local]

        test_subject_idx = np.flatnonzero(subjects == test_subject)
        test_split = StratifiedShuffleSplit(
            n_splits=1, train_size=held_out_train_ratio, random_state=seed + fold_id + 10_000
        )
        test_train_local, test_eval_local = next(test_split.split(test_subject_idx, y[test_subject_idx]))
        test_train_extra = test_subject_idx[test_train_local]
        test_idx = test_subject_idx[test_eval_local]

        train_idx = np.concatenate([base_train_idx, val_train_extra, test_train_extra])

        folds.append(
            FoldSpec(
                fold_id=fold_id,
                name=f"halves_val_{val_subject}_test_{test_subject}",
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                metadata={
                    "protocol": "halves",
                    "val_subject": str(val_subject),
                    "test_subject": str(test_subject),
                    "held_out_train_ratio": held_out_train_ratio,
                    "n_train_extra_val": int(len(val_train_extra)),
                    "n_train_extra_test": int(len(test_train_extra)),
                },
            )
        )
    return folds