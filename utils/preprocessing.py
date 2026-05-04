"""Simple preprocessing functions for EMG handwriting datasets."""

from __future__ import annotations

import json
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, iirnotch, resample, resample_poly


def bandpass(emg, fs: int, target_fs: int = 500, low: float = 20.0) -> np.ndarray:
    """Apply a 4th-order Butterworth bandpass filter."""
    nyq = fs / 2
    high = min(450.0, nyq - 1.0, target_fs / 2 - 1.0)
    b, a = butter(4, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, emg, axis=0)


def notch(emg, fs: int, freq: float = 50.0, q: float = 30.0) -> np.ndarray:
    """Remove the 50 Hz power-line component."""
    b, a = iirnotch(freq / (fs / 2), q)
    return filtfilt(b, a, emg, axis=0)


def resample_fs(emg, src_fs: int, dst_fs: int = 500) -> np.ndarray:
    """Change sampling rate while preserving signal duration."""
    if src_fs == dst_fs:
        return emg
    div = gcd(int(src_fs), int(dst_fs))
    return resample_poly(emg, up=dst_fs // div, down=src_fs // div, axis=0)


def preprocess_trial(emg, fs: int, target_len: int, target_fs: int = 500) -> np.ndarray:
    """Bandpass, notch, resample to target_fs, then resize to fixed length."""
    emg = bandpass(emg, fs=fs, target_fs=target_fs)
    emg = notch(emg, fs=fs)
    emg = resample_fs(emg, src_fs=fs, dst_fs=target_fs)
    return resample(emg, target_len, axis=0).astype(np.float32)


def target_len_from_lengths(lengths, src_fs: int, target_fs: int = 500, percentile: int = 95) -> int:
    """Convert p-percentile raw length to target sampling rate."""
    length = int(np.percentile(np.asarray(lengths), percentile))
    return int(round(length * target_fs / src_fs))


def normalize_trials(X, method: str = "robust", clip: float | None = 6.0, eps: float = 1e-6):
    """Normalize each trial and channel along time."""
    X = np.asarray(X, dtype=np.float32)
    if method == "zscore":
        center = X.mean(axis=-1, keepdims=True)
        scale = X.std(axis=-1, keepdims=True)
    elif method == "robust":
        center = np.median(X, axis=-1, keepdims=True)
        scale = 1.4826 * np.median(np.abs(X - center), axis=-1, keepdims=True)
    elif method in {None, "none"}:
        return np.clip(X, -clip, clip) if clip is not None else X
    else:
        raise ValueError(f"unknown normalization method: {method}")

    X = (X - center) / (scale + eps)
    return np.clip(X, -clip, clip) if clip is not None else X


def _stratified_subset(indices, labels, size: int, rng) -> np.ndarray:
    """Select a fixed-size subset while preserving class proportions."""
    if len(indices) <= size:
        return rng.permutation(indices)

    subject_labels = labels[indices]
    classes, counts = np.unique(subject_labels, return_counts=True)

    # Allocate the target size proportionally to class counts, then distribute
    # the remaining slots by largest fractional remainder.
    ideal = counts * (size / counts.sum())
    take = np.floor(ideal).astype(int)
    remaining = size - int(take.sum())
    order = np.argsort(-(ideal - take))

    for class_pos in order:
        if remaining == 0:
            break
        if take[class_pos] < counts[class_pos]:
            take[class_pos] += 1
            remaining -= 1

    chosen = []
    for cls, n_take in zip(classes, take):
        class_indices = indices[subject_labels == cls]
        chosen.append(rng.choice(class_indices, size=int(n_take), replace=False))

    return rng.permutation(np.concatenate(chosen))


def pack_by_subject(X_trials, y_trials, subject_trials, seed: int = 42):
    """Convert trial arrays to (subjects, trials, channels, time)."""
    subjects = np.array(sorted(np.unique(subject_trials)))
    groups = {s: np.flatnonzero(subject_trials == s) for s in subjects}
    min_trials = min(len(idx) for idx in groups.values())
    n_time = X_trials.shape[1]
    rng = np.random.default_rng(seed)

    X = np.empty((len(subjects), min_trials, 8, n_time), dtype=np.float32)
    y = np.empty((len(subjects), min_trials), dtype=np.int32)

    for i, subject in enumerate(subjects):
        # Do not take the first min_trials records blindly: raw files are ordered,
        # so a plain prefix can remove later classes such as digit 9.
        idx = _stratified_subset(groups[subject], y_trials, min_trials, rng)
        X[i] = np.transpose(X_trials[idx], (0, 2, 1))
        y[i] = y_trials[idx]
    return X, y, subjects


def load_hcmyo_trials(data_dir):
    """Load raw HCMYO-A digit trials from s_quat files."""
    X, y, subjects = [], [], []
    data_dir = Path(data_dir)

    for subject_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        for digit_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
            if not digit_dir.name.isdigit():
                continue
            for path in sorted(digit_dir.glob("s_quat_*.txt")):
                arr = np.loadtxt(path, delimiter=",")
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                X.append(arr[:, :8].astype(np.float32))
                y.append(int(digit_dir.name))
                subjects.append(subject_dir.name)

    return X, np.array(y, dtype=np.int32), np.array(subjects)


def _original_chunks(path, subject):
    """Extract on-paper chunks from one original .mat recording."""
    mat = loadmat(path, squeeze_me=True, struct_as_record=True)
    emg = mat["export_EMG"].astype(np.float32)
    onpaper = np.asarray(mat["export_OnPaper"]) == 1
    trial = np.asarray(mat["export_Trial"])
    types = np.asarray(mat["export_Type"]).astype(int)

    starts = np.r_[0, np.flatnonzero(trial[1:] != trial[:-1]) + 1]
    ends = np.r_[starts[1:], len(trial)]

    X, y, subjects = [], [], []
    for start, end in zip(starts, ends):
        paper_idx = np.flatnonzero(onpaper[start:end])
        if paper_idx.size == 0:
            continue

        t0 = start + paper_idx[0]
        t1 = start + paper_idx[-1] + 1
        if t1 - t0 < 30:
            continue

        label = np.bincount(types[start:end]).argmax() - 1
        if "15Nov07" in Path(path).name:
            label = label + 1 if label > 3 else label
        if 0 <= label <= 9:
            X.append(emg[t0:t1])
            y.append(label)
            subjects.append(subject)

    return X, y, subjects


def build_dataset_local(metadata_json_path, recordings_root):
    """Load raw original dataset chunks listed in dataset_metadata.json."""
    metadata = json.loads(Path(metadata_json_path).read_text(encoding="utf-8"))
    X, y, subjects = [], [], []

    for row in metadata["recordings"]:
        path = Path(recordings_root) / row["filename"]
        X_part, y_part, s_part = _original_chunks(path, row["subject"])
        X.extend(X_part)
        y.extend(y_part)
        subjects.extend(s_part)

    return X, np.array(y, dtype=np.int32), np.array(subjects)


def save_npz(path, X, y, subjects, sfreq: int):
    """Save preprocessed arrays to compressed npz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=X, y=y, subjects=subjects, sfreq=np.array(sfreq, dtype=np.int32))
    return path
