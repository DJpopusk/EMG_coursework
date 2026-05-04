"""Plotting helpers shared by EDA / preprocessing notebooks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------------------------------- #
# Per-trial plots                                                              #
# --------------------------------------------------------------------------- #

def plot_emg_trial(trial, *, fs=None, title=None, ax=None):
    """Plot all EMG channels of one trial. `trial` can be (T, C) or (C, T)."""
    arr = np.asarray(trial)
    if arr.shape[0] < arr.shape[1]:    # assume (C, T) when channels are fewer
        arr = arr.T
    T, C = arr.shape

    ax = ax if ax is not None else plt.subplots(figsize=(14, 5))[1]
    t = np.arange(T) / fs if fs else np.arange(T)
    for ch in range(C):
        ax.plot(t, arr[:, ch], linewidth=0.8, label=f"ch {ch + 1}")
    ax.set_xlabel("seconds" if fs else "sample")
    ax.set_ylabel("amplitude")
    if title:
        ax.set_title(title)
    return ax


# --------------------------------------------------------------------------- #
# Counts                                                                      #
# --------------------------------------------------------------------------- #

def plot_class_subject_counts(targets, subjects, *, dataset_name=""):
    """Side-by-side bars: class counts and subject counts."""
    targets = pd.Series(np.asarray(targets))
    subjects = pd.Series(np.asarray(subjects))

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    # Class counts.
    cls = targets.value_counts().sort_index()
    sns.barplot(x=cls.index, y=cls.values, ax=axes[0], color="tab:blue")
    axes[0].set_title(f"{dataset_name} class counts")
    axes[0].set_xlabel("class"); axes[0].set_ylabel("count")

    # Subject counts.
    sub = subjects.value_counts().sort_index()
    sns.barplot(x=sub.index, y=sub.values, ax=axes[1], color="tab:green")
    axes[1].set_title(f"{dataset_name} subject counts")
    axes[1].set_xlabel("subject"); axes[1].set_ylabel("count")

    plt.tight_layout()
    return fig, cls, sub


# --------------------------------------------------------------------------- #
# Channel correlations                                                        #
# --------------------------------------------------------------------------- #

def channel_corr(trials):
    """Concatenate trials along time and compute per-channel correlation."""
    flat = np.concatenate(trials, axis=0)    # (total_time, C)
    return np.corrcoef(flat.T)


def plot_corr_heatmap(corr, *, title="channel correlation"):
    plt.figure(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, square=True)
    plt.title(title); plt.xlabel("channel"); plt.ylabel("channel")
    plt.tight_layout()


# --------------------------------------------------------------------------- #
# PSD                                                                         #
# --------------------------------------------------------------------------- #

def plot_psd_grid(freqs, psd, *, title="PSD", n_cols=4):
    """Plot a (freq x channel) PSD as a 2x4 grid in log scale."""
    n_channels = psd.shape[1]
    n_rows = int(np.ceil(n_channels / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows),
                             sharex=True, sharey=True)
    axes = np.array(axes).ravel()
    for ch in range(n_channels):
        axes[ch].semilogy(freqs, psd[:, ch], color="tab:blue")
        axes[ch].set_title(f"channel {ch + 1}")
        axes[ch].set_xlabel("Hz"); axes[ch].set_ylabel("PSD")
    for ax in axes[n_channels:]:
        ax.axis("off")
    fig.suptitle(title, y=1.02)
    plt.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Trace (handwriting trajectory)                                              #
# --------------------------------------------------------------------------- #

def plot_trace_xy(trace, *, ax=None, title=None, scatter=False):
    """Plot a handwriting trajectory; trace is (N, >=2) with columns (y, x)."""
    arr = np.asarray(trace)
    x, y = arr[:, 1], arr[:, 0]

    ax = ax if ax is not None else plt.subplots(figsize=(4, 4))[1]
    ax.plot(x, y, linewidth=1.5)
    if scatter:
        # Small points show the sampled coordinates along the trajectory.
        ax.scatter(x, y, s=8, alpha=0.45)
    ax.scatter(x[0], y[0], s=20, label="start")
    ax.scatter(x[-1], y[-1], s=20, label="end")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.3)
    if title:
        ax.set_title(title, fontsize=9)
    return ax
