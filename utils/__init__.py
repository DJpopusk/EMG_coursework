"""Shared helpers for the EMG handwriting project.

The package is split into 5 small modules so each one stays focused:

- preprocessing : EMG filtering, normalization, dataset building from .mat
- dataset       : per-trial Dataset class, flatten npz, fold builders
- training      : training loop, fold runner, freezing rules
- evaluation    : accuracy / F1 aggregation, saving result tables
- visualization : plotting helpers shared by EDA notebooks
"""
