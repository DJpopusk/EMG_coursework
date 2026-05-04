# EMG handwriting experiments

Clean notebook-based version of the EMG handwriting project.

## Project Structure

- `HCMYO-A/` - new HCMYO-A dataset.
- `data_8ch_EMG/` + `dataset_metadata.json` - original EMG handwriting dataset.
- `dataset_analys/` - main student-work notebooks:
  - `01_preanalys.ipynb` - prepared dataset comparison and raw HCMYO-A checks, no saved reports.
  - `02_preprocessing.ipynb` - bandpass, notch, resample to 500 Hz, saves `.npz`.
  - `03_experiment1.ipynb` - original dataset, training from scratch.
  - `04_experiment2.ipynb` - pretrain original, fine-tune HCMYO-A.
  - `05_experiment3.ipynb` - HCMYO-A, training from scratch.
  - `06_experiment4.ipynb` - pretrain HCMYO-A, fine-tune original.
- `models/` - three CNN-Transformer variants with different augmentation presets.
- `utils/` - shared preprocessing, dataset, training, evaluation, and plotting helpers.
- `reports/` - created by training notebooks only.

## Preprocessing

The preprocessing notebook applies:

- Butterworth bandpass filter.
- 50 Hz notch filter.
- Resampling to 500 Hz for both datasets.

It writes:

- `dataset_analys/hcmyo_preprocessed.npz`
- `dataset_analys/original_preprocessed.npz`

## Model Selection

Training notebooks can run one model or all model variants:

```python
SELECTED_MODELS = ["cnn_transformer"]  # one model
SELECTED_MODELS = ["all"]              # all three models
```

Available names:

- `cnn_transformer`
- `cnn_transformer_augm_3`
- `cnn_transformer_loso_v2`

## Experiments

Training notebooks are configured for:

- CUDA by default.
- 500 maximum epochs.
- Maximum within-subject CV folds.
- Maximum joint subject folds.

Reports are saved only by notebooks `03-06`:

- `reports/experiment1/`
- `reports/experiment2/`
- `reports/experiment3/`
- `reports/experiment4/`

## Setup

```bash
pip install -r requirements.txt
```

Check CUDA:

```bash
python - <<'PY'
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no cuda")
PY
```

Run notebooks in order:

1. `02_preprocessing.ipynb`
2. one or more experiment notebooks from `03` to `06`
