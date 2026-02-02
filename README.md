# Handwritten Digit Classification (MNIST)

MNIST digit classification pipeline using PyTorch: logistic regression and MLP models, with idempotent preprocessing and retry logic for robustness.

## Setup

```bash
git clone https://github.com/oma-git/handwritten-digit-ml.git
cd handwritten-digit-ml
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

## Pipeline

Run from the project root. Scripts expect the project root on `PYTHONPATH`:

**1. Download and preprocess data**

```bash
# Windows PowerShell
$env:PYTHONPATH = "."; python scripts/prepare_dataset.py
```

Downloads MNIST and writes `data/processed/train.npz` and `test.npz`. Skips processing if files already exist (idempotent).

**2. Train a model**

```bash
$env:PYTHONPATH = "."; python scripts/train_model.py
```

Trains the MLP (15 epochs, SGD) and saves `models/mlp_model.pt`. To train logistic regression instead, change `model_type="mlp"` to `model_type="logistic"` in `scripts/train_model.py` and the save path to `logistic_regression.pt`.

**3. Run inference**

```bash
$env:PYTHONPATH = "."; python scripts/run_inference.py
```

Loads the MLP, runs on the test set, and saves predictions to `predictions.npy`.

On macOS/Linux, use `PYTHONPATH=. python scripts/...` instead of the PowerShell syntax.

## Project structure

- `src/` — core logic: dataset download, preprocessing, models (logistic regression + MLP), training, inference, metrics
- `scripts/` — entry points: `prepare_dataset.py`, `train_model.py`, `run_inference.py`
- `data/raw/`, `data/processed/` — MNIST data (gitignored; created by step 1)
- `models/` — saved model weights (gitignored; created by step 2)

## Requirements

- Python 3.10+
- See `requirements.txt` (PyTorch, torchvision, numpy, pillow)
