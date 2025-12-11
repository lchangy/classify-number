## Overview
Classify whether a random draw comes from Uniform(0, 1) or Normal(0, 1) using small PyTorch MLPs.

## Requirements
- Python 3.10+
- NumPy
- PyTorch

## Setup
```bash
python -m venv .venv
.".venv\Scripts\activate"  # PowerShell on Windows
pip install -e .
```

## Training
- Baseline (BobNet, 1D):
  ```bash
  uv run train.py --epochs 100 --batch-size 64 --lr 0.001 --input-dim 1 --model-path model.pth
  ```
- 2D variant: pass `--input-dim 2`.
- Improved model:
  ```bash
  python train_better.py --epochs 150 --input-dim 1 --model-path model_better.pth
  ```

## Inference
Evaluate a saved baseline model:
```bash
python inference.py --model-path model.pth --input-dim 1
```
Outputs test accuracy on freshly drawn data.
