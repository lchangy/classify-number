"""Inference script to evaluate Uniform vs Normal classifier on fresh samples."""

from __future__ import annotations

import argparse
import random
from typing import Tuple

import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> None:
    """Set seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def generate_dataset(samples_per_class: int, input_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate balanced Uniform(0,1) vs Normal(0,1) dataset."""

    uniform = np.random.uniform(low=0.0, high=1.0, size=(samples_per_class, input_dim))
    normal = np.random.normal(loc=0.0, scale=1.0, size=(samples_per_class, input_dim))

    data = np.vstack([uniform, normal]).astype(np.float32)
    labels = np.concatenate(
        [np.zeros(samples_per_class, dtype=np.int64), np.ones(samples_per_class, dtype=np.int64)]
    )

    indices = np.random.permutation(len(data))
    data = data[indices]
    labels = labels[indices]

    inputs = torch.from_numpy(data).reshape(-1, input_dim)
    targets = torch.from_numpy(labels)
    return inputs, targets


class BobNet1D(nn.Module):
    """Bob's baseline MLP for 1D input."""

    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(1, 64),
            nn.Sigmoid(),
            nn.Linear(64, 32),
            nn.Sigmoid(),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class BobNet2D(nn.Module):
    """Bob's baseline MLP for 2D input."""

    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(2, 64),
            nn.Sigmoid(),
            nn.Linear(64, 32),
            nn.Sigmoid(),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def select_model(input_dim: int) -> nn.Module:
    if input_dim == 1:
        return BobNet1D()
    if input_dim == 2:
        return BobNet2D()
    raise ValueError("input_dim must be 1 or 2")


def evaluate(model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        logits = model(inputs)
        preds = torch.argmax(logits, dim=1)
        correct = (preds == targets).sum().item()
    return correct / len(targets) if len(targets) else 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained Uniform vs Normal classifier")
    parser.add_argument("--model-path", type=str, default="model.pth", help="Path to saved model state")
    parser.add_argument(
        "--input-dim", type=int, choices=[1, 2], default=1, help="Dimensionality of input samples"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    model = select_model(args.input_dim)
    state = torch.load(args.model_path, map_location="cpu")
    model.load_state_dict(state)

    inputs, targets = generate_dataset(samples_per_class=1000, input_dim=args.input_dim)
    accuracy = evaluate(model, inputs, targets)
    print(f"Test accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
