"""Improved training script with a deeper MLP for Uniform vs Normal classification."""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def generate_dataset(samples_per_class: int, input_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    uniform = np.random.uniform(low=0.0, high=1.0, size=(samples_per_class, input_dim))
    normal = np.random.normal(loc=0.0, scale=1.0, size=(samples_per_class, input_dim))

    data = np.vstack([uniform, normal]).astype(np.float32)
    labels = np.concatenate(
        [np.zeros(samples_per_class, dtype=np.int64), np.ones(samples_per_class, dtype=np.int64)]
    )

    indices = np.random.permutation(len(data))
    data = data[indices]
    labels = labels[indices]

    return torch.from_numpy(data).reshape(-1, input_dim), torch.from_numpy(labels)


class BetterNet1D(nn.Module):
    """Deeper MLP with ReLU activations for 1D input."""

    def __init__(self, input_dim: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


@dataclass
class TrainConfig:
    samples_per_class: int = 1000
    batch_size: int = 64
    epochs: int = 150
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    input_dim: int = 1
    seed: int = 42
    model_path: str = "model_better.pth"


def build_dataloader(cfg: TrainConfig) -> DataLoader:
    inputs, targets = generate_dataset(cfg.samples_per_class, cfg.input_dim)
    dataset = TensorDataset(inputs, targets)
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)


def accuracy(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            logits = model(batch_x)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)
    return correct / total if total else 0.0


def train(cfg: TrainConfig) -> None:
    set_seed(cfg.seed)
    loader = build_dataloader(cfg)
    model = BetterNet1D(input_dim=cfg.input_dim)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * batch_y.size(0)

        avg_loss = running_loss / (cfg.samples_per_class * 2)
        train_acc = accuracy(model, loader)
        print(f"Epoch {epoch:03d}: loss={avg_loss:.4f}, accuracy={train_acc:.4f}")

    torch.save(model.state_dict(), cfg.model_path)
    print(f"Saved better model to {cfg.model_path}")


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train improved MLP for Uniform vs Normal")
    parser.add_argument("--epochs", type=int, default=150, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for Adam")
    parser.add_argument(
        "--input-dim", type=int, choices=[1, 2], default=1, help="Dimensionality of input samples"
    )
    parser.add_argument("--model-path", type=str, default="model_better.pth", help="Save path")
    args = parser.parse_args()
    return TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        input_dim=args.input_dim,
        model_path=args.model_path,
    )


def main() -> None:
    cfg = parse_args()
    train(cfg)


if __name__ == "__main__":
    main()
