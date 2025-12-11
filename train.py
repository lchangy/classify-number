"""Training script to classify Uniform vs Normal samples using a small MLP."""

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


@dataclass
class TrainConfig:
    samples_per_class: int = 1000
    batch_size: int = 64
    epochs: int = 100
    learning_rate: float = 1e-3
    input_dim: int = 1
    seed: int = 42
    model_path: str = "model.pth"


def build_dataloader(cfg: TrainConfig) -> DataLoader:
    inputs, targets = generate_dataset(cfg.samples_per_class, cfg.input_dim)
    dataset = TensorDataset(inputs, targets)
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)


def select_model(input_dim: int) -> nn.Module:
    if input_dim == 1:
        return BobNet1D()
    if input_dim == 2:
        return BobNet2D()
    raise ValueError("input_dim must be 1 or 2")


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
    model = select_model(cfg.input_dim)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    loss_history = []
    acc_history = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_y.size(0)

        avg_loss = epoch_loss / (cfg.samples_per_class * 2)
        train_acc = accuracy(model, loader)
        loss_history.append(avg_loss)
        acc_history.append(train_acc)
        print(f"Epoch {epoch:03d}: loss={avg_loss:.4f}, accuracy={train_acc:.4f}")

    torch.save(model.state_dict(), cfg.model_path)
    print(f"Saved model to {cfg.model_path}")
    _plot_curves(loss_history, acc_history)


def _plot_curves(loss_history: list[float], acc_history: list[float]) -> None:
    """Plot loss and accuracy curves with matplotlib; save to training_curves.png."""

    if not loss_history or not acc_history:
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping curve plotting. Install with `pip install matplotlib`.")
        return

    epochs = range(1, len(loss_history) + 1)
    plt.figure(figsize=(8, 4))
    plt.plot(epochs, loss_history, label="Loss")
    plt.plot(epochs, acc_history, label="Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title("Training Curves")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    output_path = "training_curves.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved training curves to {output_path}")


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train MLP to detect Uniform vs Normal")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument(
        "--input-dim", type=int, choices=[1, 2], default=1, help="Dimensionality of input samples"
    )
    parser.add_argument("--model-path", type=str, default="model.pth", help="Where to save the model")
    args = parser.parse_args()
    return TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        input_dim=args.input_dim,
        model_path=args.model_path,
    )


def main() -> None:
    cfg = parse_args()
    train(cfg)


if __name__ == "__main__":
    main()
