"""Train a small CPU model to classify two families of synthetic waveforms."""

import os
from time import perf_counter

import matplotlib
import numpy as np
import scipy
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def main() -> None:
    torch.manual_seed(42)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    print(
        f"PyTorch {torch.__version__} | NumPy {np.__version__} | "
        f"SciPy {scipy.__version__} | Matplotlib {matplotlib.__version__}"
    )
    print(f"Device: CPU | PyTorch threads: {torch.get_num_threads()}")

    sample_count, signal_length = 1024, 256
    labels = torch.arange(sample_count) % 2
    time = torch.arange(signal_length) / signal_length
    frequencies = 4 + 14 * labels[:, None] + 2 * torch.rand(sample_count, 1)
    phases = 2 * torch.pi * torch.rand(sample_count, 1)
    signals = torch.sin(2 * torch.pi * frequencies * time + phases)
    signals += 0.25 * torch.randn_like(signals)
    signals = signals.unsqueeze(1)

    order = torch.randperm(sample_count)
    train_indices, valid_indices = order[:768], order[768:]
    loader = DataLoader(
        TensorDataset(signals[train_indices], labels[train_indices]),
        batch_size=32,
        shuffle=True,
    )
    model = nn.Sequential(
        nn.Conv1d(1, 16, kernel_size=9, padding=4),
        nn.ReLU(),
        nn.MaxPool1d(2),
        nn.Conv1d(16, 32, kernel_size=9, padding=4),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(32, 2),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_function = nn.CrossEntropyLoss()
    for epoch in range(1, 5):
        start = perf_counter()
        model.train()
        total_loss = 0.0
        for batch, targets in loader:
            optimizer.zero_grad()
            loss = loss_function(model(batch), targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(targets)

        model.eval()
        with torch.inference_mode():
            predictions = model(signals[valid_indices]).argmax(dim=1)
            accuracy = (predictions == labels[valid_indices]).float().mean().item()
        print(
            f"Epoch {epoch}: loss={total_loss / len(train_indices):.4f}, "
            f"validation accuracy={accuracy:.1%}, time={perf_counter() - start:.2f}s"
        )

    if accuracy < 0.9:
        raise SystemExit("Smoke test failed: validation accuracy below 90%")


if __name__ == "__main__":
    main()
