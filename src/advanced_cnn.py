"""Train and replay a time–frequency CNN on the archived Bonn split."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from src.datasets import BonnWindows
from src.energy import SynapticOperations
from src.train import metrics
from src.utils.seed import seed_everything

SEEDS = (17, 29, 43)
BATCH_SIZE = 128
EPOCHS = 32
PATIENCE = 7


class TimeFrequencyCNN(nn.Module):
    """Fuse convolutional waveform features and a log power spectrum."""

    def __init__(self) -> None:
        super().__init__()
        self.waveform = nn.Sequential(
            nn.Conv1d(1, 24, 9, stride=2, padding=4),
            nn.BatchNorm1d(24),
            nn.SiLU(),
            nn.Conv1d(24, 32, 7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Conv1d(32, 48, 5, stride=2, padding=2),
            nn.BatchNorm1d(48),
            nn.SiLU(),
        )
        self.spectrum = nn.Sequential(nn.Linear(87, 32), nn.SiLU())
        self.classifier = nn.Sequential(
            nn.Linear(128, 32), nn.SiLU(), nn.Dropout(0.15), nn.Linear(32, 2)
        )

    def forward(self, signal: Tensor, spectrum: Tensor) -> Tensor:
        """Return two logits per window."""
        waveform = self.waveform(signal)
        features = torch.cat(
            (waveform.mean(-1), waveform.amax(-1), self.spectrum(spectrum)), dim=1
        )
        return self.classifier(features)


def spectrum(inputs: Tensor) -> Tensor:
    """Compute Hann-windowed log spectral power without the DC bin."""
    samples = inputs[:, 0]
    window = torch.hann_window(samples.shape[-1], periodic=False, dtype=samples.dtype)
    coefficients = torch.fft.rfft(samples * window)[:, 1:]
    return torch.log1p(coefficients.abs().square())


def batches(
    split: BonnWindows, mean: Tensor, scale: Tensor, shuffle: bool = False
) -> DataLoader:
    """Load normalized waveforms and train-standardized spectral features."""
    dataset = TensorDataset(split.inputs, (spectrum(split.inputs) - mean) / scale, split.labels)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)


def predict(model: TimeFrequencyCNN, loader: DataLoader, device: str) -> np.ndarray:
    """Return positive-class scores in split order."""
    model.eval()
    with torch.inference_mode():
        scores = [
            model(signal.to(device), features.to(device)).softmax(1)[:, 1].cpu()
            for signal, features, _ in loader
        ]
    return torch.cat(scores).numpy()


def train(processed: Path, output: Path, device: str) -> None:
    """Fit three seeds and archive each best validation-F1 checkpoint."""
    train_split = BonnWindows(processed / "train.npz")
    validation = BonnWindows(processed / "validation.npz")
    train_spectra = spectrum(train_split.inputs)
    mean = train_spectra.mean(0)
    scale = train_spectra.std(0).clamp_min(1e-6)
    validation_loader = batches(validation, mean, scale)
    labels = validation.labels.numpy()
    rows, best_rows = [], []
    weights = (len(train_split) / (2 * train_split.labels.bincount())).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    for seed in SEEDS:
        seed_everything(seed)
        model = TimeFrequencyCNN().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
        train_loader = batches(train_split, mean, scale, shuffle=True)
        best = {"f1": -1.0, "epoch": 0}
        for epoch in range(1, EPOCHS + 1):
            model.train()
            for signal, features, target in train_loader:
                polarity = 2 * torch.randint(0, 2, (len(signal), 1, 1)) - 1
                optimizer.zero_grad()
                logits = model((signal * polarity).to(device), features.to(device))
                loss = criterion(logits, target.to(device))
                loss.backward()
                optimizer.step()
            scores = predict(model, validation_loader, device)
            row = {"seed": seed, "epoch": epoch, **metrics(labels, scores > 0.5, scores)}
            rows.append(row)
            if row["f1"] > best["f1"]:
                best = row
                torch.save(
                    {"weights": model.state_dict(), "mean": mean, "scale": scale},
                    output / f"waveform-spectrum-seed-{seed}.pt",
                )
            if epoch - best["epoch"] >= PATIENCE:
                break
        best_rows.append(best)
        print(f"Seed {seed}: epoch {best['epoch']}, validation F1 {best['f1']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(output / "validation-epochs.csv", index=False)
    pd.DataFrame(best_rows).to_csv(output / "validation.csv", index=False)


def evaluate(processed: Path, output: Path) -> None:
    """Replay frozen checkpoints on the previously used Bonn test split."""
    test = BonnWindows(processed / "test.npz")
    labels = test.labels.numpy()
    rows, predictions, operations = [], [], []
    for seed in SEEDS:
        checkpoint = torch.load(
            output / f"waveform-spectrum-seed-{seed}.pt", map_location="cpu", weights_only=True
        )
        model = TimeFrequencyCNN()
        model.load_state_dict(checkpoint["weights"])
        counter = SynapticOperations(model, spiking=False)
        scores = predict(model, batches(test, checkpoint["mean"], checkpoint["scale"]), "cpu")
        counter.close()
        predicted = scores > 0.5
        for subset, mask in (("A-E", np.ones(len(test), bool)), ("C-E", np.isin(test.set_ids, list("CDE")))):
            rows.append({"seed": seed, "subset": subset, **metrics(labels[mask], predicted[mask], scores[mask])})
        predictions.append(pd.DataFrame({
            "seed": seed, "window_index": np.arange(len(test)), "recording_id": test.recording_ids,
            "set_id": test.set_ids, "label": labels,
            "prediction": predicted.astype(int), "score": scores,
        }))
        macs = sum(counter.totals.values()) / len(test)
        operations.append({
            "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
            "macs_per_window": macs, "arithmetic_pj_per_window": 4.6 * macs,
        })
    pd.DataFrame(rows).to_csv(output / "test-metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "test-predictions.csv", index=False)
    pd.DataFrame(operations).to_csv(output / "test-energy.csv", index=False)


def main() -> None:
    """Train on development data or explicitly replay the fitted model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("results/advanced-cnn"))
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    archived = Path("results/split-manifest.csv").read_bytes()
    if (args.processed / "split-manifest.csv").read_bytes() != archived:
        parser.error("Prepared split differs from the archived Bonn manifest")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    if args.evaluate:
        evaluate(args.processed, args.output)
    else:
        train(args.processed, args.output, args.device)


if __name__ == "__main__":
    main()
