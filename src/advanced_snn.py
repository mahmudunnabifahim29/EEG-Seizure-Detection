"""Train a spectral-temporal feature SNN using the original Bonn validation split."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import periodogram
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
import snntorch as snn
from snntorch import surrogate
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from src.datasets import BonnWindows
from src.energy import SynapticOperations
from src.train import band_powers, metrics
from src.utils.seed import seed_everything


@dataclass(frozen=True)
class Settings:
    """Fixed settings for the feature-driven SNN comparison."""

    samples_per_second: float = 173.61
    steps: int = 12
    hidden_units: int = 64
    seeds: tuple[int, ...] = (17, 29, 43)
    batch_size: int = 256
    epochs: int = 45
    patience: int = 8
    learning_rate: float = 0.002


def window_features(inputs: np.ndarray, sampling_hz: float) -> np.ndarray:
    """Calculate scale-normalized spectral, amplitude-shape, and temporal features."""
    signal = inputs[:, 0].astype(np.float64)
    features = [band_powers(signal[:, None, :], sampling_hz)]
    frequencies, power = periodogram(signal, fs=sampling_hz, window="hann")
    high_power = power[:, frequencies >= 45].sum(axis=1)
    distribution = power / np.maximum(power.sum(axis=1, keepdims=True), 1e-12)
    entropy = -np.sum(distribution * np.log(np.maximum(distribution, 1e-12)), axis=1)
    features.extend([
        np.log(np.maximum(high_power, 1e-12)),
        entropy,
        distribution @ frequencies,
        np.mean(np.abs(signal), axis=1),
        np.max(np.abs(signal), axis=1),
        np.mean(signal ** 3, axis=1),
        np.mean(signal ** 4, axis=1),
        np.mean(np.abs(np.diff(signal, axis=1)), axis=1),
        np.sqrt(np.mean(np.diff(signal, axis=1) ** 2, axis=1)),
        np.sqrt(np.mean(np.diff(signal, n=2, axis=1) ** 2, axis=1)),
        np.mean(np.signbit(signal[:, :-1]) != np.signbit(signal[:, 1:]), axis=1),
    ])
    for lag in (2, 4, 8, 16, 32):
        features.append(np.mean(signal[:, lag:] * signal[:, :-lag], axis=1))
    return np.column_stack(features)


def encode(features: Tensor, steps: int) -> Tensor:
    """Encode feature signs and magnitudes as deterministic signed rate events."""
    counts = (features.abs().clamp(max=3) * (steps / 3)).round().long()
    step = torch.arange(steps + 1, device=features.device)[:, None, None]
    accumulated = (counts * step) // steps
    return (accumulated.diff(dim=0) * features.sign()).to(features.dtype)


class FeatureSNN(nn.Module):
    """Hidden LIF spikes and time-averaged linear voltage readout."""

    def __init__(self, inputs: int, hidden: int) -> None:
        super().__init__()
        self.input = nn.Linear(inputs, hidden)
        self.lif = snn.Leaky(beta=0.85, threshold=0.5, spike_grad=surrogate.fast_sigmoid())
        self.output = nn.Linear(hidden, 2)

    def forward(self, events: Tensor) -> Tensor:
        """Run through the event stream and integrate signed class evidence."""
        self.lif.reset_mem()
        logits = events.new_zeros(events.shape[1], 2)
        for step in events.unbind():
            spikes, _ = self.lif(self.input(step))
            logits = logits + self.output(spikes)
        return logits / len(events)


def evaluate(
    model: FeatureSNN,
    features: Tensor,
    labels: Tensor,
    settings: Settings,
    measure_ops: bool = False,
) -> tuple[dict[str, float], np.ndarray, dict[str, float]]:
    """Return window metrics, positive probabilities, and optional AC costs."""
    model.eval()
    counter = SynapticOperations(model, spiking=True) if measure_ops else None
    try:
        with torch.inference_mode():
            logits = torch.cat([model(encode(batch, settings.steps)) for batch in features.split(settings.batch_size)])
            scores = logits.softmax(1)[:, 1].numpy()
            evaluation = metrics(labels.numpy(), logits.argmax(1).numpy(), scores)
            evaluation["average_precision"] = average_precision_score(labels.numpy(), scores)
    finally:
        if counter is not None:
            counter.close()
    operations = {layer: int(count) / len(labels) for layer, count in counter.totals.items()} if counter else {}
    return evaluation, scores, operations


def prediction_rows(data: BonnWindows, seed: int, scores: np.ndarray) -> pd.DataFrame:
    """Keep stable row order and recording metadata for paired comparisons."""
    return pd.DataFrame(dict(
        seed=seed,
        recording_id=data.recording_ids,
        set_id=data.set_ids,
        window_index=np.arange(len(data)),
        label=data.labels.numpy(),
        prediction=(scores > 0.5).astype(np.int64),
        score=scores,
    ))


def load_checkpoint(path: Path, settings: Settings) -> tuple[FeatureSNN, np.ndarray, np.ndarray]:
    """Restore a fitted model and its train-only feature scaling."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    scaler_mean = checkpoint["scaler_mean"].numpy()
    scaler_scale = checkpoint["scaler_scale"].numpy()
    model = FeatureSNN(len(scaler_mean), settings.hidden_units)
    model.load_state_dict(checkpoint["model"])
    return model, scaler_mean, scaler_scale


def run(processed: Path, output: Path, settings: Settings) -> None:
    """Save validation-only scores, checkpoints, and synaptic arithmetic counts."""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=True)
    training, validation = (BonnWindows(processed / f"{split}.npz") for split in ("train", "validation"))
    features = window_features(training.inputs.numpy(), settings.samples_per_second)
    scaler = StandardScaler().fit(features)
    train_features = torch.from_numpy(scaler.transform(features).astype(np.float32))
    val = window_features(validation.inputs.numpy(), settings.samples_per_second)
    val_features = torch.from_numpy(scaler.transform(val).astype(np.float32))
    weights = len(training) / (2 * training.labels.bincount())
    loss_function = nn.CrossEntropyLoss(weight=weights)
    settings_json = dict(asdict(settings), device="cpu", split="validation", feature_count=features.shape[1])
    (output / "settings.json").write_text(json.dumps(settings_json, indent=2) + "\n")
    rows, predictions, logs = [], [], []
    for seed in settings.seeds:
        seed_everything(seed)
        minibatches = DataLoader(TensorDataset(train_features, training.labels), batch_size=settings.batch_size, shuffle=True)
        model = FeatureSNN(train_features.shape[1], settings.hidden_units)
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate)
        best_f1, best_epoch = -1.0, 0
        checkpoint = output / f"seed-{seed}.pt"
        for epoch in range(1, settings.epochs + 1):
            model.train()
            for batch, targets in minibatches:
                optimizer.zero_grad(set_to_none=True)
                loss = loss_function(model(encode(batch, settings.steps)), targets)
                loss.backward()
                optimizer.step()
            current, _, _ = evaluate(model, val_features, validation.labels, settings)
            logs.append(dict(seed=seed, epoch=epoch, **current))
            if current["f1"] > best_f1:
                best_f1, best_epoch = current["f1"], epoch
                torch.save({
                    "model": model.state_dict(),
                    "scaler_mean": torch.from_numpy(scaler.mean_),
                    "scaler_scale": torch.from_numpy(scaler.scale_),
                }, checkpoint)
            if epoch - best_epoch >= settings.patience:
                break
        model, _, _ = load_checkpoint(checkpoint, settings)
        current, scores, operations = evaluate(model, val_features, validation.labels, settings, measure_ops=True)
        acs = sum(operations.values())
        rows.append(dict(seed=seed, best_epoch=best_epoch, **current,
                         input_acs_per_window=operations["input"], output_acs_per_window=operations["output"],
                         synaptic_nj_per_window=acs * 0.9 / 1000,
                         parameters=sum(parameter.numel() for parameter in model.parameters())))
        predictions.append(prediction_rows(validation, seed, scores))
        print(f"seed {seed}: validation F1={current['f1']:.4f}, estimated synaptic cost={acs * 0.0009:.3f} nJ/window", flush=True)
    pd.DataFrame(rows).to_csv(output / "validation-metrics.csv", index=False)
    pd.DataFrame(logs).to_csv(output / "validation-history.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "validation-predictions.csv", index=False)


def evaluate_frozen(processed: Path, output: Path) -> None:
    """Evaluate only the saved settings, scalers, and model weights."""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    saved = json.loads((output / "settings.json").read_text())
    settings = Settings(**{name: saved[name] for name in Settings.__dataclass_fields__})
    checkpoints = [load_checkpoint(output / f"seed-{seed}.pt", settings) for seed in settings.seeds]
    data = BonnWindows(processed / "test.npz")
    features = window_features(data.inputs.numpy(), settings.samples_per_second)
    labels = data.labels.numpy()
    intracranial = np.isin(data.set_ids, list("CDE"))
    rows, predictions = [], []
    for seed, (model, mean, scale) in zip(settings.seeds, checkpoints):
        scaled = torch.from_numpy(((features - mean) / scale).astype(np.float32))
        full, scores, operations = evaluate(model, scaled, data.labels, settings, measure_ops=True)
        rows.append(dict(
            seed=seed,
            subset="A-E",
            **full,
            input_acs_per_window=operations["input"],
            output_acs_per_window=operations["output"],
            synaptic_nj_per_window=sum(operations.values()) * 0.9 / 1000,
            parameters=sum(parameter.numel() for parameter in model.parameters()),
        ))
        pred = prediction_rows(data, seed, scores)
        predictions.append(pred)
        selected_scores = scores[intracranial]
        selected_labels = labels[intracranial]
        rows.append(dict(
            seed=seed,
            subset="C-E",
            **metrics(selected_labels, pred.prediction.to_numpy()[intracranial], selected_scores),
            average_precision=average_precision_score(selected_labels, selected_scores),
        ))
    pd.DataFrame(rows).to_csv(output / "test-metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "test-predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("results/advanced-snn"))
    parser.add_argument("--evaluate", "--test", action="store_true", help="Evaluate the frozen model on test.")
    args = parser.parse_args()
    archived = Path("results/split-manifest.csv").read_bytes()
    if (args.processed_dir / "split-manifest.csv").read_bytes() != archived:
        parser.error("Prepared split differs from the archived Bonn manifest")
    if args.evaluate:
        evaluate_frozen(args.processed_dir, args.output)
    else:
        run(args.processed_dir, args.output, Settings())
