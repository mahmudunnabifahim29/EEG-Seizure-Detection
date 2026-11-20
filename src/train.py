"""Train the band-power SVM and CNN using the training and validation splits."""

import argparse
import csv
from pathlib import Path
import time

import numpy as np
from scipy.signal import periodogram
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

from src.datasets import BonnWindows
from src.encoding import encode
from src.models import BonnCNN, BonnSNN
from src.utils.seed import seed_everything


def band_powers(inputs: np.ndarray, sampling_hz: float) -> np.ndarray:
    """Return log absolute power within standard EEG frequency bands."""
    frequencies, power = periodogram(inputs[:, 0], fs=sampling_hz, window="hann")
    bands = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
    return np.column_stack([
        np.log(np.maximum(power[:, (frequencies >= low) & (frequencies < high)].sum(axis=1), 1e-12))
        for low, high in bands
    ])


def metrics(labels: np.ndarray, predictions: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Report binary metrics using seizure as the positive class."""
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, zero_division=0),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "auc": roc_auc_score(labels, scores),
    }


def train(config: dict) -> None:
    """Fit on training windows, select on validation F1, and log each epoch."""
    if config["split_names"] != ["train", "validation"]:
        raise ValueError("Training requires train and validation splits")
    results = Path(config["results_dir"])
    results.mkdir(parents=True, exist_ok=True)
    processed = Path(config["processed_dir"])
    training = BonnWindows(processed / "train.npz")
    validation = BonnWindows(processed / "validation.npz")
    labels = validation.labels.numpy()
    device = config["device"]
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(2)
    print(f"Neural model training device: {device}", flush=True)
    experiment = config.get("encoding")
    model_name = f"SNN-{experiment}-{config['steps']}" if experiment else "CNN"
    started = time.perf_counter()
    svm = make_pipeline(StandardScaler(), SVC(class_weight="balanced"))
    if not experiment:
        svm.fit(band_powers(training.inputs.numpy(), config["sampling_hz"]), training.labels.numpy())
        features = band_powers(validation.inputs.numpy(), config["sampling_hz"])
        svm_metrics = metrics(labels, svm.predict(features), svm.decision_function(features))

    fields = ["model", "seed", "epoch", "split", "loss", "accuracy", "f1", "sensitivity", "specificity", "auc", "seconds"]
    with (results / (f"{model_name.lower()}-validation.csv" if experiment else "baseline-validation.csv")).open("w", newline="") as log:
        writer = csv.DictWriter(log, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        if not experiment:
            writer.writerow(dict(model="band-power SVM", split="validation", seconds=time.perf_counter() - started, **svm_metrics))
            print(f"SVM validation F1: {svm_metrics['f1']:.4f}", flush=True)
        validation_batches = DataLoader(validation, batch_size=config["batch_size"])
        for seed in config["seeds"]:
            seed_everything(seed)
            batches = DataLoader(training, batch_size=config["batch_size"], shuffle=True)
            model = (BonnSNN() if experiment else BonnCNN()).to(device)

            def forward(inputs: torch.Tensor) -> torch.Tensor:
                if experiment:
                    inputs = encode(inputs, experiment, config["steps"])
                return model(inputs.to(device))

            optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
            weights = len(training) / (2 * training.labels.bincount())
            loss_fn = nn.CrossEntropyLoss(weight=weights.to(device), reduction="sum")
            best, best_epoch = -1.0, 0
            for epoch in range(1, config["epochs"] + 1):
                started = time.perf_counter()
                model.train()
                training_losses = []
                for inputs, targets in batches:
                    optimizer.zero_grad()
                    targets = targets.to(device)
                    weighted_loss = loss_fn(forward(inputs), targets)
                    loss = weighted_loss / weights.to(device)[targets].sum()
                    loss.backward()
                    optimizer.step()
                    training_losses.append(weighted_loss.detach())
                model.eval()
                with torch.inference_mode(), torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(seed)
                    logits = torch.cat([forward(inputs).cpu() for inputs, _ in validation_batches])
                    validation_loss = nn.functional.cross_entropy(logits, validation.labels, weight=weights).item()
                current = metrics(labels, logits.argmax(1).numpy(), logits.softmax(1)[:, 1].numpy())
                elapsed = time.perf_counter() - started
                writer.writerow(dict(model=model_name, seed=seed, epoch=epoch, split="train", loss=torch.stack(training_losses).sum().item() / weights[training.labels].sum().item(), seconds=elapsed))
                writer.writerow(dict(model=model_name, seed=seed, epoch=epoch, split="validation", loss=validation_loss, seconds=elapsed, **current))
                log.flush()
                if current["f1"] > best:
                    best, best_epoch = current["f1"], epoch
                    torch.save(model.state_dict(), results / f"{model_name.lower()}-seed-{seed}.pt")
                if epoch - best_epoch >= config["patience"]:
                    break
            print(f"{model_name} seed {seed}: best validation F1 {best:.4f} at epoch {best_epoch}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    with parser.parse_args().config.open() as config_file:
        train(yaml.safe_load(config_file))
