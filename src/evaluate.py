"""Select the main SNN from validation logs and evaluate the frozen experiment."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
from torch.utils.data import DataLoader
import yaml

from src.datasets import BonnWindows
from src.encoding import encode
from src.energy import SynapticOperations
from src.models import BonnCNN, BonnSNN
from src.train import band_powers, metrics
from src.utils.seed import seed_everything


def select_snn(config: dict) -> str:
    """Choose the encoding and time steps with the strongest mean validation F1."""
    averages = {}
    for encoding in ("rate", "delta"):
        for steps in (5, 10, 20):
            name = f"snn-{encoding}-{steps}"
            rows = pd.read_csv(Path(config["results_dir"]) / f"{name}-validation.csv")
            runs = rows[rows["split"] == "validation"].groupby("seed")["f1"]
            best = runs.max()
            if set(best.index) != set(config["seeds"]) or not np.isfinite(best).all():
                raise ValueError(f"Missing validation results for {name}")
            averages[name] = best.mean()
    return max(averages, key=averages.get)


def evaluate(config: dict) -> None:
    """Save final window scores, metrics, and synaptic arithmetic estimates."""
    results = Path(config["results_dir"])
    processed = Path(config["processed_dir"])
    selected = select_snn(config)
    names = ["cnn"] + [f"snn-{encoding}-{steps}" for encoding in ("rate", "delta") for steps in (5, 10, 20)]
    for name in names:
        for seed in config["seeds"]:
            if not (results / f"{name}-seed-{seed}.pt").is_file():
                raise FileNotFoundError(f"Missing {name}, seed {seed} checkpoint")
    (results / "selected-snn.txt").write_text(selected + "\n")
    training = BonnWindows(processed / "train.npz")
    test = BonnWindows(processed / "test.npz")
    labels = test.labels.numpy()
    scores_by_window, report, energy = [], [], []

    def report_run(name: str, seed: int | None, predictions: np.ndarray, scores: np.ndarray) -> None:
        scores_by_window.append(pd.DataFrame(dict(
            model=name, seed=seed, recording_id=test.recording_ids, set_id=test.set_ids,
            label=labels, prediction=predictions, score=scores,
        )))
        for name_of_slice, mask in (("A-E", np.ones(len(labels), dtype=bool)), ("C-E", np.isin(test.set_ids, list("CDE")))):
            report.append(dict(model=name, seed=seed, subset=name_of_slice,
                               **metrics(labels[mask], predictions[mask], scores[mask])))

    report_run("majority", None, np.zeros_like(labels), np.zeros(len(labels)))
    svm = make_pipeline(StandardScaler(), SVC(class_weight="balanced"))
    sampling_hz = config["sampling_hz"]
    svm.fit(band_powers(training.inputs.numpy(), sampling_hz), training.labels.numpy())
    features = band_powers(test.inputs.numpy(), sampling_hz)
    report_run("band-power-svm", None, svm.predict(features), svm.decision_function(features))

    torch.set_num_threads(2)
    for name in names:
        spiking = name.startswith("snn")
        if spiking:
            _, encoding, steps = name.split("-")
        for seed in config["seeds"]:
            seed_everything(seed)
            model = BonnSNN() if spiking else BonnCNN()
            model.load_state_dict(torch.load(results / f"{name}-seed-{seed}.pt", map_location="cpu", weights_only=True))
            model.eval()
            counter = SynapticOperations(model, spiking)
            outputs = []
            with torch.inference_mode():
                for inputs, _ in DataLoader(test, batch_size=config["batch_size"]):
                    if spiking:
                        inputs = encode(inputs, encoding, int(steps))
                    outputs.append(model(inputs))
            counter.close()
            logits = torch.cat(outputs)
            report_run(name, seed, logits.argmax(1).numpy(), logits.softmax(1)[:, 1].numpy())
            for layer, operations in counter.totals.items():
                macs = 0 if spiking else int(operations)
                acs = int(operations) if spiking else 0
                energy.append(dict(
                    model=name, seed=seed, layer=layer, parameters=sum(parameter.numel() for parameter in model.parameters()),
                    spike_rate=float(counter.events[layer]) / counter.sites[layer] if spiking else np.nan,
                    macs_per_window=macs / len(test), acs_per_window=acs / len(test),
                    arithmetic_pj_per_window=(4.6 * macs + 0.9 * acs) / len(test),
                ))
        print(f"Evaluated {name}", flush=True)
    pd.concat(scores_by_window, ignore_index=True).to_csv(results / "test-predictions.csv", index=False)
    pd.DataFrame(report).to_csv(results / "test-metrics.csv", index=False)
    pd.DataFrame(energy).to_csv(results / "test-energy-by-layer.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    with parser.parse_args().config.open() as config_file:
        evaluate(yaml.safe_load(config_file))
