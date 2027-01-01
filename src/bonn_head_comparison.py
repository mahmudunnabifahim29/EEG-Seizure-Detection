"""Compare feature-matched dense and spiking heads within Bonn development data."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import repeat
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from src.advanced_report import paired_numbers
from src.advanced_snn import FeatureSNN, Settings, encode, window_features
from src.advanced_svm import grouped_splits
from src.datasets import BonnWindows
from src.energy import SynapticOperations
from src.train import metrics
from src.utils.seed import seed_everything

FOLDS = 5
FOLD_SEED = 571
SETTINGS = Settings()
HEADS = ("Dense", "Quantized dense", "Hybrid SNN")


class BatchFirstSNN(FeatureSNN):
    """Expose the existing time-first SNN through a batch-first input interface."""

    def forward(self, events: torch.Tensor) -> torch.Tensor:
        return super().forward(events.transpose(0, 1))


def development_data(processed: Path) -> tuple[np.ndarray, pd.DataFrame]:
    """Load development tensors and match their window metadata to the archived split."""
    splits = ("train", "validation")
    manifest = pd.read_csv("results/split-manifest.csv")
    blocks, metadata = [], []
    for split in splits:
        data = BonnWindows(processed / f"{split}.npz")
        rows = manifest.loc[manifest.split == split, ["recording_id", "set", "label", "windows"]]
        expected = rows.loc[rows.index.repeat(rows.windows), ["recording_id", "set", "label"]]
        actual = pd.DataFrame(dict(recording_id=data.recording_ids, set=data.set_ids, label=data.labels.numpy()))
        if not actual.equals(expected.reset_index(drop=True)):
            raise ValueError(f"{split} tensor metadata differs from the archived Bonn manifest")
        blocks.append(data.inputs.numpy())
        metadata.append(actual.rename(columns={"set": "set_id"}))
    data = pd.concat(metadata, ignore_index=True)
    data.insert(0, "window_index", np.arange(len(data)))
    inputs = window_features(np.concatenate(blocks), SETTINGS.samples_per_second)
    return inputs, data


def fit_head(model: nn.Module, features: torch.Tensor, labels: torch.Tensor,
             seed: int) -> None:
    """Apply the same fixed fitting schedule and batch order to each head."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS.learning_rate)
    weights = len(labels) / (2 * labels.bincount())
    loss_function = nn.CrossEntropyLoss(weight=weights)
    generator = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(SETTINGS.epochs):
        order = torch.randperm(len(labels), generator=generator)
        for indices in order.split(SETTINGS.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(features[indices]), labels[indices])
            loss.backward()
            optimizer.step()


def score_head(model: nn.Module, features: torch.Tensor,
               spiking: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """Return class evidence and count only synaptic MACs or effective ACs."""
    model.eval()
    counter = SynapticOperations(model, spiking=spiking)
    try:
        with torch.inference_mode():
            logits = torch.cat([model(batch) for batch in features.split(SETTINGS.batch_size)])
    finally:
        counter.close()
    operations = sum(int(count) for count in counter.totals.values()) / len(features)
    return logits.argmax(1).numpy(), logits.softmax(1)[:, 1].numpy(), operations


def measure(rows: pd.DataFrame) -> dict:
    """Score seizure-window predictions at the fixed class decision."""
    labels, decisions, scores = rows.label, rows.prediction, rows.score
    return {**metrics(labels, decisions, scores),
            "average_precision": average_precision_score(labels, scores)}


def run_fold(fold: int, features: np.ndarray, data: pd.DataFrame,
             fit: np.ndarray, score: np.ndarray) -> tuple[list[dict], pd.DataFrame]:
    """Train all paired heads on the same files and score this fold's unseen files."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    scaler = StandardScaler().fit(features[fit])
    scaled = torch.from_numpy(scaler.transform(features).astype(np.float32))
    events = encode(scaled, SETTINGS.steps).transpose(0, 1).contiguous()
    quantized = events.sum(dim=1) * (3 / SETTINGS.steps)
    inputs_by_head = dict(zip(HEADS, (scaled, quantized, events)))
    labels = torch.from_numpy(data.loc[fit, "label"].to_numpy(copy=True))
    fold_metrics, fold_predictions = [], []
    for head, inputs in inputs_by_head.items():
        train, holdout = inputs[fit], inputs[score]
        spiking = head == "Hybrid SNN"
        for seed in SETTINGS.seeds:
            seed_everything(seed)
            feature_count = features.shape[1]
            hidden = SETTINGS.hidden_units
            model = (BatchFirstSNN(feature_count, hidden) if spiking else nn.Sequential(
                nn.Linear(feature_count, hidden), nn.ReLU(), nn.Linear(hidden, 2),
            ))
            fit_head(model, train, labels, seed)
            decisions, probabilities, operations = score_head(model, holdout, spiking)
            rows = data.loc[score].assign(
                fold=fold, head=head, seed=seed, prediction=decisions, score=probabilities,
            )
            fold_predictions.append(rows)
            fold_metrics.append(dict(
                fold=fold, head=head, seed=seed, **measure(rows),
                parameters=sum(parameter.numel() for parameter in model.parameters()),
                synaptic_operation="AC" if spiking else "MAC",
                operations_per_window=operations,
                arithmetic_nj_per_window=operations * (0.9 if spiking else 4.6) / 1000,
            ))
        mean_f1 = np.mean([row["f1"] for row in fold_metrics if row["head"] == head])
        print(f"Fold {fold}/{FOLDS} | {head}: mean F1 {mean_f1:.4f}", flush=True)
    return fold_metrics, pd.concat(fold_predictions, ignore_index=True)


def write_results(output: Path, runs: list[tuple[list[dict], pd.DataFrame]],
                  window_count: int, feature_count: int) -> None:
    """Save per-fold and pooled scores, recording assignments, and paired contrasts."""
    output.mkdir(parents=True, exist_ok=True)
    fold_metrics = pd.DataFrame([row for score_rows, _ in runs for row in score_rows])
    predictions = pd.concat([predictions for _, predictions in runs], ignore_index=True)
    if predictions.duplicated(["head", "seed", "window_index"]).any():
        raise ValueError("A development window was scored more than once for a head and seed")
    if len(predictions) != window_count * len(HEADS) * len(SETTINGS.seeds):
        raise ValueError("Some head and seed runs did not cover the complete development set")
    assignments = predictions[["fold", "set_id", "recording_id"]].drop_duplicates()
    if assignments.recording_id.duplicated().any():
        raise ValueError("A recording was assigned to more than one outer holdout fold")
    pooled = pd.DataFrame([
        dict(head=head, seed=seed, **measure(rows))
        for (head, seed), rows in predictions.groupby(["head", "seed"])
    ])
    comparisons = []
    for reference, candidate in (("Dense", "Hybrid SNN"), ("Quantized dense", "Hybrid SNN"),
                                 ("Dense", "Quantized dense")):
        ref = pooled.loc[pooled["head"] == reference].set_index("seed")
        cand = pooled.loc[pooled["head"] == candidate].set_index("seed")
        comparisons.append(dict(
            reference=reference, candidate=candidate,
            mean_f1_difference=(cand.f1 - ref.f1).mean(),
            **paired_numbers(predictions.loc[predictions["head"] == reference],
                             predictions.loc[predictions["head"] == candidate], "A-E"),
        ))
    fold_metrics.to_csv(output / "fold-metrics.csv", index=False)
    pooled.to_csv(output / "pooled-metrics.csv", index=False)
    pd.DataFrame(comparisons).to_csv(output / "paired-f1.csv", index=False)
    assignments.to_csv(output / "outer-fold-recordings.csv", index=False)
    predictions.to_csv(output / "development-predictions.csv.gz", index=False,
                       compression={"method": "gzip", "mtime": 1})
    settings = dict(asdict(SETTINGS), folds=FOLDS, fold_seed=FOLD_SEED,
                    scored_scope="Bonn train and validation only", checkpoints="fixed final epoch",
                    decision="argmax", feature_count=feature_count, device="cpu", threads_per_run=1)
    settings.pop("patience")
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(pooled.groupby("head")[["f1", "sensitivity", "specificity"]].mean().to_string())
    print(pd.DataFrame(comparisons).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("results/bonn-head-comparison"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    features, data = development_data(args.processed)
    folds = list(grouped_splits(data.recording_id.to_numpy(), data.set_id.to_numpy(), FOLDS, FOLD_SEED))
    fit, score = zip(*folds)
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        runs = list(workers.map(run_fold, range(1, FOLDS + 1), repeat(features), repeat(data), fit, score))
    write_results(args.output, runs, len(data), features.shape[1])


if __name__ == "__main__":
    main()
