"""Fit and evaluate a spectral and time-domain EEG SVM with grouped model selection."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import periodogram
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.datasets import BonnWindows
from src.train import metrics

FS = 173.61
SETTINGS = tuple(dict(C=c, gamma=g) for c, g in product((1, 10), ("scale", 0.1)))
DATA = Path("data/processed")
OUTPUT = Path("results/advanced-svm")


def features(inputs: np.ndarray) -> np.ndarray:
    """Extract compact duration-normalized spectral and waveform descriptors."""
    x = inputs[:, 0].astype(np.float64)
    frequencies, power = periodogram(x, fs=FS, window="hann", detrend=False)
    boundaries = [0, 2, 4, 7, 10, 13, 18, 25, 35, 45, 60, 75, FS / 2 + 1]
    spectral = [
        np.log(np.maximum(power[:, (frequencies >= low) & (frequencies < high)].sum(1), 1e-12))
        for low, high in zip(boundaries[:-1], boundaries[1:])
    ]
    slope = np.diff(x, axis=1)
    curvature = np.diff(slope, axis=1)
    temporal = [
        np.abs(slope).mean(1),
        np.square(slope).mean(1),
        np.abs(curvature).mean(1),
        np.square(curvature).mean(1),
        (np.signbit(x[:, 1:]) != np.signbit(x[:, :-1])).mean(1),
        np.abs(x).max(1),
        (x ** 3).mean(1),
        (x ** 4).mean(1),
    ]
    for lag in (1, 2, 4, 8, 16, 32):
        temporal.append((x[:, :-lag] * x[:, lag:]).mean(1))
    return np.column_stack(spectral + temporal)


def grouped_splits(groups: np.ndarray, sets: np.ndarray, folds: int, seed: int):
    """Stratify file IDs by the original Bonn sets before selecting rows."""
    unique, first = np.unique(groups, return_index=True)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fit, score in splitter.split(unique, sets[first]):
        yield np.isin(groups, unique[fit]), np.isin(groups, unique[score])


def fit_model(x: np.ndarray, y: np.ndarray, setting: dict):
    """Fit a scaler and balanced RBF SVM on the current fitting fold."""
    return make_pipeline(StandardScaler(), SVC(class_weight="balanced", cache_size=256, **setting)).fit(x, y)


def best_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Find the F1-maximizing threshold using development predictions."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    index = int(np.argmax(f1[:-1]))
    return float(thresholds[index]), float(f1[index])


def choose_model(x: np.ndarray, y: np.ndarray, groups: np.ndarray, sets: np.ndarray, seed: int) -> dict:
    """Select hyperparameters and threshold from grouped out-of-fold scores."""
    folds = list(grouped_splits(groups, sets, folds=3, seed=seed))
    best = {"selection_f1": -1.0}
    for setting in SETTINGS:
        scores = np.zeros(len(y))
        for fit, score in folds:
            model = fit_model(x[fit], y[fit], setting)
            scores[score] = model.decision_function(x[score])
        threshold, f1 = best_threshold(y, scores)
        if f1 > best["selection_f1"]:
            best = {"setting": setting, "threshold": threshold, "selection_f1": f1}
    return best


def development():
    """Load development splits and concatenate features, labels and file metadata."""
    train, validation = (BonnWindows(DATA / f"{name}.npz") for name in ("train", "validation"))
    x = features(np.concatenate((train.inputs.numpy(), validation.inputs.numpy())))
    y = np.concatenate((train.labels.numpy(), validation.labels.numpy()))
    groups = np.concatenate((train.recording_ids, validation.recording_ids))
    sets = np.concatenate((train.set_ids, validation.set_ids))
    return x, y, groups, sets


def fit() -> None:
    """Run nested five-fold development CV and freeze the final selection."""
    x, y, groups, sets = development()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    all_rows = []
    for fold, (fit_rows, score_rows) in enumerate(grouped_splits(groups, sets, folds=5, seed=571), 1):
        selected = choose_model(x[fit_rows], y[fit_rows], groups[fit_rows], sets[fit_rows], 900 + fold)
        threshold = selected["threshold"]
        model = fit_model(x[fit_rows], y[fit_rows], selected["setting"])
        scores = model.decision_function(x[score_rows])
        predictions = (scores >= threshold).astype(int)
        records.append(dict(fold=fold, **selected["setting"], threshold=threshold,
                            **metrics(y[score_rows], predictions, scores)))
        all_rows.append(pd.DataFrame(dict(
            fold=fold, recording_id=groups[score_rows], set_id=sets[score_rows],
            label=y[score_rows], prediction=predictions, score=scores,
        )))
        print(f"Outer fold {fold} / 5, F1 {records[-1]['f1']:.4f}", flush=True)
    pd.DataFrame(records).to_csv(OUTPUT / "development-folds.csv", index=False)
    pd.concat(all_rows, ignore_index=True).to_csv(OUTPUT / "development-predictions.csv", index=False)
    selected = choose_model(x, y, groups, sets, seed=761)
    (OUTPUT / "frozen-selection.json").write_text(json.dumps(selected, indent=2) + "\n")
    print(selected)


def evaluate() -> None:
    """Evaluate the frozen SVM configuration on the original, previously reported holdout."""
    selected = json.loads((OUTPUT / "frozen-selection.json").read_text())
    x, y, _, _ = development()
    model = fit_model(x, y, selected["setting"])
    holdout = BonnWindows(DATA / "test.npz")
    labels = holdout.labels.numpy()
    scores = model.decision_function(features(holdout.inputs.numpy()))
    predictions = (scores >= selected["threshold"]).astype(int)
    pd.DataFrame(dict(recording_id=holdout.recording_ids, set_id=holdout.set_ids,
                      label=labels, prediction=predictions, score=scores)).to_csv(
        OUTPUT / "reused-test-predictions.csv", index=False
    )
    rows = []
    for name, mask in (("A-E", np.ones(len(labels), dtype=bool)), ("C-E", np.isin(holdout.set_ids, list("CDE")))):
        rows.append(dict(subset=name, **metrics(labels[mask], predictions[mask], scores[mask])))
    pd.DataFrame(rows).to_csv(OUTPUT / "reused-test-metrics.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    archived = Path("results/split-manifest.csv").read_bytes()
    if (DATA / "split-manifest.csv").read_bytes() != archived:
        parser.error("Prepared split differs from the archived Bonn manifest")
    if parser.parse_args().stage == "fit":
        fit()
    else:
        evaluate()
