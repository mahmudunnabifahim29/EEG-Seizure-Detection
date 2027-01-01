"""Evaluate compact seizure detectors on patient-separated scalp EEG excerpts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.advanced_snn import FeatureSNN, encode
from src.energy import SynapticOperations
from src.utils.seed import seed_everything

CORPORA = ("chbmit", "siena")
MODELS = ("spectral-logistic", "spectral-temporal-boosting", "dense-head", "spiking-head")
SAMPLING_HZ = 128
WINDOW_SECONDS = 4
OUTER_FOLDS = 5
CALIBRATION_FRACTION = 0.25
SEED = 41
NEURAL_SEED = 29
HIDDEN_UNITS = 32
SPIKE_STEPS = 8
EPOCHS = 18
BATCH_SIZE = 256
MAX_FALSE_ALARMS_PER_HOUR = 2.0
MAX_FLAGGED_FRACTION = 0.10
BOOTSTRAPS = 2000
THRESHOLDS = np.r_[np.linspace(0.05, 0.95, 37), [0.965, 0.98, 0.99, 0.995, 0.999, 1.01]]
BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))


def features(signals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use no across-window or across-patient information to featurize an excerpt."""
    spectral_parts, full_parts = [], []
    for start in range(0, len(signals), 512):
        x = signals[start:start + 512].astype(np.float64)
        x -= x.mean(axis=-1, keepdims=True)
        frequencies, power = welch(x, fs=SAMPLING_HZ, nperseg=2 * SAMPLING_HZ, axis=-1)
        keep = (frequencies >= 1) & (frequencies < 45)
        total = np.maximum(power[..., keep].sum(axis=-1), 1e-12)
        spectral = np.stack([
            np.log(np.maximum(power[..., (frequencies >= lo) & (frequencies < hi)].sum(axis=-1) / total, 1e-12))
            for lo, hi in BANDS
        ], axis=-1)
        distribution = power[..., keep] / total[..., None]
        entropy = -(distribution * np.log(np.maximum(distribution, 1e-12))).sum(axis=-1)
        rms = np.sqrt(np.mean(x * x, axis=-1))
        normalized = x / np.maximum(rms[..., None], 1e-6)
        difference = np.diff(normalized, axis=-1)
        temporal = np.stack([
            np.log1p(rms),
            np.log1p(np.quantile(np.abs(x), 0.95, axis=-1)),
            entropy,
            np.mean(np.abs(difference), axis=-1),
            np.mean((normalized[..., 1:] >= 0) != (normalized[..., :-1] >= 0), axis=-1),
            np.mean(normalized[..., 16:] * normalized[..., :-16], axis=-1),
            np.mean(normalized[..., 64:] * normalized[..., :-64], axis=-1),
        ], axis=-1)
        spectral_parts.append(np.column_stack((np.median(spectral, axis=1), np.max(spectral, axis=1))))
        full_parts.append(np.column_stack((np.median(temporal, axis=1), np.max(temporal, axis=1))))
    bandpower = np.concatenate(spectral_parts)
    return bandpower, np.column_stack((bandpower, np.concatenate(full_parts)))


def load_corpus(name: str, data: Path, provenance: Path):
    """Validate that grids, event labels and recorded excerpt provenance agree."""
    with np.load(data / name / "windows.npz", allow_pickle=False) as archive:
        signals = archive["signals"]
        windows = pd.DataFrame({key: archive[key] for key in ("patient", "recording", "start", "label")})
    if signals.shape != (len(windows), 8, SAMPLING_HZ * WINDOW_SECONDS) or not np.isfinite(signals).all():
        raise ValueError(f"{name}: invalid signal dimensions or values")
    manifest = pd.read_csv(provenance / name / "manifest.csv")
    events = pd.read_csv(provenance / name / "events.csv")
    if manifest["patient"].duplicated().any() or set(windows.patient) != set(manifest.patient):
        raise ValueError(f"{name}: missing or duplicated patient excerpts")
    if set(events.patient) != set(manifest.patient):
        raise ValueError(f"{name}: each excerpt must have annotated seizures")
    for excerpt in manifest.itertuples(index=False):
        rows = windows[windows.patient == excerpt.patient]
        reference = events[events.patient == excerpt.patient].sort_values("onset")
        starts = np.arange(excerpt.start, excerpt.start + excerpt.duration, WINDOW_SECONDS)
        if (not np.all(rows.recording == excerpt.recording)
                or not np.all(reference.recording == excerpt.recording)
                or not np.array_equal(rows.start.to_numpy(), starts)):
            raise ValueError(f"{name}/{excerpt.patient}: provenance or window grid mismatch")
        onset, offset = reference.onset.to_numpy(), reference.offset.to_numpy()
        if (not np.isfinite(onset).all() or not np.isfinite(offset).all()
                or np.any(onset < excerpt.start) or np.any(offset > excerpt.start + excerpt.duration)
                or np.any(onset >= offset) or np.any(onset[1:] < offset[:-1])):
            raise ValueError(f"{name}/{excerpt.patient}: invalid event times")
        midpoints = starts[:, None] + WINDOW_SECONDS / 2
        expected = np.any((midpoints >= onset) & (midpoints < offset), axis=1).astype(np.uint8)
        if not np.array_equal(rows.label.to_numpy(), expected) or len(np.unique(expected)) != 2:
            raise ValueError(f"{name}/{excerpt.patient}: annotation labels disagree or one class is absent")
    if len(manifest) < OUTER_FOLDS:
        raise ValueError(f"{name}: insufficient distinct patients")
    windows.insert(0, "dataset", name)
    events.insert(0, "dataset", name)
    bandpower, full = features(signals)
    return windows, events, bandpower, full


def fit_estimator(model_name: str, x: np.ndarray, y: np.ndarray):
    """Fit on the assigned training patients only."""
    if model_name == "spectral-logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=500, random_state=SEED,
        )).fit(x, y)
    if model_name == "spectral-temporal-boosting":
        return HistGradientBoostingClassifier(
            max_iter=120, max_leaf_nodes=15, learning_rate=0.06,
            l2_regularization=1.0, early_stopping=False, class_weight="balanced", random_state=SEED,
        ).fit(x, y)

    seed_everything(NEURAL_SEED)
    scaler = StandardScaler().fit(x)
    train = torch.from_numpy(scaler.transform(x).astype(np.float32))
    targets = torch.from_numpy(y.astype(np.int64))
    weights = len(y) / (2 * targets.bincount())
    objective = nn.CrossEntropyLoss(weight=weights)
    if model_name == "spiking-head":
        model = FeatureSNN(x.shape[1], HIDDEN_UNITS)
    else:
        model = nn.Sequential(nn.Linear(x.shape[1], HIDDEN_UNITS), nn.ReLU(), nn.Linear(HIDDEN_UNITS, 2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    batches = DataLoader(TensorDataset(train, targets), batch_size=BATCH_SIZE, shuffle=True)
    for _ in range(EPOCHS):
        model.train()
        for batch, labels in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = model(encode(batch, SPIKE_STEPS) if model_name == "spiking-head" else batch)
            objective(logits, labels).backward()
            optimizer.step()
    return scaler, model


def predict(model_name: str, fitted, x: np.ndarray, measure: bool = False):
    """Return scores and, for fitted neural heads, modeled synaptic arithmetic."""
    if model_name in MODELS[:2]:
        return fitted.predict_proba(x)[:, 1], None
    scaler, model = fitted
    signal = torch.from_numpy(scaler.transform(x).astype(np.float32))
    spiking = model_name == "spiking-head"
    counter = SynapticOperations(model, spiking=spiking) if measure else None
    model.eval()
    try:
        with torch.inference_mode():
            logits = torch.cat([
                model(encode(batch, SPIKE_STEPS) if spiking else batch)
                for batch in signal.split(BATCH_SIZE)
            ])
            scores = logits.softmax(dim=1)[:, 1].numpy()
    finally:
        if counter is not None:
            counter.close()
    energy = None
    if counter is not None:
        cost = 0.9 if spiking else 4.6
        energy = sum(int(count) for count in counter.totals.values()) * cost / (1000 * len(x))
    return scores, energy


def count_alarms(starts: np.ndarray, flags: np.ndarray, reference: np.ndarray):
    """Score the emission at the end of each run's first flagged window."""
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False]))
    emissions = starts[edges[::2]] + WINDOW_SECONDS
    matched = set()
    false = duplicates = 0
    for emission in emissions:
        inside = np.flatnonzero((reference[:, 0] <= emission) & (emission < reference[:, 1]))
        if len(inside) == 0:
            false += 1
        elif inside[0] in matched:
            duplicates += 1
        else:
            matched.add(inside[0])
    return len(matched), false, duplicates


def alarm_inputs(rows: pd.DataFrame, refs: pd.DataFrame, scores: np.ndarray):
    """Group scores with exact recording times and ground-truth intervals."""
    ordered = rows.assign(score=scores).reset_index(drop=True)
    inputs = []
    for patient, data in ordered.groupby("patient", sort=True):
        data = data.sort_values("start")
        intervals = refs.loc[refs.patient == patient, ["onset", "offset"]].sort_values("onset").to_numpy()
        total = len(data) * WINDOW_SECONDS
        background_hours = (total - np.diff(intervals, axis=1).sum()) / 3600
        inputs.append((patient, data, intervals, float(background_hours)))
    return inputs


def thresholds(inputs) -> tuple[float, dict]:
    """Choose the best calibration event F1 under two predefined alarm limits."""
    candidates = []
    for threshold in THRESHOLDS:
        detected = false = duplicates = events = flagged = windows = 0
        background_hours = 0.0
        for _, data, reference, hours in inputs:
            flags = data.score.to_numpy() >= threshold
            tp, fp, repeated = count_alarms(data.start.to_numpy(), flags, reference)
            detected += tp
            false += fp
            duplicates += repeated
            events += len(reference)
            flagged += flags.sum()
            windows += len(flags)
            background_hours += hours
        rate, fraction = false / background_hours, flagged / windows
        if rate <= MAX_FALSE_ALARMS_PER_HOUR and fraction <= MAX_FLAGGED_FRACTION:
            event_f1 = 2 * detected / (events + detected + false + duplicates)
            candidates.append((event_f1, detected, -rate, float(threshold), fraction))
    event_f1, detected, minus_rate, threshold, fraction = max(candidates)
    return threshold, dict(calibration_event_f1=event_f1, calibration_detected=detected,
                           calibration_false_per_hour=-minus_rate, calibration_flagged_fraction=fraction)


def evaluate(rows: pd.DataFrame, refs: pd.DataFrame, scores: np.ndarray, threshold: float):
    """Store per-patient ranking, classification, and episode-based scores."""
    results = []
    for patient, data, reference, hours in alarm_inputs(rows, refs, scores):
        flags = data.score.to_numpy() >= threshold
        y = data.label.to_numpy().astype(bool)
        tp = int(np.sum(flags & y))
        fp = int(np.sum(flags & ~y))
        fn = int(np.sum(~flags & y))
        found, false, duplicates = count_alarms(data.start.to_numpy(), flags, reference)
        results.append(dict(
            patient=patient, windows=len(y), positive_windows=int(y.sum()),
            tp=tp, fp=fp, fn=fn, accuracy=float(np.mean(flags == y)),
            window_f1=2 * tp / (2 * tp + fp + fn),
            average_precision=average_precision_score(y, data.score),
            roc_auc=roc_auc_score(y, data.score), flagged_windows=int(flags.sum()),
            events=len(reference), detected=found, false_alarms=false, duplicate_ictal_alarms=duplicates,
            background_hours=hours, event_sensitivity=found / len(reference),
            event_f1=2 * found / (len(reference) + found + false + duplicates),
            false_alarms_per_hour=false / hours,
        ))
    return pd.DataFrame(results)


def summarize(patients: pd.DataFrame) -> pd.DataFrame:
    """Add descriptive sampling intervals by resampling the evaluated patients."""
    records = []
    for (protocol, target, name), table in patients.groupby(["protocol", "dataset", "model"], sort=True):
        rng = np.random.default_rng(SEED)
        draws = rng.integers(len(table), size=(BOOTSTRAPS, len(table)))
        event_counts = table[["detected", "events", "false_alarms", "background_hours"]].to_numpy()
        detected, events, false, hours = event_counts.sum(axis=0)
        duplicates = int(table.duplicate_ictal_alarms.sum())
        bootstrap = event_counts[draws].sum(axis=1)
        sensitivity_ci = np.quantile(bootstrap[:, 0] / bootstrap[:, 1], [0.025, 0.975])
        false_ci = np.quantile(bootstrap[:, 2] / bootstrap[:, 3], [0.025, 0.975])
        records.append(dict(
            protocol=protocol, dataset=target, model=name, patients=len(table),
            windows=int(table.windows.sum()), positive_windows=int(table.positive_windows.sum()),
            majority_accuracy=1 - table.positive_windows.sum() / table.windows.sum(),
            patient_mean_accuracy=table.accuracy.mean(), patient_mean_window_f1=table.window_f1.mean(),
            patient_mean_average_precision=table.average_precision.mean(), patient_mean_roc_auc=table.roc_auc.mean(),
            patient_mean_event_sensitivity=table.event_sensitivity.mean(),
            patient_mean_event_f1=table.event_f1.mean(),
            events=int(events), detected=int(detected), false_alarms=int(false), duplicate_ictal_alarms=duplicates,
            background_hours=hours,
            event_sensitivity=detected / events, sensitivity_ci_low=sensitivity_ci[0], sensitivity_ci_high=sensitivity_ci[1],
            event_f1=2 * detected / (events + detected + false + duplicates), false_alarms_per_hour=false / hours,
            false_rate_ci_low=false_ci[0], false_rate_ci_high=false_ci[1],
            flagged_fraction=table.flagged_windows.sum() / table.windows.sum(),
            mean_head_nj_per_window=np.average(table.fold_head_nj_per_window, weights=table.windows),
        ))
    return pd.DataFrame(records)


def partitions(windows: dict[str, pd.DataFrame]):
    """Assign the same fit, calibration, and test patients to every model."""
    for dataset, rows in windows.items():
        groups = rows.patient.to_numpy()
        folds = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
        for fold, (development, test) in enumerate(folds.split(groups, groups=groups), start=1):
            holdout = GroupShuffleSplit(n_splits=1, test_size=CALIBRATION_FRACTION, random_state=SEED + fold)
            fit, calibration = next(holdout.split(development, groups=groups[development]))
            yield "within-corpus", dataset, dataset, fold, development[fit], development[calibration], test

        target = next(other for other in windows if other != dataset)
        holdout = GroupShuffleSplit(n_splits=1, test_size=CALIBRATION_FRACTION, random_state=SEED)
        fit, calibration = next(holdout.split(groups, groups=groups))
        yield "cross-corpus", dataset, target, 1, fit, calibration, np.arange(len(windows[target]))


def run(data: Path, output: Path, pooled: bool = False):
    """Run the frozen outer and cross-corpus splits and publish auditable tables."""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    sources = {name: load_corpus(name, data, output) for name in CORPORA}
    windows = {name: value[0] for name, value in sources.items()}
    reports, selection, predictions, roles = [], [], [], []
    for protocol, source, target, fold, fit, calibration, test in partitions(windows):
        if pooled and protocol != "within-corpus":
            continue
        source_rows, source_events, source_bands, source_full = sources[source]
        target_rows, target_events, target_bands, target_full = sources[target]
        fits, calibrates, tests = source_rows.iloc[fit], source_rows.iloc[calibration], target_rows.iloc[test]
        plan = [("fit", source, fits), ("calibration", source, calibrates), ("test", target, tests)]
        training_source = source
        if pooled:
            other = next(name for name in windows if name != source)
            supplemental_rows, _, supplemental_bands, supplemental_full = sources[other]
            plan.append(("fit", other, supplemental_rows))
            protocol = "pooled-within"
            training_source = "+".join(CORPORA)
        occupied = set()
        for role, dataset, rows in plan:
            subjects = {(dataset, patient) for patient in rows.patient.unique()}
            if subjects & occupied:
                raise AssertionError("A patient crosses fit/calibration/test roles")
            occupied.update(subjects)
            roles.extend(dict(protocol=protocol, source=training_source, target=target, fold=fold,
                              role=role, dataset=dataset, patient=patient) for _, patient in sorted(subjects))
        for name in MODELS:
            bands = name == "spectral-logistic"
            source_x = source_bands if bands else source_full
            target_x = target_bands if bands else target_full
            fit_x, fit_y = source_x[fit], fits.label.to_numpy()
            if pooled:
                supplemental = supplemental_bands if bands else supplemental_full
                fit_x = np.concatenate((fit_x, supplemental))
                fit_y = np.concatenate((fit_y, supplemental_rows.label.to_numpy()))
            fitted = fit_estimator(name, fit_x, fit_y)
            cal_scores, _ = predict(name, fitted, source_x[calibration])
            threshold, info = thresholds(alarm_inputs(calibrates, source_events, cal_scores))
            scores, cost = predict(name, fitted, target_x[test], measure=True)
            metadata = dict(protocol=protocol, source=training_source, target=target, fold=fold, model=name)
            tested = evaluate(tests, target_events, scores, threshold).assign(
                **metadata, dataset=target, fold_head_nj_per_window=cost if cost is not None else np.nan,
            )
            reports.append(tested)
            selection.append(dict(**metadata, threshold=threshold, **info))
            predictions.append(tests.assign(**metadata, score=scores, prediction=(scores >= threshold).astype(np.uint8)))
            print(f"{protocol} {training_source}→{target} fold {fold} | {name} | "
                  f"{tested.detected.sum()}/{tested.events.sum()} events", flush=True)
    patients = pd.concat(reports, ignore_index=True)
    summary = summarize(patients)
    destination = output / "pooled" if pooled else output
    destination.mkdir(parents=True, exist_ok=True)
    summary.to_csv(destination / "summary.csv", index=False)
    patients.to_csv(destination / "patient-metrics.csv", index=False)
    pd.DataFrame(selection).to_csv(destination / "operating-points.csv", index=False)
    pd.DataFrame(roles).to_csv(destination / "patient-splits.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        destination / "window-predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0},
    )
    cohort = pd.concat(windows.values(), ignore_index=True).groupby("dataset").agg(
        patients=("patient", "nunique"), windows=("label", "size"), seizure_windows=("label", "sum"),
    )
    cohort["seizures"] = {name: len(source[1]) for name, source in sources.items()}
    cohort["hours"] = cohort.windows * WINDOW_SECONDS / 3600
    if not pooled:
        cohort.to_csv(destination / "cohort.csv")
    settings = {
        "protocol_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_sha256": {
            name: {
                file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                for file in (data / name / "windows.npz", output / name / "manifest.csv", output / name / "events.csv")
            }
            for name in CORPORA
        },
        "pooled_training": pooled, "outer_folds": OUTER_FOLDS, "calibration_fraction": CALIBRATION_FRACTION,
        "partition_seed": SEED, "neural_seed": NEURAL_SEED, "neural_epochs": EPOCHS,
        "hidden_units": HIDDEN_UNITS, "spike_steps": SPIKE_STEPS, "batch_size": BATCH_SIZE,
        "sample_rate_hz": SAMPLING_HZ, "window_seconds": WINDOW_SECONDS,
        "max_calibration_false_alarms_per_background_hour": MAX_FALSE_ALARMS_PER_HOUR,
        "max_calibration_flagged_fraction": MAX_FLAGGED_FRACTION, "thresholds": THRESHOLDS.tolist(),
        "bootstrap_replicates": BOOTSTRAPS,
    }
    (destination / "benchmark-settings.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/external"))
    parser.add_argument("--output", type=Path, default=Path("results/external"))
    parser.add_argument("--pooled", action="store_true", help="Add the other corpus only to within-corpus fitting.")
    args = parser.parse_args()
    run(args.data, args.output, pooled=args.pooled)
