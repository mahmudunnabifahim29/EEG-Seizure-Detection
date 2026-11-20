"""Create paired, recording-clustered comparisons from frozen Bonn predictions."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.train import metrics

RESULTS = Path("results")
PAIRS = [
    ("band-power SVM", "Spectral–temporal SVM"),
    ("Compact CNN", "Time–frequency CNN"),
    ("Delta SNN", "Hybrid feature SNN"),
]
MODELS = {
    "band-power SVM": ("band-power-svm", None),
    "Compact CNN": ("cnn", None),
    "Delta SNN": ("snn-delta-5", None),
    "Spectral–temporal SVM": (None, "advanced-svm/reused-test-predictions.csv"),
    "Time–frequency CNN": (None, "advanced-cnn/test-predictions.csv"),
    "Hybrid feature SNN": (None, "advanced-snn/test-predictions.csv"),
}


def load_runs() -> dict[str, pd.DataFrame]:
    """Align all predictions on run, recording ID and window position."""
    baseline = pd.read_csv(RESULTS / "test-predictions.csv")
    manifest = pd.read_csv(RESULTS / "split-manifest.csv").query("split == 'test'")
    reference = manifest.loc[manifest.index.repeat(manifest["windows"]), ["recording_id", "set", "label"]]
    keys = ["recording_id", "set_id", "label"]
    runs = {}
    for name, (original_name, source) in MODELS.items():
        table = (
            baseline[baseline.model == original_name].drop(columns="model").copy()
            if source is None else pd.read_csv(RESULTS / source)
        )
        if "seed" not in table:
            table["seed"] = 0
        table["seed"] = table.seed.fillna(0).astype(int)
        for seed, run in table.groupby("seed"):
            if not np.array_equal(run[keys].to_numpy(), reference.to_numpy()):
                raise ValueError(f"Prediction order or labels differ from the archived split for {name}, seed {seed}")
            if "window_index" in run and not np.array_equal(run.window_index, np.arange(len(run))):
                raise ValueError(f"Window positions differ for {name}, seed {seed}")
        runs[name] = table
    return runs


def score_table(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute window metrics for both held-out subsets and every seed."""
    rows = []
    for name, table in runs.items():
        for subset, restricted in (
            ("A-E", table),
            ("C-E", table[table.set_id.isin(list("CDE"))]),
        ):
            for seed, run in restricted.groupby("seed"):
                labels, predictions, scores = run.label, run.prediction, run.score
                rows.append(dict(model=name, subset=subset, seed=seed,
                                 average_precision=average_precision_score(labels, scores),
                                 **metrics(labels, predictions, scores)))
    return pd.DataFrame(rows)


def paired_numbers(before: pd.DataFrame, after: pd.DataFrame, subset: str) -> dict:
    """Resample recordings within each Bonn set with common draws for both models."""
    samples = 2000
    datasets = [before, after]
    seed_count = before.seed.nunique()
    if set(before.seed) != set(after.seed):
        raise ValueError("Paired bootstrap requires the same seeds")
    counts = np.zeros((2, seed_count, samples, 3))
    for index, table in enumerate(datasets):
        files = table.assign(
            tp=(table.label == 1) & (table.prediction == 1),
            fp=(table.label == 0) & (table.prediction == 1),
            fn=(table.label == 1) & (table.prediction == 0),
        )
        if subset == "C-E":
            files = files[files.set_id.isin(list("CDE"))]
        by_file = files.groupby(["seed", "set_id", "recording_id"])[["tp", "fp", "fn"]].sum()
        rng = np.random.default_rng(2026)
        for set_id, group in files.groupby("set_id"):
            ids = sorted(group.recording_id.unique())
            draws = rng.integers(len(ids), size=(samples, len(ids)))
            for seed_index, seed in enumerate(sorted(files.seed.unique())):
                vectors = by_file.loc[(seed, set_id)].loc[ids].to_numpy()
                counts[index, seed_index] += vectors[draws].sum(axis=1)
    tp, fp, fn = counts.transpose(3, 0, 1, 2)
    scores = 2 * tp / (2 * tp + fp + fn)
    low, high = np.quantile((scores[1] - scores[0]).mean(axis=0), [0.025, 0.975])
    return dict(bootstrap_replicates=samples, lower_95=low, upper_95=high)


def main() -> None:
    """Write the advanced comparison tables and a standalone figure."""
    runs = load_runs()
    measurements = score_table(runs)
    output = RESULTS / "advanced-comparison"
    output.mkdir(parents=True, exist_ok=True)
    measurements.to_csv(output / "metrics-by-run.csv", index=False)
    metric_names = ["accuracy", "f1", "sensitivity", "specificity", "auc", "average_precision"]
    summary = measurements.groupby(["subset", "model"])[metric_names].agg(["mean", "std"])
    summary.to_csv(output / "summary.csv")
    comparisons = []
    cross_model = ("Time–frequency CNN", "Hybrid feature SNN")
    for baseline, candidate in [*PAIRS, cross_model]:
        for subset in ("A-E", "C-E"):
            difference = summary.loc[(subset, candidate), ("f1", "mean")] - summary.loc[(subset, baseline), ("f1", "mean")]
            comparisons.append(dict(baseline=baseline, advanced=candidate, subset=subset,
                                    mean_f1_difference=difference,
                                    **paired_numbers(runs[baseline], runs[candidate], subset)))
    pd.DataFrame(comparisons).to_csv(output / "paired-f1-improvement.csv", index=False)

    names = [name for pair in PAIRS for name in pair]
    positions = np.arange(len(names))
    colors = ["#82919d", "#1b6876"] * 3
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, layout="constrained")
    for axis, subset in zip(axes, ("A-E", "C-E")):
        means = summary.loc[subset].loc[names, ("f1", "mean")].to_numpy()
        axis.barh(positions, means, color=colors, height=0.64)
        axis.set_yticks(positions, names)
        axis.invert_yaxis()
        axis.set_title(f"Bonn {subset}")
        axis.set_xlim(0, 1.09)
        axis.set_xlabel("Mean seizure F1")
        for position, mean in enumerate(means):
            axis.text(mean + 0.02, position, f"{mean:.3f}", ha="left", va="center", fontsize=9)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Original and advanced models on the reused Bonn test split", fontsize=13)
    figure.savefig(output / "f1-comparison.png", dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    main()
