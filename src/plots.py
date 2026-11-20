"""Regenerate final experiment tables and figures from saved runs."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
import torch
import yaml

from src.datasets import BonnWindows
from src.encoding import encode
from src.utils.seed import seed_everything


def save(figure: plt.Figure, output: Path, name: str) -> None:
    """Write a publication-resolution PNG."""
    figure.savefig(output / name, dpi=300, bbox_inches="tight")
    plt.close(figure)



def paired_bootstrap(predictions: pd.DataFrame, selected: str, output: Path, seed: int) -> None:
    """Estimate uncertainty by resampling recording files within each Bonn set."""
    rows = predictions[predictions["model"].isin(["cnn", selected])].copy()
    rows["tp"] = (rows["label"] == 1) & (rows["prediction"] == 1)
    rows["fp"] = (rows["label"] == 0) & (rows["prediction"] == 1)
    rows["fn"] = (rows["label"] == 1) & (rows["prediction"] == 0)
    per_file = rows.groupby(["model", "seed", "set_id", "recording_id"])[["tp", "fp", "fn"]].sum()
    models = ["cnn", selected]
    seeds = sorted(rows["seed"].unique())
    random = np.random.default_rng(seed)
    replicates = 2000
    counts = np.zeros((len(models), len(seeds), replicates, 3))
    for set_id, group in rows.groupby("set_id"):
        ids = sorted(group["recording_id"].unique())
        draws = random.integers(len(ids), size=(replicates, len(ids)))
        for model_index, model in enumerate(models):
            for seed_index, training_seed in enumerate(seeds):
                data = per_file.loc[(model, training_seed, set_id)].loc[ids].to_numpy()
                counts[model_index, seed_index] += data[draws].sum(axis=1)
    tp, fp, fn = counts.transpose(3, 0, 1, 2)
    f1 = 2 * tp / (2 * tp + fp + fn)
    differences = (f1[1] - f1[0]).mean(axis=0)
    low, high = np.quantile(differences, [0.025, 0.975])
    pd.DataFrame([dict(replicates=replicates, lower_95=low, upper_95=high)]).to_csv(
        output / "paired-f1-recording-bootstrap.csv", index=False
    )


def plots(config: dict) -> None:
    """Summarize paired runs and plot the CNN and validation-selected SNN."""
    output = Path(config["results_dir"])
    selected = (output / "selected-snn.txt").read_text().strip()
    predictions = pd.read_csv(output / "test-predictions.csv")
    measurements = pd.read_csv(output / "test-metrics.csv")
    energy = pd.read_csv(output / "test-energy-by-layer.csv")
    metric_columns = ["accuracy", "f1", "sensitivity", "specificity", "auc"]
    model_energy = energy.groupby(["model", "seed"], as_index=False).agg(
        parameters=("parameters", "first"),
        spike_rate=("spike_rate", "mean"),
        acs_per_window=("acs_per_window", "sum"),
        macs_per_window=("macs_per_window", "sum"),
        arithmetic_pj_per_window=("arithmetic_pj_per_window", "sum"),
    )
    model_energy["subset"] = "A-E"
    energy_columns = [column for column in model_energy.columns if column not in ("model", "seed", "subset")]
    summary = measurements.merge(model_energy, how="left", on=["model", "seed", "subset"])
    summary.groupby(["subset", "model"])[metric_columns + energy_columns].agg(["mean", "std"]).to_csv(output / "test-summary.csv")
    paired = measurements[(measurements["subset"] == "A-E") & measurements["model"].isin(["cnn", selected])]
    paired = paired.pivot(index="seed", columns="model", values="f1")
    (paired[selected] - paired["cnn"]).rename("snn_minus_cnn_f1").to_csv(output / "paired-f1.csv")

    paired_bootstrap(predictions, selected, output, config["seeds"][0])

    figure, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    roc_figure, roc_axis = plt.subplots(figsize=(5, 4), layout="constrained")
    training_figure, training_axis = plt.subplots(figsize=(6, 4), layout="constrained")
    example_seed = config["seeds"][0]
    for name, axis in zip(("cnn", selected), axes):
        run = predictions[(predictions["model"] == name) & (predictions["seed"] == example_seed)]
        ConfusionMatrixDisplay.from_predictions(run["label"], run["prediction"], ax=axis, colorbar=False)
        axis.set_title(name)
        RocCurveDisplay.from_predictions(run["label"], run["score"], ax=roc_axis, name=name)
        log_name = "baseline-validation.csv" if name == "cnn" else f"{name}-validation.csv"
        log = pd.read_csv(output / log_name)
        for seed in config["seeds"]:
            history = log[(log["split"] == "validation") & (log["seed"] == seed)]
            training_axis.plot(history["epoch"], history["f1"], label=f"{name} · {seed}")
    figure.suptitle(f"Confusion matrices · seed {example_seed}")
    roc_axis.set_title(f"Test ROC · seed {example_seed}")
    training_axis.set(xlabel="Epoch", ylabel="Validation seizure F1")
    training_axis.legend(fontsize=8)
    save(figure, output, "confusion-matrices.png")
    save(roc_figure, output, "roc.png")
    save(training_figure, output, "training-curves.png")

    _, method, steps = selected.split("-")
    sample = BonnWindows(Path(config["processed_dir"]) / "train.npz")
    index = int(torch.where(sample.labels == 1)[0][0])
    seed_everything(example_seed)
    events = encode(sample.inputs[index:index + 1], method, int(steps))[:, 0, 0]
    raster, axis = plt.subplots(figsize=(7, 3), layout="constrained")
    for polarity, color in ((1, "#245477"), (-1, "#9a302c")):
        time_step, position = torch.where(events == polarity)
        axis.scatter(position, time_step, s=6, c=color, label=f"{polarity:+}")
    axis.set(xlabel="EEG sample", ylabel="Simulation step", title=f"{selected} input events · training recording")
    axis.legend()
    save(raster, output, "spike-raster.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    with parser.parse_args().config.open() as config_file:
        plots(yaml.safe_load(config_file))
