"""Build the Bonn file-level split and window tensors."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
import yaml

SETS = dict(zip("ABCDE", "ZONFS"))
SPLITS = ("train", "validation", "test")


class BonnWindows(Dataset):
    """Load one prepared split with a channel axis for Conv1d."""

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            self.inputs = torch.from_numpy(data["inputs"])
            self.labels = torch.from_numpy(data["labels"])
            self.recording_ids = data["recording_ids"]
            self.set_ids = data["set_ids"]

    def __len__(self) -> int:
        return self.labels.numel()

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[index], self.labels[index]


def prepare(config: dict) -> None:
    """Split recordings by set, then create normalized nonoverlapping windows."""
    rng = np.random.default_rng(config["split_seed"])
    output = Path(config["processed_dir"])
    output.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(config["raw_dir"])
    width = round(config["sampling_hz"] * config["window_seconds"])
    assignments = {split: [] for split in SPLITS}
    for set_id, prefix in SETS.items():
        paths = sorted((raw_dir / prefix).glob(f"{prefix}[0-9][0-9][0-9].txt"))
        if len(paths) != 100:
            raise ValueError(f"Expected 100 recordings for {set_id}, found {len(paths)}")
        train_end = round(len(paths) * config["train_fraction"])
        validation_end = train_end + round(len(paths) * config["validation_fraction"])
        groups = np.split(rng.permutation(len(paths)), [train_end, validation_end])
        for split, indices in zip(SPLITS, groups):
            assignments[split].extend((set_id, paths[index]) for index in indices)

    manifest = []
    examples = {}
    for split, recordings in assignments.items():
        inputs, labels, ids, sets = [], [], [], []
        for set_id, path in recordings:
            signal = np.loadtxt(path, dtype=np.float32)
            if signal.ndim != 1 or signal.size not in (4096, 4097) or not np.isfinite(signal).all():
                raise ValueError(f"Invalid Bonn recording: {path}")
            count = signal.size // width
            windows = signal[:count * width].reshape(count, width)
            if split == "train" and set_id not in examples:
                examples[set_id] = windows[0].copy()
            stdev = windows.std(axis=1, keepdims=True)
            windows = (windows - windows.mean(axis=1, keepdims=True)) / np.where(stdev > 0, stdev, 1)
            label = int(set_id == "E")
            inputs.append(windows[:, None, :])
            labels.extend([label] * count)
            ids.extend([path.stem] * count)
            sets.extend([set_id] * count)
            manifest.append((split, set_id, path.stem, label, count))
        np.savez_compressed(
            output / f"{split}.npz",
            inputs=np.concatenate(inputs),
            labels=np.asarray(labels, dtype=np.int64),
            recording_ids=np.asarray(ids),
            set_ids=np.asarray(sets),
        )
        print(f"{split}: {len(recordings)} files, {len(labels) - sum(labels)} non-seizure and {sum(labels)} seizure windows")

    with (output / "split-manifest.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("split", "set", "recording_id", "label", "windows"))
        writer.writerows(manifest)
    plot_examples(examples, config["sampling_hz"], Path(config["plot_path"]))


def plot_examples(examples: dict[str, np.ndarray], sampling_hz: float, output: Path) -> None:
    """Save examples from training files before z-score normalization."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(examples), 1, figsize=(8, 7), sharex=True, layout="constrained")
    for (set_id, signal), axis in zip(examples.items(), axes):
        axis.plot(np.arange(signal.size) / sampling_hz, signal, color="#9a302c" if set_id == "E" else "#245477")
        axis.set_title(f"Set {set_id} · {'seizure' if set_id == 'E' else 'non-seizure'}", loc="left")
    figure.supylabel("Amplitude (digitizer units)")
    axes[-1].set_xlabel("Time (s)")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    with parser.parse_args().config.open() as config_file:
        prepare(yaml.safe_load(config_file))
