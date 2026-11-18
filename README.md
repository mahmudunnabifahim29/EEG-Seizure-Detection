# SNN vs CNN for Bonn EEG seizure detection

This project compares classification performance and estimated synaptic arithmetic costs for matched CNN and spiking CNN baselines on the Bonn EEG dataset. See the [literature notes](paper/day-1-literature.md) and [experiment plan](paper/day-1-experiment.md).

## Local environment

The workspace has an Apple Silicon Python 3.11.18 virtual environment at `.venv`. From this project directory:

```sh
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1
export MPLCONFIGDIR="$PWD/.local/matplotlib"
python -c 'import torch, snntorch; print(torch.__version__, snntorch.__version__, torch.backends.mps.is_available())'
```

To reproduce the Apple Silicon environment with an existing Python 3.11 interpreter:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip check
```

The lock captures the verified environment snapshot. Use CPU on systems where MPS is unavailable. In this workspace a Conv1d/LIF training step passed on CPU and MPS with normal macOS GPU access.

## Bonn EEG

Download the five University Hospital Bonn archives and validate their recording files with:

```sh
.venv/bin/python -m src.fetch_bonn
```

The current download contains 500 distinct recordings with 4,097 integer samples each. Z/O/N/F/S correspond to A/B/C/D/E, and E is the seizure class. The [distribution page](https://neurophysicsbonn.de/downloads) lists 4,096 samples per file. Cite the [original study](https://doi.org/10.1103/PhysRevE.64.061907) when reporting results.

## Preprocessing and baseline validation

From the project directory:

```sh
.venv/bin/python -m src.datasets --config configs/bonn.yaml
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m src.train --config configs/baselines.yaml
```

Preprocessing assigns 70/15/15 files from each archive to train, validation and test before windowing. Each 174-sample window is z-scored independently. The split manifest and NumPy files are in `data/processed/`. The raw EEG plot uses training recordings. Bonn lacks file-to-patient mapping, so a shared patient can appear in more than one split.

Baseline training reads train and validation only. It saves epoch metrics in `results/baseline-validation.csv` and CNN checkpoints selected by validation F1.

## SNN experiments and final analysis

Run the main rate-encoded SNN and the five remaining ablations before opening the test split.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=1
export MPLCONFIGDIR="$PWD/.local/matplotlib"
.venv/bin/python -m src.train --config configs/snn.yaml
.venv/bin/python -m src.run_ablations --config configs/snn.yaml
.venv/bin/python -m src.evaluate --config configs/snn.yaml
.venv/bin/python -m src.plots --config configs/snn.yaml
```

Both neural baselines use training-class weights and the same layer dimensions, AdamW settings, seeds and epoch limits. Evaluation selects the SNN configuration by the mean of best validation F1 across the three seeds. The final CSVs record window scores with file IDs, metrics for the full held-out split and its intracranial subset, and synaptic operation costs. The energy figures estimate 45 nm synaptic arithmetic only.
