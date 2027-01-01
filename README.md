# EEG seizure detection across Bonn, CHB-MIT, and Siena

This project compares conventional and spiking EEG seizure detectors. The Bonn experiments measure window classification and modeled synaptic arithmetic. The CHB-MIT and Siena experiments test detection on held-out patients and transfer between scalp EEG datasets. [Original protocol and hypotheses](paper/day-1-experiment.md) · [Literature review](paper/day-1-literature.md) · [Zotero bibliography](paper/references.ris)

## Patient-separated scalp EEG and matched Bonn heads

The new scalp benchmark covers 37 distinct patients and 11,100 four-second windows from selected 20-minute excerpts. It compares four detectors on held-out patients and in both cross-dataset directions. Siena-trained boosting detected 18 of 23 CHB-MIT events, with 84.31 false alerts per background hour. In the reverse direction, CHB-MIT-trained spectral logistic detected 5 of 14 Siena events with 1.81 false alerts per background hour. The rates describe the sampled excerpts. [Methods, results, and replay](paper/external-benchmark.md)

On 425 Bonn development files, the feature-matched dense and spiking heads averaged 0.9293 and 0.9277 seizure F1, respectively. The spiking head used 38.7% less modeled synaptic arithmetic energy. [Matched-head analysis](results/bonn-head-comparison/README.md)

Explore the workflow, detection results, and energy estimates in the [HTML research diagram](paper/eeg-seizure-research-diagram.html) or [PDF research diagram](paper/eeg-seizure-research-diagram.pdf).

## Advanced Bonn benchmark

The follow-up adds spectral–temporal features to an SVM, a waveform-plus-spectrum CNN, and a hybrid feature SNN. Each improved over its original counterpart on Bonn's reused test split.

| Advanced model | Test accuracy | Seizure F1 | Original seizure F1 |
|---|---:|---:|---:|
| Spectral–temporal SVM | 98.14% | 0.955 | 0.648 |
| Time–frequency CNN | 97.72% | 0.945 | 0.782 |
| Hybrid feature SNN | 97.72% | 0.945 | 0.371 |

The SVM also averaged 0.949 F1 across five nested, recording-grouped development folds. See the [advanced methods, limits, and replay commands](paper/advanced-benchmark.md) and [comparison results](results/advanced-comparison/summary.csv).

## Original held-out results

The CNN and validation-selected SNN were each trained on Apple MPS with three paired seeds and evaluated on CPU. The table reports mean ± sample standard deviation for the neural models. The SVM and majority reference are single deterministic runs.

| Model | Accuracy | Seizure F1 | Sensitivity | Specificity | ROC AUC | Estimated synaptic nJ/window |
|---|---:|---:|---:|---:|---:|---:|
| Majority | 0.800 | 0.000 | 0.000 | 1.000 | 0.500 | — |
| Band-power SVM | 0.814 | 0.648 | 0.855 | 0.804 | 0.912 | — |
| CNN | 0.912 ± 0.006 | 0.782 ± 0.020 | 0.786 ± 0.041 | 0.944 ± 0.005 | 0.944 ± 0.011 | 153.57 |
| SNN, delta, T=5 | 0.796 ± 0.072 | 0.371 ± 0.336 | 0.408 ± 0.354 | 0.893 ± 0.125 | 0.682 ± 0.168 | 6.24 ± 2.82 |

The SNN used about one twenty-fifth of the CNN's estimated synaptic arithmetic energy. The paired SNN-minus-CNN F1 difference was −0.4103, with a 95% recording-bootstrap interval of −0.4864 to −0.3167, exceeding the proposed 0.03 tolerance in magnitude. Seed 29 predicted every test window as non-seizure. The arithmetic estimate excludes encoding, memory, pooling, bias and neuron state updates. [Full results and encoder sweep](results/test-summary.csv) · [Paired F1 interval](results/paired-f1-recording-bootstrap.csv) · [Layer operation counts](results/test-energy-by-layer.csv)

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

## Reproduce the results

A fresh checkout includes the validation logs and the 21 fitted neural checkpoints. After installing the locked dependencies, run from the repository root:

```sh
export MPLCONFIGDIR="$PWD/.local/matplotlib"
.venv/bin/python -m src.fetch_bonn &&
.venv/bin/python -m src.datasets --config configs/bonn.yaml &&
cmp data/processed/split-manifest.csv results/split-manifest.csv &&
.venv/bin/python -m src.evaluate --config configs/snn.yaml &&
.venv/bin/python -m src.plots --config configs/snn.yaml
```

The downloader retrieves and verifies the five University Hospital Bonn archives. To check an existing dataset offline, run `.venv/bin/python -m src.fetch_bonn --verify-only`. The dataset contains 500 distinct recordings with 4,097 integer samples per file. Z/O/N/F/S correspond to A/B/C/D/E, and E is the seizure class. The distribution page lists 4,096 samples per file. Cite the original Bonn publication when reporting results. [Download documentation](https://neurophysicsbonn.de/downloads), [Andrzejak et al., 2001](https://doi.org/10.1103/PhysRevE.64.061907).

Preprocessing assigns 70/15/15 files from each archive to train, validation and test before extracting nonoverlapping 174-sample windows. It z-scores each window independently. The raw EEG plot uses training files. Bonn lacks file-to-patient mapping, so a shared patient can appear in more than one split.

## Rerun training

In a separate checkout or after saving any outputs you want to keep, create the split as above and run:

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python -m src.train --config configs/baselines.yaml
.venv/bin/python -m src.train --config configs/snn.yaml
.venv/bin/python -m src.run_ablations --config configs/snn.yaml
```

Training reads only train and validation data. Both neural models use matching layer dimensions, training-class weights, AdamW settings, seeds and epoch caps. Validation F1 selects checkpoints and then the main SNN configuration. Rate encoding samples signed events with probability `min(abs(z) / 3, 1)` each step. Delta encoding keeps changes that cross a 0.5 z-score threshold and places chronological blocks into simulation steps. The output uses spike counts, with ties assigned to non-seizure.

After training, run the evaluation and plots commands above. Final outputs include labeled window scores with file IDs, full and intracranial-slice metrics, and per-layer operation costs for the full test split. The summary averages the three per-layer input spike densities and estimates energy from 45 nm arithmetic costs. Replay the versioned checkpoints to reproduce the reported table when hardware or library differences affect retraining.
