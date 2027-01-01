# Work

## Research question
Can an SNN match a dense/CNN EEG seizure detector with fewer estimated synaptic operations, and does performance transfer to unseen scalp EEG patients and datasets?

## Data and scope
- Bonn: 500 recordings across A–E, 4,097 samples/file as handled by the code; window classification. No verified patient IDs, so recording-separated is not patient-separated.
- CHB-MIT (23 patients) and Siena (14): current benchmark uses seizure-enriched, selected 20-minute excerpts (11,100 four-second windows). These are not full continuous recordings and have already been examined.

## Methods
Raw CNN/SNN encoders, band-power SVM, advanced spectral-temporal SVM/time-frequency CNN/hybrid SNN, matched-feature dense/SNN heads, and excerpt-based scalp EEG baselines. Energy is modeled synaptic arithmetic, not measured device energy.

## Map and run
`configs/` contains experiment settings; `src/` training, evaluation and benchmark scripts; `results/` archived metrics/predictions/checkpoints; `paper/` methods and manuscript material. Environment/replay instructions are in `README.md`; expected local setup is Python 3.11, requirements-lock, optional MPS on Apple Silicon. Bonn replay commands are documented there; scalp replay commands are in `paper/external-benchmark.md`.

## Current status
The working tree is dirty. Do not attribute uncommitted artifacts to HEAD. See `02_DONE.md` for evidence and gaps.
