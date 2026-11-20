# Repository structure

| Location | Purpose |
|---|---|
| [WORK_PROGRESS.md](WORK_PROGRESS.md) | Milestones, completed checks, and remaining thesis-side work |
| [README.md](README.md) | Setup, results at a glance, and reproduction commands |
| [configs/](configs/) | Bonn split and window settings, CNN/SVM settings, and SNN settings |
| [src/fetch_bonn.py](src/fetch_bonn.py) | Original Bonn dataset download and integrity verification |
| [src/datasets.py](src/datasets.py) | Stratified recording-file split, z-scored windows, and raw signal plot |
| [src/encoding.py](src/encoding.py) | Signed rate and delta encoding |
| [src/models.py](src/models.py), [src/train.py](src/train.py), [src/run_ablations.py](src/run_ablations.py) | Matched CNN/SNN models, SVM baseline, validation training, and six SNN settings |
| [src/evaluate.py](src/evaluate.py), [src/energy.py](src/energy.py), [src/plots.py](src/plots.py) | Frozen test evaluation, operation counting, summary tables, and figures |
| [src/advanced_svm.py](src/advanced_svm.py), [src/advanced_cnn.py](src/advanced_cnn.py), [src/advanced_snn.py](src/advanced_snn.py) | Nested SVM development and frozen evaluation of three advanced pipelines |
| [src/advanced_report.py](src/advanced_report.py), [results/advanced-comparison/](results/advanced-comparison/) | Paired recording bootstrap, advanced metrics, and comparison figure |
| `data/raw/` | Local Bonn recordings in folders Z/O/N/F/S, equivalent to sets A–E |
| `data/processed/` | Local split tensors and regenerated split manifest |
| [results/](results/) | Versioned benchmark artifacts, including checkpoints, split manifest, metrics, predictions, and figures |
| [paper/গবেষণা-নির্দেশিকা.md](paper/গবেষণা-নির্দেশিকা.md) | Bangla walkthrough of the research question, implementation, results, and limitations |
| [paper/advanced-benchmark.md](paper/advanced-benchmark.md) | Advanced methods, results, limitations, and reproduction commands |
| [paper/](paper/) | Literature, Zotero-ready RIS bibliography, experiment plan, and thesis preparation notes |
| [requirements.txt](requirements.txt), [requirements-lock.txt](requirements-lock.txt) | Direct dependencies and the verified Apple Silicon environment snapshot |
| `.venv/`, `.local/` | Local interpreter environment and supporting tools |

The data flow is Bonn ZIP files → validated recording files → per-set recording split → normalized windows → validation training and checkpoint selection → frozen held-out evaluation → figures and tables. The raw and processed data directories are excluded from Git. The validation logs and trained weights are versioned so a fresh clone can replay the main result without repeating model training.
