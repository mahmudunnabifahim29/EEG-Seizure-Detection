Project: SNN vs CNN for EEG seizure detection (thesis).
Stack: Python 3.11, PyTorch (device = mps if available), snnTorch, MNE,
scikit-learn, numpy, pandas, matplotlib.
Rules:
- Always set seeds (random, numpy, torch) via utils/seed.py
- Never use the test set for tuning or early stopping
- Split by patient/recording, never by random window
- Use type hints, docstrings, and YAML configs, no hardcoded paths
- Log accuracy, F1, sensitivity, specificity, AUC to results/*.csv
- Keep models small enough for a MacBook Air M1
