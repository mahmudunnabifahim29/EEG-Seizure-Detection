# Project
Thesis: energy-efficient SNNs vs CNNs for EEG seizure detection.
Datasets: Bonn EEG (main), CHB-MIT subset (optional extension).
Environment: MacBook Air M1, PyTorch MPS, snnTorch.

# Rules
@AGENTS.md
- Fix seeds; run 3-5 seeds and report mean and std.
- Test set is touched only for final evaluation.
- Explain every non-trivial piece of code you write.
- Never fabricate results or citations. If unsure, say so.
- Commit small, meaningful changes.

# Commands
- Train: python -m src.train --config configs/snn.yaml
- Evaluate: python -m src.evaluate --config configs/snn.yaml
