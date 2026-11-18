# Day 1 experiment plan

## Research gap

Published work already demonstrates seizure classification using spiking networks, including on Bonn. Published Bonn results use different label definitions and feature pipelines, making comparisons across papers difficult. A controlled experiment can quantify the trade-off using the same Bonn inputs, recording-file split and layer dimensions for a CNN and an SNN. Counting layer operations alongside predictive metrics makes the effect of spike encoding and simulation length inspectable. Such results establish performance on held-out Bonn files, with patient generalization and deployment energy left for later evaluation.

## Proposed contributions

1. Reproducible Bonn E versus A–D classification with split manifests, a band-power SVM and matched CNN/SNN baselines.
2. Paired evaluation of rate and delta encoding across three simulation lengths.
3. Per-layer operation accounting and a documented arithmetic energy estimate alongside classification metrics.

## Hypotheses

1. The best validation-selected SNN finishes within 0.03 absolute seizure F1 of the CNN on average across paired seeds. Treat this proposed margin as a descriptive threshold, with uncertainty reported.
2. That SNN has lower modeled synaptic arithmetic energy per window than the matched CNN under the specified operation costs.
3. Encoding and simulation length change spike activity and the F1–energy trade-off.

## Protocol

- Use all five sets. Allocate a fixed 70/15/15 split within each archive before extracting windows. Retain the same manifests for all methods and seeds. Bonn lacks a file-to-patient mapping, so shared patients can remain across splits. Report E versus C–D as a secondary slice of held-out predictions to help assess the influence of the healthy scalp recordings in A–B.
- At 173.61 Hz use nonoverlapping 174-sample windows, drop the trailing partial window, and z-score each window independently. For the SVM, fit feature scaling on training windows only. Log a majority-class reference as context for accuracy.
- Pair a compact two-layer Conv1d–ReLU CNN with a Conv1d–LIF SNN using identical channel, kernel and linear dimensions. Use AdamW, equal epoch caps and validation F1 for early stopping. Use the same rate and delta preprocessing across seeds, with a documented signed-event representation and consistent input dimensions. Pilot on training and validation at T=10. Then run 3 paired seeds and T=5, 10 and 20 for each encoding. Freeze all configurations and the primary SNN selection before opening the final test set.
- Report window accuracy, seizure F1, sensitivity, specificity and ROC AUC with mean and sample standard deviation across seeds. Use predicted scores for ROC AUC. Report paired F1 differences and retain predictions with file IDs so recording-clustered uncertainty can be estimated. Repeated seeds measure training variability on the same held-out data.
- Count dense CNN MACs and SNN effective ACs by layer and time step using presynaptic activity and actual fan-out. Count any real-valued multiply-accumulate path as MACs. Report spikes, ACs and MACs separately. Apply 0.9 pJ per AC and 4.6 pJ per MAC under the stated 45 nm proxy. Report this as synaptic arithmetic energy per window and list excluded costs, including encoding, membrane state updates, memory access and hardware overhead.
- Start with a one-epoch timing pilot. Estimate the total runtime from that pilot, train the baseline and main configuration first, and run the remaining ablations within the three-day compute budget. Save seeds, manifests, configurations, checkpoints and CSV metrics for reproducibility.
