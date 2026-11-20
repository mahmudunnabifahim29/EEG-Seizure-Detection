# Work progress

Updated 2026-11-21 (Asia/Dhaka). Update this file when an experiment, data source, or thesis milestone changes.

| Guide milestone | State | Evidence |
|---|---|---|
| Environment | Complete | Python 3.11.18, 44 pinned packages, successful PyTorch/snnTorch smoke checks on CPU and Apple MPS |
| Day 1 · Literature and design | Complete | Twenty primary-source study notes, 22 Zotero-ready references including the dataset and energy sources, three hypotheses, and the experiment plan |
| Day 2 · Bonn data | Complete | 500 checksum-verified originals, 500 disjoint recording assignments, 11,500 normalized windows, training-only raw EEG plot |
| Day 3 · Baselines and encoding | Complete | Band-power SVM and matched two-layer CNN, with signed rate and delta encoders |
| Day 4 · Main experiments | Complete | Three CNN seeds and 18 SNN training runs across both encoders and T=5, 10, and 20. Validation selected delta at five steps. |
| Day 5 · Evaluation and figures | Complete | Frozen test evaluation for all models, 39,675 window predictions, per-layer arithmetic estimates, and five 300 dpi figures. Metrics checked against the window predictions. |
| Bangla project walkthrough | Complete | [Bangla research guide](paper/গবেষণা-নির্দেশিকা.md) with the verified numerical results, worked examples, code map, and viva explanation. The documented replay commands regenerated the archived results without a diff. |
| Day 6 · Thesis preparation | Author draft pending | Results interpretation, section checklist, and 15 viva rehearsal topics in `paper/` |
| Day 7 · Reproducibility and review | Technical replay complete | Fresh clone installed the 44 locked dependencies, fetched Bonn, and regenerated the split manifest, result CSVs and figures byte for byte |

## Recorded decisions

- Bonn is the benchmark specified for the seven-day study. CHB-MIT is an optional extension in the guide.
- The CNN's initial unweighted training collapsed to the majority class. Both neural models then used weights computed from the training split and were trained on the same Apple GPU before final evaluation.
- The full held-out split produced CNN F1 0.7816 and selected SNN F1 0.3713. Mean estimated synaptic arithmetic was 153.57 nJ/window and 6.24 nJ/window, respectively. The accuracy-matching hypothesis was unsupported.
- The low-cost SNN seed that predicted every window as non-seizure contributes to the average. See [results and viva notes](paper/results-and-viva-notes.md).

## Cleanup and remaining thesis work

Removed 898.3 MiB of package cache, project Python bytecode, and the disposable verification clone. Rechecked the installed runtime and all five local Bonn sets afterward. Raw data, prepared splits, logs, figures, and checkpoints remain available.

The guide assigns first-draft authorship to the student. Manuscript citation checks, any institutional similarity check, and supervisor review follow that draft. Public release, preprint submission, and CHB-MIT validation are later activities. Individual literature entries identify results supported by the primary abstract.

## Advanced benchmark

Complete. Original results are archived alongside the advanced comparison. Validation-selected models and the SVM settings were committed before the follow-up test inference.

- Added a spectral–temporal SVM with nested file-grouped development validation, a waveform-plus-spectrum CNN, and a hybrid feature SNN. F1 on the reused Bonn split increased to 0.955, 0.945, and 0.945, respectively.
- Added a separate intracranial C–E view, 2,000 paired recording bootstrap resamples, layer-operation cost estimates, and a 300 dpi comparison figure.
- Repeated SVM model selection and all three frozen evaluations. Every advanced result file reproduced without a Git diff. Checked the original artifacts separately and verified local links and numerical examples in both guides.
- Expanded and renamed the [Bangla research guide](paper/গবেষণা-নির্দেশিকা.md). The [advanced research notes](paper/advanced-benchmark.md) document the reused benchmark, comparisons, and steps for independent validation.
