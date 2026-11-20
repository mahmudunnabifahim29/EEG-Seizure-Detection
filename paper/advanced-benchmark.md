# Advanced Bonn benchmark methods and evidence

The original benchmark established the accuracy and arithmetic trade-off for a matched raw-input CNN and SNN. This follow-up asks how much detection improves when the models can use frequency-domain information. The original Bonn test split had already been reported when the follow-up began. New settings were chosen using development data, saved before inference, and evaluated once on that same split. The resulting comparisons are exploratory. The original benchmark remains the controlled comparison of similarly sized convolutional models.

## Models and model development

| Model | Input and decision | Model selection |
|---|---|---|
| Spectral–temporal SVM | Twelve Hann-window periodogram log-power bands and fourteen waveform descriptors capture slope, curvature, zero crossings, amplitude moments and lagged similarity. A standardized RBF SVM outputs a margin. | Five recording-stratified outer folds on the 425 development recordings. Inside each outer training fold, three grouped folds select C, gamma, and the positive-class margin threshold by F1. Scaling is fit inside each training fold. The full development set repeats inner selection before refitting for the reused test. |
| Time–frequency CNN | Three Conv1d layers extract waveform features. Mean and maximum pooling form a waveform vector. A small linear branch projects 87 Hann-windowed log-power FFT bins. A joint classifier uses both vectors. | Train-only spectral scaling, waveform polarity flips during training, weighted cross-entropy, and AdamW. Select the best validation F1 checkpoint for each of seeds 17, 29, and 43. The decision uses a fixed 0.5 positive-class score cut. |
| Hybrid feature SNN | Twenty-one spectral and temporal features are scaled with training moments. A deterministic signed rate encoder distributes a bounded event count over 12 steps. Sixty-four LIF units feed a two-output linear layer, whose scores are averaged over time. | Weighted cross-entropy with a fast-sigmoid surrogate gradient and AdamW. Select the best validation F1 checkpoint for each of the same three seeds. The 0.5 cut corresponds to choosing the larger output logit. |

The encoded feature vector is a summary of the entire input window, so the 12 simulation slots distribute feature events and carry no sub-window timestamp. The SNN head uses spikes and a real-valued readout. The CNN and SNN changes jointly alter the representation, architecture, and training recipe, so the observed improvement is attributable to the complete pipelines. Related work has used multi-domain features and time/frequency fusion for seizure detection. [Gajić et al.](https://doi.org/10.3389/fncom.2015.00038) · [Sun, Liu and Li](https://doi.org/10.1155/2024/8835396)

The spectral–temporal SVM's five outer folds averaged **97.94% accuracy, 0.9488 seizure F1, and 0.9957 ROC AUC**. Across folds, the sample standard deviation of F1 was 0.0109. The final full-development selection used C=1, gamma=scale, and a margin threshold of 0.08837. The neural checkpoints averaged validation F1 of 0.9736 for the CNN and 0.9451 for the SNN. Those validation values include checkpoint selection. [SVM development folds](../results/advanced-svm/development-folds.csv) · [Frozen SVM settings](../results/advanced-svm/frozen-selection.json) · [CNN validation](../results/advanced-cnn/validation.csv) · [SNN validation](../results/advanced-snn/validation-metrics.csv)

## Reused test results

The full comparison has 1,725 windows from 75 files, with 345 seizure windows. The C–E slice has 1,035 windows from 45 intracranial files and retains the same 345 seizure windows. CNN/SNN entries are means across three model seeds. SVM entries are individual fitted runs. Average precision summarizes precision at levels of recall as the threshold changes and is useful alongside F1 in the imbalanced full split.

| Pipeline | A–E accuracy | A–E seizure F1 | A–E sensitivity | A–E specificity | A–E ROC AUC | A–E average precision | C–E seizure F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original band-power SVM | 0.8139 | 0.6476 | 0.8551 | 0.8036 | 0.9123 | 0.7640 | 0.8116 |
| Spectral–temporal SVM | 0.9814 | 0.9551 | 0.9855 | 0.9804 | 0.9987 | 0.9949 | 0.9564 |
| Original compact CNN | 0.9123 | 0.7816 | 0.7865 | 0.9437 | 0.9438 | 0.8637 | 0.8244 |
| Time–frequency CNN | 0.9772 | 0.9451 | 0.9778 | 0.9771 | 0.9974 | 0.9897 | 0.9486 |
| Original delta SNN | 0.7963 | 0.3713 | 0.4077 | 0.8935 | 0.6820 | 0.3517 | 0.3961 |
| Hybrid feature SNN | 0.9772 | 0.9454 | 0.9865 | 0.9749 | 0.9976 | 0.9932 | 0.9529 |

Evidence is available in the [comparison chart](../results/advanced-comparison/f1-comparison.png), [metric summary](../results/advanced-comparison/summary.csv), and [per-run measurements](../results/advanced-comparison/metrics-by-run.csv).

| Change | A–E F1 difference | 95% recording-bootstrap interval | C–E F1 difference |
|---|---:|---:|---:|
| Spectral–temporal SVM minus original SVM | +0.3074 | +0.2518 to +0.3669 | +0.1448 |
| Time–frequency CNN minus original CNN | +0.1635 | +0.0912 to +0.2576 | +0.1242 |
| Hybrid feature SNN minus original delta SNN | +0.5741 | +0.5260 to +0.6293 | +0.5568 |
| Hybrid feature SNN minus time–frequency CNN | +0.0004 | −0.0116 to +0.0123 | +0.0043 |

The paired intervals use 2,000 resamples with file IDs drawn within each Bonn set, using the same file draws for both models and all seeds. The interval for the two advanced neural models spans zero. The apparent F1 differences between those models are small relative to recording-level variation. These intervals condition on the fitted models and address sampling variation at the file level only. The SVM refit includes validation files, while the neural models fit weights on the original training files only. The improvement comparisons describe complete model-development workflows. [Paired comparisons](../results/advanced-comparison/paired-f1-improvement.csv)

## Arithmetic accounting and publication limits

The advanced CNN has 20,594 trainable parameters. Its convolutional and linear layers count **431,240 dense MACs per window**, costing **1,983.70 nJ per window** under the 45 nm coefficient. The hybrid SNN has 1,538 parameters. Its input and readout connections count about **4,623.46 effective ACs per window**, costing **4.16 ± 0.01 nJ** per window. Counting uses 4.6 pJ per MAC and 0.9 pJ per AC. FFT/periodogram and other feature work, scaling, encoding, normalization, nonlinearities, recurrent state, bias, accumulation of readout scores, and memory costs are outside the synaptic proxy. No comparable estimate was made for the SVM. [CNN calculation](../results/advanced-cnn/test-energy.csv) · [Hybrid SNN calculation](../results/advanced-snn/test-metrics.csv) · [Arithmetic coefficients](https://doi.org/10.1109/ISSCC.2014.6757323)

The advanced results support improved window discrimination on Bonn and a lower estimated arithmetic cost for the hybrid spiking head under this operation model. Bonn file assignments lack verified patient identities. Both the development folds and the reused test therefore support recording-level comparisons. The C–E check restricts EEG modality but does not resolve patient overlap. To establish patient-independent detection and hardware efficiency, a future protocol would freeze the pipelines before evaluation on patient-disjoint continuous EEG and directly measure full-pipeline energy. A controlled feature-matched spiking/non-spiking head comparison would help distinguish the role of spike processing from the effect of engineered features.

## Reproduce

Use the repository's locked environment and prepared Bonn tensors. Each advanced model CLI checks the saved recording split manifest before running. The CNN and SNN use the archived checkpoints. The SVM refits using its frozen settings and threshold.

```sh
export MPLCONFIGDIR="$PWD/.local/matplotlib"
export OPENBLAS_NUM_THREADS=1
.venv/bin/python -m src.advanced_svm evaluate &&
.venv/bin/python -m src.advanced_cnn --evaluate &&
.venv/bin/python -m src.advanced_snn --evaluate &&
.venv/bin/python -m src.advanced_report
```

To repeat model selection and training, run `.venv/bin/python -m src.advanced_svm fit`, `.venv/bin/python -m src.advanced_cnn --device mps`, and `.venv/bin/python -m src.advanced_snn` in a separate checkout. The CNN was trained on Apple MPS. Its evaluation and all SVM and hybrid SNN computations use CPU. The saved artifacts reproduce the reported results even when retraining differs by device.
