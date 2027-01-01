# Feature-matched Bonn head comparison

Three heads using the same engineered EEG features achieved similar seizure F1 in Bonn development cross-validation. The hybrid SNN used 38.7% less estimated synaptic arithmetic energy than the parameter-matched dense head under the study's operation model. This estimate covers the head layers only.

## Design

The experiment used the 425 recordings and 9,775 windows in the archived Bonn training and validation splits. Five outer folds assigned complete recording files and stratified by Bonn set. Each fold scored 85 files, including 17 files from each set, and fit on the remaining 340. The original test tensors and predictions stayed outside this experiment.

Each head used the existing hybrid SNN's 21 spectral and temporal descriptors and had 1,538 trainable parameters. Training-fold data determined feature scaling and class weights. The dense head used a 64-unit ReLU layer and a two-logit linear output. The quantized dense head used the same architecture with standardized features clipped and rounded to the values recoverable from the signed event counts. Those counts determine the hybrid SNN's entire 12-step input schedule. The SNN used the existing 64-unit leaky integrate-and-fire layer and a linear readout averaged over steps.

All heads used the same paired seeds (17, 29, 43), shuffled batch order within each seed, class-weighted cross-entropy, AdamW, 45 fixed training epochs, and the larger of the two output logits for decisions. Each score comes from an outer fold that excluded the scored file during fitting. The experiment pools out-of-fold decisions per seed, then averages seizure F1 over the three seeds.

## Results

| Head | Seizure F1 | Sensitivity | Specificity | Mean synaptic operations / window | Estimated nJ / window |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 0.9293 | 0.9405 | 0.9791 | 1,472 MAC | 6.77 |
| Quantized dense | 0.9254 | 0.9369 | 0.9780 | 1,472 MAC | 6.77 |
| Hybrid SNN | 0.9277 | 0.9386 | 0.9788 | 4,615 effective AC | 4.15 |

The hybrid SNN's F1 difference was −0.0016 against the dense head (95% recording-bootstrap interval −0.0073 to +0.0042) and +0.0023 against the quantized dense head (−0.0018 to +0.0064). These intervals use 2,000 paired recording resamples within Bonn sets and condition on the fitted cross-validation predictions. The folds share training files and Bonn supplies no verified patient identities for the file assignments. The differences describe these particular training recipes and provide limited evidence about comparative F1.

The arithmetic proxy applies 4.6 pJ per dense multiply–accumulate (MAC) and 0.9 pJ per effective spike-driven accumulate (AC) to the two linear layers. The SNN counts more operations across its 12 steps and gets a lower estimate from the assumed AC coefficient. The quantized dense head uses floating-point weights and layers in this run. The proxy excludes feature extraction, scaling, quantization, event encoding, membrane updates, score averaging, activations, bias, and memory traffic. It yields a 1.63-fold matched-head ratio. Device energy and latency require direct measurement. [Arithmetic coefficients](https://doi.org/10.1109/ISSCC.2014.6757323)

## Reproduce

Run from the repository root with the locked environment and prepared Bonn training and validation tensors.

```sh
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.local/matplotlib" \
  .venv/bin/python -m src.bonn_head_comparison --jobs 3
```

[Experiment code](../../src/bonn_head_comparison.py) · [Settings](settings.json) · [Outer-fold files](outer-fold-recordings.csv) · [Per-fold results](fold-metrics.csv) · [Pooled metrics](pooled-metrics.csv) · [Paired F1 intervals](paired-f1.csv) · [Window predictions](development-predictions.csv.gz) · [Previous benchmark](../../paper/advanced-benchmark.md)
