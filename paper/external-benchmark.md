# Patient-separated scalp EEG seizure detection

The Bonn benchmark established a window-classification result on curated, single-channel EEG. Two additions test where that result carries over. An experiment compares spiking and dense heads on Bonn development files with their input features held fixed. A scalp EEG benchmark evaluates new detectors on unseen patients within CHB-MIT and Siena and transfers those detectors in both directions between the datasets.

## What the Bonn audit changed

| Bonn head | Mean out-of-fold seizure F1 | Estimated synaptic nJ per window |
|---|---:|---:|
| Dense | 0.9293 | 6.77 |
| Quantized dense | 0.9254 | 6.77 |
| Hybrid SNN | 0.9277 | 4.15 |

All heads use the same 21 input features and have 1,538 parameters. Five recording-grouped folds cover all 425 development files, with three paired training seeds. The dense quantized head receives the signed counts that determine the SNN event sequence. The mean paired SNN-minus-dense F1 difference was −0.0016 (95% recording-bootstrap interval −0.0073 to +0.0042). The SNN head’s modeled synaptic arithmetic energy was 38.7% lower. The estimate uses 0.9 pJ per accumulate and 4.6 pJ per multiply–accumulate and excludes feature extraction, spike encoding, neuron state, memory, and device overhead. [Matched-head experiment and replay](../results/bonn-head-comparison/README.md) · [Arithmetic coefficients](https://doi.org/10.1109/ISSCC.2014.6757323)

Bonn’s archive lacks patient and electrode-contact assignments. A–B are healthy scalp recordings. C–E come from epilepsy patients and contain curated intracranial segments, with recording sites varying by group. The original comparison and the matched-head analysis group by recorded file. The previously reported 0.9454 hybrid SNN seizure F1 came from an exploratory reuse of the Bonn test split. The matched-head experiment used development data only. [Bonn study](https://doi.org/10.1103/PhysRevE.64.061907) · [Bonn archive documentation](https://www.upf.edu/web/ntsa/downloads/-/asset_publisher/xvT6E4pczrBw/content/2001-indications-of-nonlinear-deterministic-and-finite-dimensional-structures-in-time-series-of-brain-electrical-activity-dependence-on-recording-regi) · [Earlier follow-up](advanced-benchmark.md)

## Cohort construction

| Source | Patients | Scalp EEG hours | Annotated seizures | Four-second windows | Seizure windows |
|---|---:|---:|---:|---:|---:|
| CHB-MIT | 23 | 7.67 | 23 | 6,900 | 358 |
| Siena | 14 | 4.67 | 14 | 4,200 | 232 |

For each eligible patient, select the first compatible seizure-annotated EDF in lexical order. Take a four-second-aligned 20-minute excerpt centered as closely as possible on the first valid annotated seizure onset. Shift the excerpt as needed to stay within the file. Preserve all consecutive background and seizure windows in the excerpt. Clip additional reference intervals at excerpt boundaries where necessary. The protocol intentionally enriches for seizure events, so it evaluates selected excerpts. [CHB-MIT inclusion manifest](../results/external/chbmit/manifest.csv) · [Siena inclusion manifest](../results/external/siena/manifest.csv)

The CHB-MIT extraction uses the PhysioNet file list and case summaries. It omits chb21 because chb01 and chb21 are recordings of the same person and includes the later-added chb24 subject. Siena uses the original PhysioNet EDF and pinned SzCORE event annotations mapped to the original records by NEMAR. Dataset-specific metadata, hashes of the selected EDF byte ranges and exclusion reasons are stored with the manifests. [CHB-MIT release](https://doi.org/10.13026/C2K01R) · [Siena release](https://doi.org/10.13026/5d4a-j060) · [Siena recording study](https://doi.org/10.3390/pr8070846) · [SzCORE Siena](https://epilepsybenchmarks.com/datasets/siena/) · [Pinned annotation mapping](https://github.com/nemarDatasets/nm000385/tree/50f2fa7cd7eed24c3db13ffa5e515b22ace75c15/derivatives/szcore)

### Common signal and model inputs

The fixed bipolar montage is FP1–F7, F7–T7, T7–P7, P7–O1, FP2–F8, F8–T8, T8–P8 and P8–O2. CHB-MIT provides these differences directly. Siena differences are computed from named electrodes. The signals are calibrated to microvolts, antialias-resampled to 128 Hz and cut into consecutive four-second windows. A window is positive if its midpoint falls inside an annotated seizure.

Spectral logistic regression uses the median and maximum five-band log relative power across eight channels. The expanded representation includes median and maximum summaries of amplitude, spectral entropy, line length, sign changes and lagged similarity. Gradient boosting, the 32-unit dense head and the 32-unit spiking head share these 24 features. The neural heads use class-weighted fitting, a fixed training budget and the same training seed. Neural input scaling is fit only on training patients. The SNN encodes each standardized feature into eight signed-event steps. Its event steps represent an already completed window.

## Evaluation and alerts

Within each scalp dataset, five outer patient-grouped folds evaluate each patient once. For each fold, an independent subset of roughly 25% of development patients calibrates the threshold of the fitted model. Bidirectional transfer fits and calibrates on the source dataset and scores all patients in the other dataset with the frozen model and threshold. Every competing model sees the same patient assignments. [Patient split manifest](../results/external/patient-splits.csv)

An alert is emitted at the end of the first flagged window in a contiguous run. An emission inside a reference seizure detects it once. Emissions outside all reference seizures count as false alarms. Additional emissions inside a previously detected seizure count as duplicates and reduce event precision. An alert started before a seizure receives no credit for remaining active into the seizure. The primary operational summaries are detected events and false alerts per background hour. We also report patient-mean window average precision, seizure F1, ROC AUC, the proportion of time flagged, and repeated ictal alerts. The method is retrospective, uses excerpt-level resampling, and uses strict timestamps without the SzCORE tolerance, merging or long-event-splitting rules. [SzCORE evaluation recommendations](https://doi.org/10.1111/epi.18113)

Within each calibration set, select the threshold that maximizes event F1 subject to at most two false alerts per background hour and 10% of windows flagged. The threshold grid includes a no-alert option. These are experimental calibration limits. New patients and acquisition settings can produce different alarm rates. Patient-resampling percentile intervals use 2,000 draws, condition on fitted models and selected thresholds, and describe the sampled cohort. Cohorts are small at the patient and event level, and the within-dataset folds share training patients. [Operating points](../results/external/operating-points.csv)

## Scalp EEG results

Always predicting seizure-free gives **94.8%** window accuracy on CHB-MIT and **94.5%** on Siena, with zero detections. The tables report how many annotated seizures each model detected at its calibration-selected threshold. Window average precision (AP) summarizes ranking quality across thresholds and is averaged over patients.

| Fit and test | Detector | Detected | False alerts per background hour | Mean patient window AP |
|---|---|---:|---:|---:|
| CHB-MIT → held-out CHB-MIT | Spectral logistic | 0/23 | 1.10 | 0.176 |
| CHB-MIT → held-out CHB-MIT | Spectral–temporal boosting | 2/23 | 0.83 | 0.474 |
| CHB-MIT → held-out CHB-MIT | Dense head | 3/23 | 1.65 | 0.517 |
| CHB-MIT → held-out CHB-MIT | Spiking head | 6/23 | 2.34 | 0.523 |
| Siena → held-out Siena | Spectral logistic | 1/14 | 0.00 | 0.329 |
| Siena → held-out Siena | Spectral–temporal boosting | 6/14 | 2.95 | 0.518 |
| Siena → held-out Siena | Dense head | 0/14 | 0.00 | 0.556 |
| Siena → held-out Siena | Spiking head | 1/14 | 1.13 | 0.579 |
| Siena → CHB-MIT | Spectral logistic | 0/23 | 0.00 | 0.239 |
| Siena → CHB-MIT | Spectral–temporal boosting | 18/23 | 84.31 | 0.387 |
| Siena → CHB-MIT | Dense head | 17/23 | 48.00 | 0.473 |
| Siena → CHB-MIT | Spiking head | 0/23 | 0.00 | 0.474 |
| CHB-MIT → Siena | Spectral logistic | 5/14 | 1.81 | 0.296 |
| CHB-MIT → Siena | Spectral–temporal boosting | 0/14 | 0.00 | 0.326 |
| CHB-MIT → Siena | Dense head | 3/14 | 0.45 | 0.431 |
| CHB-MIT → Siena | Spiking head | 3/14 | 1.13 | 0.430 |

The operating point did not transfer reliably. Siena-trained boosting detected 18/23 CHB-MIT seizures at 84.31 false alerts per background hour. CHB-MIT-trained spectral logistic detected 5/14 Siena seizures at 1.81 false alerts per hour. The Siena-trained SNN scored 0.474 mean patient AP on CHB-MIT while emitting no alerts. Its source calibration selected the no-alert threshold. Across all primary splits and models, 19 of 48 settings selected that option. This separates a model’s ability to rank seizure windows from its ability to issue usable alerts.

Within CHB-MIT, the SNN detected 6/23 events with 2.34 false alerts per background hour. The patient-bootstrap sensitivity interval was 8.7% to 43.5%. Siena boosting detected 6/14 with 2.95 false alerts per background hour. These are observed comparisons on small cohorts. The feature-matched scalp SNN estimates span 1.53–2.19 nJ per window in the primary runs. The dense head estimates 3.83 nJ. Cost is based on synaptic operations, and the models achieve different event sensitivities and false alert rates. [Scalp summaries](../results/external/summary.csv) · [Saved calibration thresholds](../results/external/operating-points.csv)

### Exploratory training with both datasets

The pooled experiment adds all patients in the other corpus to each within-corpus **fit** fold. It keeps the original target-dataset calibration and test patients, model settings, and threshold-selection rule. The target acquisition domain is represented by other patients at fit time. This experiment followed the initial comparison.

| Fit and test | Detector | Detected | False alerts per background hour | Mean patient window AP |
|---|---|---:|---:|---:|
| Both → CHB-MIT | Spectral logistic | 2/23 | 1.10 | 0.228 |
| Both → CHB-MIT | Spectral–temporal boosting | 6/23 | 3.85 | 0.414 |
| Both → CHB-MIT | Dense head | 7/23 | 2.89 | 0.478 |
| Both → CHB-MIT | Spiking head | 5/23 | 2.06 | 0.492 |
| Both → Siena | Spectral logistic | 2/14 | 0.00 | 0.315 |
| Both → Siena | Spectral–temporal boosting | 4/14 | 1.81 | 0.446 |
| Both → Siena | Dense head | 1/14 | 0.00 | 0.380 |
| Both → Siena | Spiking head | 0/14 | 0.00 | 0.454 |

Adding the other dataset to training moved CHB-MIT dense detection from 3/23 to 7/23 and false alerts from 1.65 to 2.89/h. Siena boosting detected fewer events (6/14 to 4/14) as false alerts declined (2.95 to 1.81/h). The pooled SNN detected 5/23 CHB-MIT seizures and 0/14 Siena seizures. The effects depended on the dataset and detector. [Pooled summaries](../results/external/pooled/summary.csv) · [Pooled patient assignments](../results/external/pooled/patient-splits.csv)

## What the evidence supports

- **Feature engineering remains a strong baseline.** Bonn’s matched comparison supports similar window F1 for these learned heads under the tested feature and training setup. Dense models and boosting deserve a place in any subsequent comparison.
- **Patient identity and data source matter.** Reporting transfer in both directions shows whether the source and target populations can be interchanged under the same protocol. For this benchmark the 20-minute excerpts are centered on known events. Full recordings, diverse seizure phenotypes, long background periods, and seizure-free subjects are important for estimating alarm burden.
- **The arithmetic model is a design estimate.** Plan a device experiment that measures feature extraction, memory, event encoding, neuron state and output processing under matched operating points. Report measured energy and latency with the hardware, supply voltage, clock, batch size and idle baseline. [NeuroBench](https://doi.org/10.1038/s41467-025-56739-4)

## Reproduce the experiments

Use the project's locked Python environment. The scalp EEG extractors require access to public EDF byte ranges and annotation metadata. Source EEG caches and prepared arrays stay under the Git-ignored `data/` directory. Results store patient codes, annotations, model scores and hashes for review.

```sh
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
.venv/bin/python -m src.external_chbmit --workers 8
.venv/bin/python -m src.external_siena
.venv/bin/python -m src.external_benchmark
.venv/bin/python -m src.external_benchmark --pooled
```

Isolated replays reproduced the primary and pooled scalp result tables byte for byte. The primary event and window metrics were also recomputed independently from the saved predictions. [Scalp input and protocol hashes](../results/external/benchmark-settings.json) · [Event and window summary](../results/external/summary.csv) · [Patient-level scores](../results/external/patient-metrics.csv) · [Compressed window predictions](../results/external/window-predictions.csv.gz)

The Bonn head comparison has its own replay command and inference outputs. [Bonn head comparison](../results/bonn-head-comparison/README.md)
