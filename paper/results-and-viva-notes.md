# Results and viva notes

## Results to explain in the thesis

- The CNN averaged 0.7816 F1 and 0.9123 accuracy. The validation-selected delta SNN at five steps averaged 0.3713 F1 and 0.7963 accuracy across the same three seeds. The 0.4103 mean paired F1 deficit exceeds the proposed 0.03 tolerance by a wide margin.
- The selected SNN's seed 29 detected zero seizures on validation and test. Strict improvement in validation F1 kept the first checkpoint when every epoch tied at zero. The resulting seed-to-seed variability is material.
- In the intracranial C–E slice, the CNN achieved 0.8244 mean F1, the band-power SVM achieved 0.8116, and the selected SNN averaged 0.3961. The slice evaluates the same fitted models and holds the positive windows fixed while restricting the negative class.
- The CNN counted 33,384 dense MACs per full-set window. The selected SNN averaged 6,937.5 effective ACs per window. Applying the stated arithmetic costs yields 153.57 nJ and 6.24 nJ, respectively, a 24.6-fold ratio. These values cover modeled synaptic arithmetic at 45 nm. Encoding, membrane dynamics, pooling, bias, data movement and system overhead are outside the proxy.
- Rate encoding creates additional Bernoulli trials as T grows. Delta encoding reallocates the same input events to more steps, while the internal spike pattern and cost can change. The six configurations show substantial variability and a performance–cost trade-off. Test ablations are descriptive and the reference SNN was selected on validation data.
- The 95% percentile interval for the paired F1 difference is −0.4864 to −0.3167 from 2,000 stratified recording-file resamples, conditional on the three trained seeds. Patient identities are unavailable in the archive, so the split and bootstrap support recording-file-level interpretation.
- The held-out data came from a single curated benchmark. A–B are scalp recordings and C–E are intracranial. Deployment requires a separate patient-disjoint, continuous-EEG validation and direct hardware energy measurement.

Evidence is in [test-summary.csv](../results/test-summary.csv), [test-energy-by-layer.csv](../results/test-energy-by-layer.csv), [paired-f1.csv](../results/paired-f1.csv), and [paired-f1-recording-bootstrap.csv](../results/paired-f1-recording-bootstrap.csv).

## First-draft checklist

Outline the abstract after the other sections and report the performance–energy trade-off. Use the literature notes to group prior work into seizure models, spike encoding, and operation accounting. In Methods, explain the recording-file split, the label definition, the 174-sample windows, the class weights, and the checkpoint-selection rule. In Results, include the full and intracranial slices, the paired comparison and encoder sweep. Discuss the failed seed and the limits of the energy estimate. Check each numeric claim against the saved CSVs and each citation against the linked primary source. The seven-day guide assigns first-draft authorship to the student.

## Viva rehearsal topics

1. Model the difference between seizure-window detection and preictal prediction.
2. Derive the duration of a 174-sample window at 173.61 Hz.
3. Trace how a recording enters exactly one data split.
4. Explain how unidentified patients can still appear across file-level splits.
5. Compare training-set class weighting with the held-out majority-class reference.
6. Explain why seizure F1, sensitivity and accuracy diverge on this benchmark.
7. Derive the leak, threshold and reset roles in an LIF neuron.
8. Explain how the fast-sigmoid derivative is used during backpropagation.
9. Trace the tensor shape through the two convolutions, pooling and classifier.
10. Derive rate-encoding spike probability from a signed z-score.
11. Explain how delta encoding assigns events to steps and how that affects the T sweep.
12. Explain the effect of an equal output spike count and a zero-F1 validation tie.
13. Count the MACs in one convolution and the ACs driven by one signed input event.
14. Explain why the 24.6-fold arithmetic ratio cannot establish device energy savings.
15. Interpret the clustered interval and describe how you would test generalization on patient-disjoint continuous EEG.
