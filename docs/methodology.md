# Research methodology

Source: examiner-revised Master's thesis (148 PDF pages), Chapters 1, 3–5 and Appendix A. Printed page numbers are used below. See [reproducibility notes](reproducibility.md) for the limits of these experiments and this code archive.

## Shared signal preparation

EDF header and annotation parsing creates a metadata index. The final twelve modes were retained after qualitative developmental screening of 37 candidate chains (Figure 4.3, p. 39); this plot-level screening did not establish classifier superiority. Average re-referencing and resampling to 256 Hz are common to the modes. The implementation preserves stored channel order after removing duplicates; it does not match a fixed anatomical channel list. Windowing uses a six-second context (1,536 samples), two-second stride and four-second overlap; any sample-level seizure overlap makes the window positive.

![Developmental screening of preprocessing candidates](../assets/preprocessing-screening.png)

### Processing modes (Table 3.2, p. 19)

| Mode | Operations in addition to shared steps |
|---|---|
| `filter_only` | 0.5–40 Hz MNE zero-phase FIR, Hamming-windowed firwin |
| `wavelet_only` | Three-level db4 wavelet denoising |
| `ica_only` | Picard ICA and ICLabel |
| `filter_notch` | Band-pass and 50 Hz notch |
| `filter_notch_ica` | Band-pass, notch, ICA/ICLabel |
| `filter_notch_ica_wav_norm` | Band-pass, notch, ICA/ICLabel, wavelet, normalisation |
| `filter_notch_adapt_wav_norm` | Band-pass, notch, adaptive filtering, wavelet, normalisation |
| `filter_notch_base_wav` | Band-pass, notch, baseline correction, wavelet |
| `filter_notch_asr_wav_norm` | Band-pass, notch, ASR-like attenuation, wavelet, normalisation |
| `filter_notch_win_wav_norm` | Band-pass, notch, wavelet, normalisation, windowing |
| `filter_notch_wav_fbank_norm` | Band-pass, notch, wavelet, filterbank, normalisation |
| `filter_notch_ica_adapt_asr_wav_base_fbank_norm_win` | Integrated hybrid chain |

ICA uses Picard in extended mode (up to 20 components, seed 97), with ICLabel artefact rejection at probability ≥0.80. The ASR-like operation is a one-second block RMS/MAD amplitude-attenuation heuristic, not standard covariance-based ASR. Adaptive filtering uses an eight-tap LMS line enhancer (delay 2, learning rate 0.001). Full-record normalisation shares later-portion statistics in temporal experiments.

## Classical track

The six feature families are statistical, frequency-domain, wavelet, Hjorth-derived, morphological and largest Lyapunov exponent (LLE); the seventh mode concatenates them. In the supplied script, the statistical and morphology keys are `stat_only` and `morph_only` (the revised thesis flowchart spells these out). `fft_only` actually uses Welch PSD band power and spectral entropy, not raw FFT coefficients. The implemented Hjorth-derived complexity differs from the conventional ratio. LLE uses a fast Rosenstein-style approximation with embedding dimension 6, delay max(1, floor(0.01 × sampling rate)), Theiler exclusion 0.5 seconds and divergence horizon 0.25 seconds.

**LLE is label-assisted in the historical implementation:** all positive windows and a seeded subset of negatives receive computation, with other negatives left at zero; where sample labels exist, segment placement also depends on annotations. Every LLE-dependent result, including combined features, is exploratory and optimistic for unlabelled inference (revised thesis §3.6.1). A label-blind implementation and fresh evaluation are needed for deployment-compatible evidence.

CL-A uses original features; CL-B adds features from signal-augmented training windows; CL-C adds feature-space augmentation. Signal augmentation includes Gaussian noise (0.01 × SD), scale 0.9–1.1, circular shift ±0.25 s, 0.5 s mask and channel dropout probability 0.05. Feature augmentation uses noise and scaling. Seed 42 is documented. The exploratory ABS-style synthesis was excluded following negative results in two cases.

The classical experiment design has two passes: fixed unseen test pair chb03/chb12 with five seeded development runs on the other ten cases; then five non-overlapping test pairs (01/02, 04/05, 06/07, 08/09, 10/11). Within each run, seeded shuffling assigns two of ten non-test cases to validation and eight to training; validation pairs can repeat. Top five processing chains per classifier/pipeline/feature strategy progress to full training, using all ten non-test cases and a threshold derived from the preceding validation runs. The headline 0.968 pertains to the remaining-case rotation, not a pooled 12-case result. Comparing many held-out configurations makes the selected best values exploratory, not an external locked-test estimate.

## Deep-learning track

DL-A uses original and precomputed signal-augmented seizure windows; DL-B omits precomputed signal augmentation. **Both retain online MixUp** (alpha 0.2, probability 0.5). The reduced preprocessing grid, target input shape 22 × 1,536 and three architectures are documented in revised thesis §§3.8–3.9 and Table 4.5. Deep loaders align shape by positional truncation/zero-padding and standardise the entire file before splitting.

| Architecture | Main components |
|---|---|
| CNN–Transformer | Three Conv1d blocks (32/64/128), two four-head Transformer layers, temporal pooling, binary head |
| SE–ResNet–Transformer | Convolutional stem, SE-residual blocks at 64/128 channels, two Transformer layers, temporal pooling |
| 1D U-Net | SE-residual encoder, Transformer bottleneck, transposed-convolution decoder, skip connections, multi-scale head and auxiliary encoder head |

Architecture figures from revised thesis Figures 4.12, 4.13 and 4.15: [CNN–Transformer](../assets/cnn-transformer.png), [SE–ResNet–Transformer](../assets/se-resnet-transformer.png), [1D U-Net](../assets/unet-1d.png).

The seizure-aware earlier/later split uses a boundary between central events for multiple seizures (70/30 fallback), 70/30 then 50/50 for a single event, and 50/50 for no event. Earlier pooled windows use shuffled five-fold KFold (seed 42), not grouped by patient, file or event. No guard interval separates overlapping windows at the later boundary. Both portions can share raw samples or a seizure event. Complete-file normalisation before splitting shares statistics. This is within-patient temporal evaluation, not an independent event or patient test.

Cross-validation uses up to 30 epochs, batch 64, AdamW learning rate 5e-4, weight decay 1e-4, label smoothing 0.05, positive weight capped at 10, cosine annealing and gradient clipping. The thesis describes five-stage offline refinement: main model, challenging-case identification, group specialist, individual specialist, frozen-route aggregation. Earlier validation F1 ≤ 0.60 triggers progression; F1 > 0.60 stops progression. Positive weights, thresholds, smoothing and terminal routes are selected on validation and frozen before later evaluation as described in the revised thesis. Main full training uses 25 epochs and specialists 15. The specialist alternative seizure-balanced partition may evaluate different windows than the main route, and requires labelled calibration; this is not prospective clinical triage.

## Evaluation

Final metrics include seizure-window F1, sensitivity, precision, specificity, accuracy, confusion counts/matrices, non-seizure F1 and macro F1, plus patient-level summaries. The detected-files count means seizure-containing files with at least one true-positive window, not event sensitivity. Event grouping was explored, but final event sensitivity, precision, latency and false alarms/hour were not retained (revised thesis §§3.10.5 and 6.2.4). The common-split experiment in §5.5 controls partition differences but not representations, optimisation or search budgets; its LLE-dependent classical scores remain exploratory.
