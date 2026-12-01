# Challenging-patient analysis and specialist refinement

The examiner-revised thesis is the authority for interpretation: Sections 3.10.4, 4.7.13–14, 5.4 and 5.7, and Appendix E.2–E.4. [Read the full thesis](https://drive.google.com/file/d/1z7PXx4vxOxxD242a45IicDrXkjJJFR9u/view?usp=sharing).

## Motivation and diagnostic evidence

The developmental MIL-CNN and focal-loss CNN yielded F1 scores of 0.45 and 0.25 respectively under their own development protocols. These are not directly comparable final benchmarks. `chb12` was a challenging case in these early experiments. The retained spectral investigations are descriptive, not evidence of a universal seizure signature or a causal explanation for poor performance.

![Spectral deviation](../assets/spectral-deviation.png)

*Revised Figure E.1, p. 125. Red denotes seizure-window deviation and blue denotes non-seizure-window deviation from the file mean. The lower panels are partially cropped in the source image; the image is retained as supplied.*

![Spectral difference and correlation](../assets/spectral-difference-correlation.png)

*Revised Figure E.2, p. 125. Four illustrative spectral-difference vectors and their correlation matrix.*

![Cross-patient spectra](../assets/cross-patient-spectra.png)

*Revised Figure E.3, p. 126. Seizure and background spectra across four illustrative cases.*

## Additional developmental illustrations

The two following plots are from the earlier thesis (Figures I.4 and I.5, printed p. 198), included only as archived illustrations. They are not final experimental evidence; the revised thesis's cautious interpretation supersedes the earlier narrative.

![High-contrast chb03_04 example](../assets/development-chb03.png)

*An illustrative high-contrast recording, chb03_04.*

![Spectrally challenging chb12_27 example](../assets/development-chb12.png)

*An illustrative spectrally challenging recording, chb12_27. These two recordings cannot establish why an individual patient or model performed poorly.*

## Final validation-selected workflow

The five-stage offline workflow uses the earlier validation F1 ≤ 0.60 rule to trigger group or individual specialist refinement. The terminal route, positive-class weight and post-processing settings are frozen before later-portion scoring. The main and specialist routes may use different temporal partitions; their reported values are not head-to-head measurements on identical windows.

![CNN Transformer patient-level results](../assets/cnn-patient-results.png)

*Revised Figure E.4, p. 127. CNN–Transformer patient-level full-training summary (DL-A, filter_notch_ica).*

### Selected final patient-level F1 and route

| Case | 1D U-Net | CNN–Transformer | SE–ResNet–Transformer |
|---|---|---|---|
| chb01 | 0.955 (main) | 0.857 (main) | 0.905 (main) |
| chb02 | 0.733 (individual) | 0.764 (individual) | 0.943 (group) |
| chb03 | 0.894 (main) | 0.850 (main) | 0.978 (main) |
| chb04 | 0.634 (group) | 0.905 (individual) | 0.679 (main) |
| chb05 | 0.978 (main) | 0.930 (main) | 0.982 (main) |
| chb06 | 0.880 (individual) | 0.571 (individual) | 0.646 (main) |
| chb07 | 0.798 (main) | 0.865 (main) | 0.899 (main) |
| chb08 | 0.719 (main) | 0.681 (group) | 0.723 (group) |
| chb09 | 0.991 (main) | 0.925 (main) | 0.935 (main) |
| chb10 | 0.961 (main) | 0.961 (main) | 0.946 (main) |
| chb11 | 0.946 (main) | 0.941 (main) | 0.941 (main) |
| chb12 | 0.834 (main) | 0.838 (group) | 0.715 (main) |
| Combined | 0.846 | 0.846 | 0.823 |

Source: revised thesis Tables 5.4–5.6 (pp. 96–97), transcribed as reported; combined scores are pooled confusion-count metrics, not averages of patient F1. All three selected configurations use DL-A. These are within-patient temporal results, not unseen-patient or clinical results. No new training or independent reproduction was conducted.

For partition, overlap, standardisation and routing limitations, see [reproducibility notes](reproducibility.md).
