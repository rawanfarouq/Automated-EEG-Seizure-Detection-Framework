# Thesis-reported results

Source: examiner-revised Master's thesis, Tables 5.1 (printed p. 91, PDF p. 106), 5.2 (printed p. 94, PDF p. 109), 5.3 (printed p. 95, PDF p. 110) and 5.7 (printed p. 98, PDF p. 113). All metrics are reported observations, not newly reproduced results.

- `held_out_patient_results.csv`: selected classical results from Table 5.1. The 10-case rotation RF F1 0.968 is not a pooled 12-case score. Detected-files counts refer to seizure-containing files with at least one true-positive window, not event sensitivity.
- `classical_selected_configurations.csv`: all 18 selected classifier/pipeline/pass rows from Table 5.2. Blank file counts indicate no value reported. Two processing labels are retained in the abbreviated form printed in Table 5.2 (`f.n._ica_adapt...`).
- `matched_temporal_results.csv`: the seven selected common-split rows in Table 5.7. The two RF configurations tie at 0.974, and 1D U-Net and CNN–Transformer tie at 0.846 to three decimal places.

**Interpretation:** all classical rows in these tables are LLE-dependent, with label-assisted feature construction. They are exploratory and optimistic for unlabelled deployment despite patient-independent classifier fitting in the held-out experiments. The common-split comparison does not equalise representation, optimisation, configuration-search budgets or model capacities. Deep temporal results have overlapping-window and shared-normalisation limitations; they are not independent patient/event benchmarks. No final event sensitivity, event precision, latency or false alarms/hour are available. See [reproducibility](../docs/reproducibility.md).
