# Historical quality diagnostics

The following existing scripts are retained without edits:

| Script | Role |
|---|---|
| src/snr_original.py | Earlier SNR estimator used by the historical quality workflow. |
| src/quality_iq.py | Earlier per-IQ SNR/frequency metrics and complex-mean DC diagnostics. |
| src/quality_spectral.py | Earlier window/noise-estimator sensitivity and Parseval diagnostics. |

They are not the revised Table 3 source. The operator-approved workflow uses src/dataset_quality.py and the frozen implementation in provenance/dataset_quality_original.py. Historical comparisons must identify their definitions explicitly; differences in DC reference or noise estimation are not changes in the recorded signals. The historical synthetic tests remain available. No previous scientific script, model, split or recorded IQ was replaced by this update.
