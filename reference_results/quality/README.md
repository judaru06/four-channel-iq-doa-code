# Verified quality outputs for the revised article

These CSVs are unchanged copies of already verified outputs, bundled for the revised Table 3 and its window sensitivity. No IQ processing was performed during packaging. The SHA-256 manifest is in ../../provenance/quality_sha256.json.

| File | Rows | Purpose |
|---|---:|---|
| metricas_calidad_oscar_3800.csv | 3800 | Individual channel-file quality metrics, 950 complete acquisitions. |
| tabla3_verificada.csv | 3 | Full-precision geometry summaries for the revised Table 3. |
| sensibilidad_snr_actualizada.csv | 15200 | Four window widths (3, 5, 11, 501 bins) for every IQ file. |

## Identification and units

`geometry`/`array_type`, `acquisition_id`, `filename`/`file`, `channel`, `position`, and `timestamp` identify the Mendeley release recordings; `acquisition_id` joins the supplied exact splits. No personal filesystem paths are needed. Dates/times are recorded values, not inferred session boundaries or time zones. `n_samples` is 256000.

`snr_db` is the revised full-band SNR in dB. `freq_offset_hz` is interpolated tone frequency minus 150 kHz. `rx_dc_offset_dbc` is zero-bin/peak-tone power in dB; `rx_dc_offset_dbfs` uses the unit-digital-amplitude full-scale convention. `peak_dbfs` refers to FFT peak power, not integrated tone power. `tx_carrier_leakage_dbc` and `tx_image_rejection_db` use local seven-bin maxima: leakage/tone and tone/image power ratios respectively. These labels do not establish a unique physical origin.

`parseval_relative_error` is dimensionless. `tone_peak_bin` indexes the shifted FFT. `noise_bins` is 255488. `noise_bin_normalized`, `tone_raw_power`, `tone_corrected_power`, and `noise_fullband` use |FFT|²/N² digital mean-square normalization, not calibrated W or dBm.

For sensitivity rows, `bins` is the signal-window size and `n_noise_bins` is the unchanged noise-bin count. `noise_bin_mean_estimate` is the normalized median/ln(2) estimate. `power_raw` is integrated gross tone-window power; `power_noise_subtracted` is the net corrected power; **`power_subtracted` is the estimated noise removed**, equal to bins*noise_bin_mean_estimate. `positive_corrected` reports whether corrected power is positive. Fractions (`raw_fraction_vs501`, `corrected_fraction_vs501`) are dimensionless, with matching definitions in numerator and denominator. `delta_corrected_db` is 10log10 of the corrected fraction. All 501-bin powers match the per-IQ CSV exactly.

The summary `drift_hz_per_s` field is retained to preserve the original CSV: interpret it as a pooled linear slope, not within-session drift. DC min/max fields are the range of four channel medians. Inter-channel spread is the median of the within-acquisition max−min peak power. SNR P10/P90 pool channel files. Missing DC affects 68 Coprime files/17 acquisitions, leaving 1388 valid DC records; no corresponding files are dropped from other metrics. Blank DC fields mean unavailable, not zero.

No phase correction was applied retrospectively to the published IQ. Original RF/MUSIC results and split assignments are unchanged. See the main README for the definitive equations and calibration limitations.
