# MDPI Data: reproducible scientific code
Public repository containing the scientific Python code supporting the associated MDPI *Data* dataset descriptor.

## Inputs
Use only the final waveform release associated with [dataset DOI 10.17632/xsr5g87hnj.1](https://doi.org/10.17632/xsr5g87hnj.1). Verify the downloaded dataset against the final inventory before processing. IQ files are not bundled.
Coprime: 364 acquisitions / 1456 IQ / 17 angles; Nested: 339 / 1356 / 16; ULA: 247 / 988 / 27.
Each acquisition contains ch0–ch3, each with 256000 complex64 samples at 1.024 MS/s.
Place the three DOA_data_*/IQ_samps directories in an external DATA directory. Start with the final inventory auditor and stop on any failure. It does not remove files.
The supplied angle mapping describes transmitter directions. Receiver coordinates are nominal wavelength units: ULA [0,.5,1,1.5], Coprime [0,1,1.5,2], Nested [0,.5,1,2.5]; no independent metrology/calibration records are included.

## Installation and basic tests
Python 3.12 is the recommended environment and was used for validation.
~~~text
python -m venv .venv
~~~
Activate that environment using your operating system's activation command, then:
~~~text
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
~~~
The validated source distribution passed a clean Python 3.12 installation and six basic tests. The public distribution contains those scientific scripts and tests; no library is loaded from internal audit folders.

## Workflow and numerical conventions
See examples/commands.md for commands with explicit input roots.
1. Audit 950 complete acquisitions; generate a relative-path IQ inventory.
2. Subtract each channel's full-record complex mean, segment into 102 non-overlapping blocks of 2500; discard the 1000-sample tail; compute R=XX^H/2500.
3. Group by acquisition and stratify by physical angle: seed 42, 70/15/15 partitions.
4. Features in 4_train_rf_regression.py: normalize correlations, choose the largest-magnitude off-diagonal pair, rotate by its phase, concatenate six real/six imaginary entries (float32). No learned global preprocessing.
5. RF: 250 trees, depth 10, min_samples_leaf=1, random_state=42; no extra phase correction. Nested uses n_jobs=1; other geometries use -1.
6. MUSIC: exp(-j 2 pi p cos(theta)), one source, 20–160 degrees in .25-degree steps, trace-scaled 1e-6 loading, denominator floor 1e-12. Four physical channels, not a virtual coarray.
7. Revised Table 3 quality: use `src/dataset_quality.py`, the portable entry point for the unchanged operator-supplied implementation. Definitions and saved full-release outputs are described below. The earlier `quality_iq.py`, `quality_spectral.py` and `snr_original.py` remain historical diagnostic tools.
MUSIC plotting scripts require explicit split and RF paths; the 60–120-degree script refuses silent cache reuse. Use fresh output directories.
The quality inventory validator rejects incomplete/old releases; it never silently redefines the final dataset.

## Versions and reference results
Requirements pin the audited environment, including scikit-learn 1.9.1. Historical Coprime/ULA models used 1.7.2; final Nested used 1.9.1.
Cross-version model loading and retraining are not guaranteed bit-identical. No fitted models or historical prediction files are bundled. Reproduction of serialized models requires matching their original environment.
The recent quality-update checks ran in an existing environment with scikit-learn 1.7.2, not a fresh installation of the pinned 1.9.1 requirements. The adopted quality implementation and its adapter do not import scikit-learn; their saved-CSV checks use NumPy, pandas and matplotlib. Passing these checks does not validate RF training, model loading or split equivalence across scikit-learn versions. The published requirements remain unchanged; see docs/QUALITY_UPDATE.md for the exact verification scope.
Reference test RMSE Coprime/Nested/ULA: .374195876/.241948187/4.820361816 degrees; validation: 4.429083888/.072661775/4.072939761. These are reference values, not newly reproduced by the packaging tests.
Expected final train/validation/test acquisitions: Coprime 254/55/55, Nested 237/51/51, ULA 172/37/38.
Full-release training and end-to-end regeneration were deliberately not executed.

## Revised Table 3 and definitive quality methodology
The acquisition operator approved updating Table 3 using `dataset_quality.py`. The earlier discrepancy discussion is superseded by this documented methodological update; historical results are not substituted for the revised values. See [quality data and column definitions](reference_results/quality/README.md). The three bundled CSVs are unchanged copies of verified outputs, not results newly computed during packaging.

For N=256000 and fs=1.024 MS/s, the full-record rectangular FFT has 4 Hz spacing. No mean subtraction or taper is applied in this quality calculation. Let Q[k]=|FFT(x)[k]|². The peak is searched within 150 kHz ±2 kHz. The signal window W includes k0−250 through k0+250 (501 bins). The noise set B excludes W and 11 bins around DC, leaving 255488 bins.

```text
qhat = median(Q[B]) / ln(2)
P_tone = (sum(Q[W]) - 501*qhat) / N**2
P_noise = N*qhat / N**2
SNR_dB = 10*log10(P_tone / P_noise)
```

The extreme signal-bin centers span 2000 Hz; 501 bin cells span 2004 Hz. The integration includes the tone skirt operationally and subtracts its estimated noise contribution; it is not a measured main-lobe boundary. The ln(2) factor is present in the adopted code. Its exponential-noise rationale does not demonstrate that the measured noise is Gaussian. Powers are digital mean-square quantities, not calibrated watts or dBm. The saved 3/5/11-bin sensitivity uses the same noise estimate and exclusions, subtracting K*qhat for each window. Three bins are not assumed to equal the physical main lobe.

| Revised summary | ULA | Nested | Coprime |
|---|---:|---:|---:|
| IQ files | 988 | 1356 | 1456 |
| SNR median [P10, P90], dB | 37.8 [32.1, 41.2] | 36.8 [27.0, 40.5] | 36.9 [31.8, 40.8] |
| Frequency offset median, Hz | −408 | −420 | −296 |
| Pooled frequency slope, Hz/s | −0.053 | +0.060 | −0.277 |
| Median inter-channel peak-power spread, dB | 7.6 | 12.4 | 8.6 |

Frequency offset is relative to 150 kHz and uses three-bin parabolic interpolation of linear spectral power. Slopes are ordinary least-squares fits against recorded timestamps pooled within each geometry: they are not within-session drift, warm-up estimates or evidence of independently logged sessions. The spread is max−min of channel peak_dbfs per acquisition, then median over acquisitions.

DC uses the zero-frequency FFT bin. dBc is relative to the tone **peak**, not integrated tone power. dBFS uses unit digital amplitude as full scale and is not an independent ADC calibration. Table 3 DC ranges are ranges of channel-wise medians. Both DC fields are unavailable (NaN) for 68 Coprime files (17 complete acquisitions) where the carrier-leakage search overlaps DC. There are 1388 valid Coprime DC values; all 1456 files remain in the other quality metrics. ULA and Nested have 988 and 1356 valid DC values, respectively. No acquisitions were removed for this update.

The 1.024 MS/s rate describes the stored IQ. The documented 60 dB receiver setting has no independent effective-gain execution log. The supplied acquisition application does not directly establish the stored sample-rate setting.

## Phase-correction provenance and limitations
The acquisition operator, Oscar, confirmed that the supplied original `App_v4.py` implementation with the positive phase sign was used during the experimental campaign. This operator confirmation is documented for Reviewer 1, Comment 3. It estimates `+np.angle(np.vdot(ref, x1))` and applies `exp(+1j*phase_diff)`, with a conditional pi adjustment. With NumPy's conjugating inner product, cancellation requires `phase_diff = -np.angle(np.vdot(ref, x1))` for that application convention.

The historical implementation is confirmed by the operator's account; no independent records of the correction coefficients applied to each acquisition are available. The sign error may contribute to the experimental MUSIC discrepancies, but the available evidence does not establish it as their sole or principal cause or quantify its contribution. Synthetic consistency of the negative-sign expression does not verify physical calibration or recover the historical coefficients. A negative-sign reconstruction is not a recovered historical acquisition file. The published IQ were **not retrospectively modified**, and neither covariance data nor RF/MUSIC metrics or results were regenerated for this repository update. Acquisition-control software is not included or executed here.

## Historical quality diagnostics
`src/quality_iq.py`, `src/quality_spectral.py` and `src/snr_original.py` are preserved byte-for-byte for historical diagnostics. They use earlier SNR/DC conventions: integrated signal power without the revised noise subtraction, alternative noise estimators, and/or complex-mean DC. Their outputs must not be labeled as the revised Table 3. See [historical workflow notes](docs/HISTORICAL_QUALITY.md). The RF, MUSIC and partition scripts are unchanged.

## Portability and privacy
Source, tests, documentation, metadata, exact splits and the verified quality CSVs are bundled. No IQ, covariance arrays, models, internal review reports, dependency caches or acquisition-control software are included.
Keep processed/, splits/ and outputs/ beneath DATA so generated covariance paths stay relative. Avoid reusing historical outputs.
Some runtime provenance reports record user-supplied absolute paths; sanitize those generated reports before sharing. They are not bundled.
No physical phase-correction coefficients or S parameters are inferred.


## Exact acquisition assignments and citation
Use splits/final_assignments.csv for the exact acquisition partitions used in the reported experiments; see splits/README.md. Do not regenerate random assignments when exact reproduction is intended.
The repository includes a `CITATION.cff` file for software citation. Verify that GitHub’s “Cite this repository” entry displays the intended software authors. The dataset DOI above is not a software DOI; no DOI has been assigned to this code.

## Repository and publication status
Public repository: https://github.com/judaru06/four-channel-iq-doa-code
The source code and documentation are publicly available. The raw IQ waveforms are distributed separately through the dataset DOI listed above; fitted models and original acquisition-control software are not included. The `examples/publish_git.md` document records repository publication commands and is not needed to execute the scientific workflow.

## License

The source code in this repository is released under the MIT License. See the LICENSE file for details.

The associated experimental dataset is distributed under its separately stated license. The software license does not override the dataset license.
