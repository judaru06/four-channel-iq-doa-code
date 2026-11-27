# MDPI Data: reproducible scientific code
Public repository containing the scientific Python code supporting the associated MDPI *Data* dataset descriptor. No software license has been assigned to this repository; do not assume permission for reuse or redistribution beyond what applicable law permits.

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
7. Quality: full raw record without DC subtraction/taper; FFT power=|FFT|^2/N^2. Integrate +/-1kHz and 3/5/11 bins around the same native maximum. All noise estimators exclude the SAME +/-1kHz band.
MUSIC plotting scripts require explicit split and RF paths; the 60–120-degree script refuses silent cache reuse. Use fresh output directories.
The quality inventory validator rejects incomplete/old releases; it never silently redefines the final dataset.

## Versions and reference results
Requirements pin the audited environment, including scikit-learn 1.9.1. Historical Coprime/ULA models used 1.7.2; final Nested used 1.9.1.
Cross-version model loading and retraining are not guaranteed bit-identical. No fitted models or historical prediction files are bundled. Reproduction of serialized models requires matching their original environment.
Reference test RMSE Coprime/Nested/ULA: .374195876/.241948187/4.820361816 degrees; validation: 4.429083888/.072661775/4.072939761. These are reference values, not newly reproduced by the packaging tests.
Expected final train/validation/test acquisitions: Coprime 254/55/55, Nested 237/51/51, ULA 172/37/38.
Full-release training and end-to-end regeneration were deliberately not executed.

## Unresolved Table 3 and quality definitions
Noise estimators: N*median, N*median/ln(2), N*mean over the same exterior bins. Integrated tone power includes in-band noise; no noise subtraction is introduced.
The hypothetical ln(2) correction lowers SNR by 1.591745390 dB. It neither establishes Gaussian white noise nor proves use by the authors.
Full-release original medians ULA/Nested/Coprime: 39.429564/38.348312/38.529563 dB; published Table 3: 37.8/36.6/36.9.
After correction, 7/9 published P10/median/P90 values match rounding; Nested median remains +.156566 dB and ULA P10 -.052957 dB.
DC is the complex sample mean; values relative to unit amplitude are not certified ADC dBFS. Spectral power outside narrow bins does not uniquely separate leakage, phase noise, sidebands and additive noise.

## Portability and privacy
Only source, tests, documentation and angle metadata are bundled. No IQ, models, internal reports, dependency caches or acquisition software.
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
