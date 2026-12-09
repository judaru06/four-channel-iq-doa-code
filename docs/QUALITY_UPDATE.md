# Revised quality-methodology update

The revised Table 3 uses the operator-approved dataset_quality.py implementation. The exact supplied source and three verified result tables are preserved by SHA-256. The portable adapter changes only input/output locations; no scientific function is duplicated or rewritten. The earlier quality scripts remain available as historical diagnostics.

## Verification performed

Ten checks passed from a separate temporary copy of this repository: the five new saved-quality tests plus the five existing checks for CLI help, covariance/features, grouped splits, three-geometry synthetic MUSIC, and invalid-inventory rejection. The existing spectral synthetic test was not run, to avoid new FFT calculations. No IQ file was read, no model was trained, and no recorded covariance or prediction was changed.

Checks establish 3800 unique channel records, 950 complete acquisitions, exact correspondence with the supplied split IDs, 15200 unique window records, and 68 unavailable DC values per DC field in Coprime (17 acquisitions). The saved 501-bin powers agree exactly across the two individual-output CSVs. Applying the original aggregation function to the saved metrics reproduces the Table 3 CSV within an absolute tolerance of 1e-10; this is a saved-table verification, not waveform reprocessing. Portability checks preserve all non-path configuration values and invoke help without external project folders.

Validation used Python 3.12.14, NumPy 2.3.5, pandas 3.0.1, matplotlib 3.11.2 and scikit-learn 1.7.2 from an existing environment. This was not a new clean installation of requirements.txt (which retains scikit-learn 1.9.1). No trained-model equivalence across these versions is claimed. UTF-8 was propagated to subprocesses on Windows, and the Matplotlib cache was placed in a temporary directory; no scientific-code edits were needed for these environment settings.

Saved-quality checks only, without FFT or fitting:

```text
python -m unittest discover -s tests -p test_release_quality.py -v
```

The previously published scripts, exact splits, requirements, license and citation file are unchanged. The operator confirmed that the original positive-sign phase implementation was used during the experimental campaign. This is operator testimony, not an independent per-acquisition coefficient log. Such coefficient records are unavailable. The sign error may contribute to experimental MUSIC errors, but it is not established as their sole or principal cause. Published IQ were not retrospectively corrected. New CSVs contain scientific IDs and relative filenames, not personal source paths. No IQ, models, caches, private correspondence or internal reviewer reports are part of this update.


## Operator clarification and dependency review — 9 December 2026

The operator's confirmation of campaign use supersedes the earlier statement that the historical sign was unconfirmed. The README now records the confirmed original positive-sign implementation for Reviewer 1, Comment 3, while retaining the absence of independent applied-coefficient records and the limits on causal attribution. No historical code, IQ, covariance matrix, quality table, prediction or split was changed.

requirements.txt retains scikit-learn 1.9.1. The recent checks used the existing 1.7.2 environment associated with the Coprime reproduction; the previously documented final Nested environment used 1.9.1. No dependency change is warranted by this documentation correction. The adopted dataset-quality source and portable adapter have no scikit-learn dependency. Their saved-data integrity and aggregation checks do not establish that RF training, serialization or partition generation is equivalent across versions. A fresh validation of the full pinned environment was not performed for this correction, and no trained-model reproduction is claimed.
