# Operator-supplied quality source

`dataset_quality_original.py` is a byte-identical copy of the received `dataset_quality.py` supplied by the acquisition operator, Oscar. SHA-256: `e459e5b52fe68108b64d54801acb4e6d90132bdc932248dc0b0b8df7e1fa49c4`.

It is retained unchanged, including its historical explanatory comments. One introductory comment suggests a Coprime/Nested folder ambiguity; the actual supplied ARRAY_CONFIGS uses separate DOA_data_Coprime and DOA_data_Nested directories. The executable configuration is authoritative. The inherited relative directory layout is not required by the portable entry point.

Use `python src/dataset_quality.py --help`. That adapter imports this file without calling its main block, then changes only DATA_ROOT, OUTPUT_DIR and the folder entries of ARRAY_CONFIGS. It preserves all scientific functions and constants, including the historical Nested/D7 exclusion rule. It refuses an existing output directory to avoid overwriting results. No duplicate scientific implementation is maintained.

`quality_sha256.json` pins this source and the three supplied result CSVs. It contains only repository-relative paths. Original acquisition-control code is not included. This update changes neither the repository license nor scientific results.
