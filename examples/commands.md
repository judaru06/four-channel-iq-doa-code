# Execution examples
Run from this code distribution directory. DATA is a user-chosen directory containing only the final three DOA_data_*/IQ_samps folders. Quote paths with spaces.
First copy the small supplied metadata/angle_mapping.csv into DATA/metadata/ (not IQ). Alternatively pass its absolute path to --angle-mapping.
Use new output directories; stop if the initial audit fails.
~~~text
python src/1_audit_iq_dataset.py --data-root DATA --angles metadata/angle_mapping.csv --output-dir DATA/audit
python src/2_generate_covariance.py --root DATA --angle-mapping metadata/angle_mapping.csv --window-length 2500 --hop-length 2500 --mean-mode take
# Exact article reproduction: materialize the supplied acquisition assignments as described in splits/README.md.
# Optional NEW partition experiment only (not exact release assignments):
# python src/3_create_group_splits.py --root DATA --processed-root processed --output-root splits --random-seed 42
python src/4_train_rf_regression.py --root DATA --splits-root splits --output-root outputs/rf_regression --feature-mode corr_phase_auto
python src/5_evaluate_rf_regression.py --root DATA --results-root outputs/rf_regression --output-dir outputs/evaluation
python src/6_plot_rfreg_music_60_120.py --root DATA --splits-root DATA/splits --rf-root DATA/outputs/rf_regression --output-dir DATA/outputs/music
python src/7_plot_rfreg_music_three_angles.py --root DATA --splits-root DATA/splits --rf-root DATA/outputs/rf_regression --output-dir DATA/outputs/music_three
python src/dataset_quality.py --data-root DATA --output-dir DATA/outputs/quality_revised
# Historical diagnostics only; these do not reproduce revised Table 3:
# python src/quality_iq.py --root DATA --inventory DATA/audit/file_inventory.csv --out DATA/outputs/quality_historical
# python src/quality_spectral.py --data-root DATA --inventory DATA/audit/file_inventory.csv --output-dir DATA/outputs/spectral_historical
~~~
The covariance, split, RF and evaluator scripts resolve their relative directory arguments against DATA. MUSIC and quality explicit paths above are relative to the current working directory.
Historical spectral script only — inventory check: append --check-only. Full spectral processing writes metrics_iq.csv, windows_noise.csv, iq_integrity.csv, median_metrics.csv and snr_summary.csv.
Basic tests only (small synthetic inputs, no RF fitting):
~~~text
python -m unittest discover -s tests -v
~~~
Full pipeline commands were not executed during packaging.


The revised quality entry point accepts paths relative to the current working directory and resolves its preserved source relative to its own file. Run the inventory audit first. Choose an output directory that does not exist. Its report and plots use the unchanged operator implementation. Generated descriptors can include user-supplied paths; review them before sharing. `--help` does not read any IQ files.
