# Exact final acquisition assignments
These are the authoritative final release assignments, not newly generated splits.
Each acquisition has 102 covariance segments (indices 0–101); all belong to its stated split.
Coprime 254/55/55, Nested 237/51/51, ULA 172/37/38 acquisitions in train/validation/test.
Only scientific IDs, geometry, position labels, angles and segment counts are included; no IQ or local paths.
final_assignments.csv contains all 950 acquisitions; per-geometry files contain the same assignments.
To reproduce the exact partitions after generating covariances: join each index_segments.csv to the corresponding assignments by acquisition_id with many-to-one validation; require identical acquisition sets, matching angles, and exactly segments 0–101; export the original index columns plus split into train.csv, validation.csv and test.csv.
Do not randomly split again when reproducing the published partitions. Keep this directory separate from the generated DATA/splits output. The general splitting script remains available for new experiments.
