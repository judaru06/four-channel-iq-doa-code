#!/usr/bin/env python3
"""
Train and evaluate one Random Forest regressor per array geometry.

This script uses the grouped partitions previously generated in:

    splits/<GEOMETRY>/train.csv
    splits/<GEOMETRY>/validation.csv
    splits/<GEOMETRY>/test.csv

It does not rebalance the data and does not create new partitions. All
covariance matrices derived from the same IQ acquisition therefore remain in
the partition assigned by 3_create_group_splits.py.

Expected project structure
--------------------------
project_root/
├── processed/
├── splits/
│   ├── COPRIME/
│   ├── NESTED/
│   └── ULA/
└── src/
    └── 4_train_rf_regression.py

Default output structure
------------------------
project_root/
└── outputs/
    └── rf_regression/
        ├── COPRIME/
        ├── NESTED/
        └── ULA/

Examples
--------
Train the three independent models:

    python src/4_train_rf_regression.py

Train only ULA:

    python src/4_train_rf_regression.py --geometry ULA

Regenerate existing outputs:

    python src/4_train_rf_regression.py --overwrite
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from hashlib import sha1
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


GEOMETRIES = ("COPRIME", "NESTED", "ULA")
SPLITS = ("train", "validation", "test")

REQUIRED_COLUMNS = {
    "geometry",
    "label",
    "angle_deg",
    "timestamp",
    "acquisition_id",
    "segment_index",
    "filepath",
}

PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train one Random Forest DoA regressor per array geometry using "
            "predefined acquisition-grouped partitions."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Project root. Default: current directory.",
    )
    parser.add_argument(
        "--geometry",
        type=str.upper,
        choices=["ALL", *GEOMETRIES],
        default="ALL",
        help="Geometry to process. Default: ALL.",
    )
    parser.add_argument(
        "--splits-root",
        type=Path,
        default=None,
        help="Split directory. Default: <root>/splits.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Output directory. Default: <root>/outputs/rf_regression.",
    )
    parser.add_argument(
        "--feature-mode",
        choices=[
            "corr_phase_auto",
            "corr_phase_fixed",
            "corr_phase_adjmean",
            "raw_upper",
        ],
        default="corr_phase_auto",
        help="Covariance feature representation. Default: corr_phase_auto.",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=250,
        help="Number of trees. Default: 250.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=10,
        help="Maximum tree depth. Default: 10.",
    )
    parser.add_argument(
        "--min-samples-leaf",
        type=int,
        default=1,
        help="Minimum samples per leaf. Default: 1.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed. Default: 42.",
    )
    parser.add_argument(
        "--phi-ref-deg",
        type=float,
        default=None,
        help=(
            "Optional global phase correction in degrees applied before "
            "phase anchoring. Default: disabled."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing outputs for the selected geometries.",
    )
    return parser.parse_args()


def resolve_path(root: Path, value: Path | None, default: Path) -> Path:
    selected = default if value is None else value.expanduser()
    if not selected.is_absolute():
        selected = root / selected
    return selected.resolve()


def selected_geometries(name: str) -> list[str]:
    return list(GEOMETRIES) if name == "ALL" else [name]


def validate_hyperparameters(args: argparse.Namespace) -> None:
    if args.n_estimators <= 0:
        raise ValueError("--n-estimators must be greater than zero.")
    if args.max_depth <= 0:
        raise ValueError("--max-depth must be greater than zero.")
    if args.min_samples_leaf <= 0:
        raise ValueError("--min-samples-leaf must be greater than zero.")


def load_split_csv(
    path: Path,
    expected_geometry: str,
    expected_split: str,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")

    frame = pd.read_csv(path)
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    if frame.empty:
        raise ValueError(f"Split file is empty: {path}")

    frame = frame.copy()
    frame["geometry"] = frame["geometry"].astype(str).str.upper()
    frame["label"] = frame["label"].astype(str).str.upper()
    frame["angle_deg"] = pd.to_numeric(frame["angle_deg"], errors="raise")
    frame["segment_index"] = pd.to_numeric(
        frame["segment_index"], errors="raise"
    ).astype(int)
    frame["acquisition_id"] = frame["acquisition_id"].astype(str)
    frame["timestamp"] = frame["timestamp"].astype(str)
    frame["filepath"] = frame["filepath"].astype(str)

    geometries = set(frame["geometry"].unique())
    if geometries != {expected_geometry}:
        raise ValueError(
            f"{path} contains geometries {sorted(geometries)}, "
            f"expected only {expected_geometry}."
        )

    if "split" in frame.columns:
        values = set(frame["split"].astype(str).str.lower().unique())
        if values != {expected_split}:
            raise ValueError(
                f"{path} contains split values {sorted(values)}, "
                f"expected only '{expected_split}'."
            )

    if frame["filepath"].duplicated().any():
        examples = frame.loc[
            frame["filepath"].duplicated(keep=False), "filepath"
        ].head(10)
        raise ValueError(
            f"Duplicate covariance paths found in {path}: "
            + ", ".join(examples.tolist())
        )

    return frame.reset_index(drop=True)


def verify_split_integrity(split_frames: dict[str, pd.DataFrame]) -> None:
    acquisition_sets = {
        name: set(frame["acquisition_id"].unique())
        for name, frame in split_frames.items()
    }

    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1 :]:
            overlap = acquisition_sets[left] & acquisition_sets[right]
            if overlap:
                raise RuntimeError(
                    f"Acquisition leakage between {left} and {right}: "
                    f"{sorted(overlap)[:10]}"
                )

    filepath_sets = {
        name: set(frame["filepath"].tolist())
        for name, frame in split_frames.items()
    }

    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1 :]:
            overlap = filepath_sets[left] & filepath_sets[right]
            if overlap:
                raise RuntimeError(
                    f"Covariance-file leakage between {left} and {right}: "
                    f"{sorted(overlap)[:10]}"
                )


def resolve_covariance_path(project_root: Path, stored_path: str) -> Path:
    path = Path(stored_path)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def normalized_correlation(
    covariance: np.ndarray,
    phi_ref_deg: float | None,
) -> np.ndarray:
    covariance = np.asarray(covariance, dtype=np.complex128)
    power = np.real(np.diag(covariance)).astype(np.float64)

    if not np.isfinite(power).all():
        raise ValueError("Non-finite covariance diagonal.")

    power = np.maximum(power, 1e-12)
    correlation = covariance / np.sqrt(np.outer(power, power))

    if phi_ref_deg is not None:
        correlation = correlation * np.exp(
            -1j * np.deg2rad(phi_ref_deg)
        )

    return correlation


def features_corr_phase_auto(
    covariance: np.ndarray,
    phi_ref_deg: float | None,
) -> np.ndarray:
    correlation = normalized_correlation(covariance, phi_ref_deg)
    magnitudes = np.array(
        [abs(correlation[i, j]) for i, j in PAIRS],
        dtype=np.float64,
    )
    i_ref, j_ref = PAIRS[int(np.argmax(magnitudes))]
    reference_phase = np.angle(correlation[i_ref, j_ref])
    aligned = correlation * np.exp(-1j * reference_phase)
    upper = aligned[np.triu_indices(4, k=1)]
    return np.hstack([upper.real, upper.imag]).astype(np.float32)


def features_corr_phase_fixed(
    covariance: np.ndarray,
    phi_ref_deg: float | None,
) -> np.ndarray:
    correlation = normalized_correlation(covariance, phi_ref_deg)
    reference_phase = np.angle(correlation[0, 1])
    aligned = correlation * np.exp(-1j * reference_phase)
    upper = aligned[np.triu_indices(4, k=1)]
    return np.hstack([upper.real, upper.imag]).astype(np.float32)


def features_corr_phase_adjmean(
    covariance: np.ndarray,
    phi_ref_deg: float | None,
) -> np.ndarray:
    correlation = normalized_correlation(covariance, phi_ref_deg)
    phases = np.array(
        [
            np.angle(correlation[0, 1]),
            np.angle(correlation[1, 2]),
            np.angle(correlation[2, 3]),
        ],
        dtype=np.float64,
    )
    reference_phase = np.arctan2(
        np.sin(phases).sum(),
        np.cos(phases).sum(),
    )
    aligned = correlation * np.exp(-1j * reference_phase)
    upper = aligned[np.triu_indices(4, k=1)]
    return np.hstack([upper.real, upper.imag]).astype(np.float32)


def features_raw_upper(covariance: np.ndarray) -> np.ndarray:
    covariance = np.asarray(covariance)
    diagonal_real = np.real(np.diag(covariance))
    upper = covariance[np.triu_indices(4, k=1)]
    return np.hstack(
        [diagonal_real, upper.real, upper.imag]
    ).astype(np.float32)


def extract_features(
    covariance: np.ndarray,
    feature_mode: str,
    phi_ref_deg: float | None,
) -> np.ndarray:
    if covariance.shape != (4, 4):
        raise ValueError(
            f"Expected a 4x4 covariance matrix, got {covariance.shape}."
        )

    if not (
        np.isfinite(covariance.real).all()
        and np.isfinite(covariance.imag).all()
    ):
        raise ValueError("Covariance matrix contains NaN or infinite values.")

    if feature_mode == "corr_phase_auto":
        return features_corr_phase_auto(covariance, phi_ref_deg)
    if feature_mode == "corr_phase_fixed":
        return features_corr_phase_fixed(covariance, phi_ref_deg)
    if feature_mode == "corr_phase_adjmean":
        return features_corr_phase_adjmean(covariance, phi_ref_deg)
    if feature_mode == "raw_upper":
        return features_raw_upper(covariance)

    raise ValueError(f"Unsupported feature mode: {feature_mode}")


def feature_names(feature_mode: str) -> list[str]:
    pair_names = [f"C{i}{j}" for i, j in PAIRS]

    if feature_mode in {
        "corr_phase_auto",
        "corr_phase_fixed",
        "corr_phase_adjmean",
    }:
        return (
            [f"{name}_re" for name in pair_names]
            + [f"{name}_im" for name in pair_names]
        )

    return (
        [f"R{i}{i}_re" for i in range(4)]
        + [f"R{i}{j}_re" for i, j in PAIRS]
        + [f"R{i}{j}_im" for i, j in PAIRS]
    )


def build_dataset(
    frame: pd.DataFrame,
    project_root: Path,
    feature_mode: str,
    phi_ref_deg: float | None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    features: list[np.ndarray] = []
    targets: list[float] = []
    metadata_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    for row_index, row in frame.iterrows():
        covariance_path = resolve_covariance_path(
            project_root,
            row["filepath"],
        )

        try:
            covariance = np.load(
                covariance_path,
                allow_pickle=False,
            )
            vector = extract_features(
                covariance=covariance,
                feature_mode=feature_mode,
                phi_ref_deg=phi_ref_deg,
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(
                f"row={row_index}, file={covariance_path}, "
                f"error={type(exc).__name__}: {exc}"
            )
            continue

        features.append(vector)
        targets.append(float(row["angle_deg"]))

        metadata = row.to_dict()
        metadata["resolved_filepath"] = str(covariance_path)
        metadata_rows.append(metadata)

    if errors:
        preview = "\n".join(errors[:10])
        raise RuntimeError(
            f"{len(errors)} covariance matrices could not be loaded.\n"
            f"First errors:\n{preview}"
        )

    if not features:
        raise RuntimeError("No valid covariance matrices were loaded.")

    X = np.vstack(features).astype(np.float32, copy=False)
    y = np.asarray(targets, dtype=np.float64)
    metadata = pd.DataFrame(metadata_rows).reset_index(drop=True)

    return X, y, metadata


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def evaluate_predictions(
    split_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    inference_seconds: float,
) -> dict[str, Any]:
    absolute_error = np.abs(y_true - y_pred)

    return {
        "split": split_name,
        "n_matrices": int(len(y_true)),
        "rmse_deg": rmse(y_true, y_pred),
        "mae_deg": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "within_1deg_pct": float(
            np.mean(absolute_error <= 1.0) * 100.0
        ),
        "inference_total_ms": float(inference_seconds * 1e3),
        "inference_us_per_matrix": float(
            inference_seconds * 1e6 / len(y_true)
        ),
    }


def predict_with_timing(
    model: RandomForestRegressor,
    X: np.ndarray,
) -> tuple[np.ndarray, float]:
    # Warm-up call to reduce one-time overhead in the reported measurement.
    _ = model.predict(X[: min(10, len(X))])

    start = time.perf_counter()
    prediction = model.predict(X)
    elapsed = time.perf_counter() - start

    return prediction, elapsed


def row_hashes(matrix: np.ndarray) -> np.ndarray:
    contiguous = np.ascontiguousarray(matrix)
    return np.array(
        [
            sha1(row.view(np.uint8)).hexdigest()
            for row in contiguous
        ],
        dtype=object,
    )


def save_prediction_table(
    output_path: Path,
    metadata: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    geometry: str,
    split_name: str,
) -> pd.DataFrame:
    result = metadata.copy()
    result["geometry"] = geometry
    result["split"] = split_name
    result["angle_true_deg"] = y_true
    result["angle_pred_deg"] = y_pred
    result["error_deg"] = y_pred - y_true
    result["abs_error_deg"] = np.abs(y_pred - y_true)

    result.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    return result


def save_error_by_angle(
    predictions: pd.DataFrame,
    output_path: Path,
) -> pd.DataFrame:
    summary = (
        predictions.groupby("angle_true_deg", as_index=False)
        .agg(
            n=("abs_error_deg", "count"),
            mae_deg=("abs_error_deg", "mean"),
            median_abs_error_deg=("abs_error_deg", "median"),
            max_abs_error_deg=("abs_error_deg", "max"),
            rmse_deg=(
                "error_deg",
                lambda values: float(
                    np.sqrt(np.mean(np.square(values)))
                ),
            ),
        )
        .rename(columns={"angle_true_deg": "angle_deg"})
        .sort_values("angle_deg")
    )

    summary.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )
    return summary


def plot_predicted_vs_true(
    predictions: pd.DataFrame,
    output_path: Path,
    geometry: str,
) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(
        predictions["angle_true_deg"],
        predictions["angle_pred_deg"],
        s=10,
        alpha=0.35,
    )

    lower = float(
        min(
            predictions["angle_true_deg"].min(),
            predictions["angle_pred_deg"].min(),
        )
    )
    upper = float(
        max(
            predictions["angle_true_deg"].max(),
            predictions["angle_pred_deg"].max(),
        )
    )

    axis.plot([lower, upper], [lower, upper], linestyle="--")
    axis.set_xlabel("True DoA (degrees)")
    axis.set_ylabel("Predicted DoA (degrees)")
    axis.set_title(f"{geometry}: predicted versus true DoA")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_error_by_angle(
    predictions: pd.DataFrame,
    output_path: Path,
    geometry: str,
) -> None:
    angles = sorted(predictions["angle_true_deg"].unique())
    values = [
        predictions.loc[
            predictions["angle_true_deg"] == angle,
            "abs_error_deg",
        ].to_numpy()
        for angle in angles
    ]

    figure, axis = plt.subplots(figsize=(12, 6))
    axis.boxplot(
        values,
        labels=[f"{angle:g}" for angle in angles],
        showfliers=True,
    )
    axis.set_xlabel("True DoA (degrees)")
    axis.set_ylabel("Absolute error (degrees)")
    axis.set_title(f"{geometry}: test error distribution by angle")
    axis.tick_params(axis="x", rotation=90)
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def prepare_output_directory(
    output_dir: Path,
    overwrite: bool,
) -> None:
    if output_dir.exists():
        has_files = any(output_dir.iterdir())
        if has_files and not overwrite:
            raise FileExistsError(
                f"Outputs already exist in {output_dir}. "
                "Use --overwrite to replace them."
            )
        if has_files and overwrite:
            shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)


def process_geometry(
    geometry: str,
    project_root: Path,
    splits_root: Path,
    output_root: Path,
    feature_mode: str,
    n_estimators: int,
    max_depth: int,
    min_samples_leaf: int,
    random_seed: int,
    phi_ref_deg: float | None,
    overwrite: bool,
) -> pd.DataFrame:
    split_dir = splits_root / geometry
    output_dir = output_root / geometry
    prepare_output_directory(output_dir, overwrite)

    split_frames = {
        split_name: load_split_csv(
            split_dir / f"{split_name}.csv",
            expected_geometry=geometry,
            expected_split=split_name,
        )
        for split_name in SPLITS
    }
    verify_split_integrity(split_frames)

    datasets: dict[
        str,
        tuple[np.ndarray, np.ndarray, pd.DataFrame],
    ] = {}

    for split_name in SPLITS:
        datasets[split_name] = build_dataset(
            frame=split_frames[split_name],
            project_root=project_root,
            feature_mode=feature_mode,
            phi_ref_deg=phi_ref_deg,
        )

    X_train, y_train, metadata_train = datasets["train"]
    X_validation, y_validation, metadata_validation = datasets["validation"]
    X_test, y_test, metadata_test = datasets["test"]

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        n_jobs=1 if geometry == "NESTED" else -1,
        random_state=random_seed,
    )

    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_seconds = time.perf_counter() - start

    metrics_rows: list[dict[str, Any]] = []
    prediction_tables: dict[str, pd.DataFrame] = {}

    for split_name, (X, y, metadata) in datasets.items():
        prediction, inference_seconds = predict_with_timing(model, X)
        metrics_rows.append(
            evaluate_predictions(
                split_name=split_name,
                y_true=y,
                y_pred=prediction,
                inference_seconds=inference_seconds,
            )
        )
        prediction_tables[split_name] = save_prediction_table(
            output_path=output_dir / f"predictions_{split_name}.csv",
            metadata=metadata,
            y_true=y,
            y_pred=prediction,
            geometry=geometry,
            split_name=split_name,
        )

    metrics = pd.DataFrame(metrics_rows)
    metrics.insert(0, "geometry", geometry)
    metrics["training_time_s"] = training_seconds
    metrics["feature_mode"] = feature_mode
    metrics["n_estimators"] = n_estimators
    metrics["max_depth"] = max_depth
    metrics["min_samples_leaf"] = min_samples_leaf
    metrics["random_seed"] = random_seed
    metrics["phi_ref_deg"] = phi_ref_deg

    metrics.to_csv(
        output_dir / "metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    test_predictions = prediction_tables["test"]
    save_error_by_angle(
        predictions=test_predictions,
        output_path=output_dir / "test_metrics_by_angle.csv",
    )

    importance = pd.DataFrame(
        {
            "feature": feature_names(feature_mode),
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importance.to_csv(
        output_dir / "feature_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    duplicate_feature_rows = len(
        set(row_hashes(X_train)) & set(row_hashes(X_test))
    )

    model_path = output_dir / "rf_regressor.joblib"
    joblib.dump(model, model_path)

    metadata = {
        "geometry": geometry,
        "task": "DoA regression",
        "feature_mode": feature_mode,
        "feature_names": feature_names(feature_mode),
        "target": "angle_deg",
        "split_source": str(split_dir),
        "split_unit": "acquisition_id",
        "train_acquisitions": int(
            metadata_train["acquisition_id"].nunique()
        ),
        "validation_acquisitions": int(
            metadata_validation["acquisition_id"].nunique()
        ),
        "test_acquisitions": int(
            metadata_test["acquisition_id"].nunique()
        ),
        "train_matrices": int(len(X_train)),
        "validation_matrices": int(len(X_validation)),
        "test_matrices": int(len(X_test)),
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "random_seed": random_seed,
        "phi_ref_deg": phi_ref_deg,
        "training_time_s": training_seconds,
        "acquisition_leakage_check": "passed",
        "exact_feature_rows_shared_train_test": duplicate_feature_rows,
        "model_file": str(model_path),
    }

    with (output_dir / "run_metadata.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    plot_predicted_vs_true(
        predictions=test_predictions,
        output_path=output_dir / "predicted_vs_true_test.png",
        geometry=geometry,
    )
    plot_error_by_angle(
        predictions=test_predictions,
        output_path=output_dir / "absolute_error_by_angle_test.png",
        geometry=geometry,
    )

    print(f"\n{geometry}")
    print("-" * 80)
    print(
        f"Train matrices: {len(X_train)} | "
        f"Validation matrices: {len(X_validation)} | "
        f"Test matrices: {len(X_test)}"
    )
    print(f"Training time: {training_seconds:.3f} s")
    print(metrics.to_string(index=False))
    print("\nTop features:")
    print(importance.head(12).to_string(index=False))
    print(f"\nOutputs saved in: {output_dir}")

    return metrics


def main() -> int:
    args = parse_arguments()

    try:
        validate_hyperparameters(args)

        project_root = args.root.expanduser().resolve()
        splits_root = resolve_path(
            root=project_root,
            value=args.splits_root,
            default=Path("splits"),
        )
        output_root = resolve_path(
            root=project_root,
            value=args.output_root,
            default=Path("outputs") / "rf_regression",
        )
        output_root.mkdir(parents=True, exist_ok=True)

        print("\nRANDOM FOREST REGRESSION")
        print("=" * 80)
        print(f"Project root: {project_root}")
        print(f"Splits root: {splits_root}")
        print(f"Output root: {output_root}")
        print(f"Feature mode: {args.feature_mode}")
        print(f"Trees: {args.n_estimators}")
        print(f"Maximum depth: {args.max_depth}")
        print(f"Minimum samples per leaf: {args.min_samples_leaf}")
        print(f"Random seed: {args.random_seed}")
        print(f"Global phase correction: {args.phi_ref_deg}")
        print()

        all_metrics: list[pd.DataFrame] = []

        for geometry in selected_geometries(args.geometry):
            metrics = process_geometry(
                geometry=geometry,
                project_root=project_root,
                splits_root=splits_root,
                output_root=output_root,
                feature_mode=args.feature_mode,
                n_estimators=args.n_estimators,
                max_depth=args.max_depth,
                min_samples_leaf=args.min_samples_leaf,
                random_seed=args.random_seed,
                phi_ref_deg=args.phi_ref_deg,
                overwrite=args.overwrite,
            )
            all_metrics.append(metrics)

        combined = pd.concat(all_metrics, ignore_index=True)
        combined.to_csv(
            output_root / "metrics_all_geometries.csv",
            index=False,
            encoding="utf-8-sig",
        )

        print("\n" + "=" * 80)
        print("TRAINING COMPLETED")
        print(
            "Combined metrics: "
            f"{output_root / 'metrics_all_geometries.csv'}"
        )
        print("Acquisition leakage check: PASSED")

        return 0

    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
