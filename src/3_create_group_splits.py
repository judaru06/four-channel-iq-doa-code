#!/usr/bin/env python3
"""
Create leakage-free train, validation, and test partitions.

The split is performed at acquisition level, not at covariance-segment level.
Consequently, all covariance matrices generated from the same four-channel IQ
acquisition remain in exactly one partition.

Default strategy
----------------
- Split unit: acquisition_id
- Stratification variable: physical angle (angle_deg)
- Ratios: 70% train, 15% validation, 15% test
- Random seed: 42
- One independent split is created for each array geometry.

Stratifying by physical angle is appropriate for the regression usage example
because angle_deg is the prediction target. Some ULA labels have only two
acquisitions, so label-level stratification cannot place those labels in train,
validation, and test simultaneously. Grouping by acquisition_id still prevents
segment-level data leakage.

Expected input structure
------------------------
project_root/
└── processed/
    ├── COPRIME/index_segments.csv
    ├── NESTED/index_segments.csv
    └── ULA/index_segments.csv

Default output structure
------------------------
project_root/
└── splits/
    ├── COPRIME/
    │   ├── group_assignments.csv
    │   ├── index_with_split.csv
    │   ├── train.csv
    │   ├── validation.csv
    │   ├── test.csv
    │   ├── split_summary.csv
    │   └── distribution_by_label.csv
    ├── NESTED/
    ├── ULA/
    └── split_summary_all_geometries.csv

Examples
--------
Create the partitions for all geometries:

    python src/3_create_group_splits.py

Create only the ULA partitions:

    python src/3_create_group_splits.py --geometry ULA

Use a different random seed:

    python src/3_create_group_splits.py --random-seed 123

Regenerate existing split files:

    python src/3_create_group_splits.py --overwrite
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


GEOMETRIES = ("COPRIME", "NESTED", "ULA")
SPLIT_ORDER = ("train", "validation", "test")

REQUIRED_INDEX_COLUMNS = {
    "geometry",
    "label",
    "angle_deg",
    "timestamp",
    "acquisition_id",
    "segment_index",
    "filepath",
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create acquisition-grouped and stratified train, validation, "
            "and test partitions."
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
        "--processed-root",
        type=Path,
        default=None,
        help="Input directory. Default: <root>/processed.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Output directory. Default: <root>/splits.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
        help="Training acquisition ratio. Default: 0.70.",
    )
    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=0.15,
        help="Validation acquisition ratio. Default: 0.15.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="Test acquisition ratio. Default: 0.15.",
    )
    parser.add_argument(
        "--stratify-by",
        choices=["label", "angle_deg"],
        default="angle_deg",
        help=(
            "Acquisition-level stratification variable. Default: angle_deg, "
            "which preserves the physical-angle distribution for regression."
        ),
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed used by both split stages. Default: 42.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing split files.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Return exit code 1 when a value of the selected stratification "
            "variable is absent from one of the partitions."
        ),
    )
    return parser.parse_args()


def resolve_path(root: Path, value: Path | None, default: Path) -> Path:
    selected = default if value is None else value.expanduser()
    if not selected.is_absolute():
        selected = root / selected
    return selected.resolve()


def validate_ratios(
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
) -> None:
    ratios = np.array(
        [train_ratio, validation_ratio, test_ratio],
        dtype=float,
    )

    if not np.isfinite(ratios).all():
        raise ValueError("All partition ratios must be finite.")

    if (ratios <= 0).any():
        raise ValueError("All partition ratios must be greater than zero.")

    if not np.isclose(ratios.sum(), 1.0, atol=1e-9):
        raise ValueError(
            "The train, validation, and test ratios must sum to 1. "
            f"Current sum: {ratios.sum():.12f}"
        )


def selected_geometries(name: str) -> list[str]:
    return list(GEOMETRIES) if name == "ALL" else [name]


def load_segment_index(index_path: Path, geometry: str) -> pd.DataFrame:
    if not index_path.exists():
        raise FileNotFoundError(f"Segment index not found: {index_path}")

    frame = pd.read_csv(index_path)

    missing_columns = sorted(REQUIRED_INDEX_COLUMNS - set(frame.columns))
    if missing_columns:
        raise ValueError(
            f"{index_path} is missing required columns: {missing_columns}"
        )

    if frame.empty:
        raise ValueError(f"Segment index is empty: {index_path}")

    frame = frame.copy()
    frame["geometry"] = frame["geometry"].astype(str).str.upper()
    frame["label"] = frame["label"].astype(str).str.upper()
    frame["acquisition_id"] = frame["acquisition_id"].astype(str)
    frame["timestamp"] = frame["timestamp"].astype(str)
    frame["filepath"] = frame["filepath"].astype(str)
    frame["angle_deg"] = pd.to_numeric(frame["angle_deg"], errors="raise")
    frame["segment_index"] = pd.to_numeric(
        frame["segment_index"],
        errors="raise",
    ).astype(int)

    unexpected_geometries = sorted(
        set(frame["geometry"].unique()) - {geometry}
    )
    if unexpected_geometries:
        raise ValueError(
            f"{index_path} contains unexpected geometries: "
            f"{unexpected_geometries}"
        )

    if frame["filepath"].duplicated().any():
        duplicated = frame.loc[
            frame["filepath"].duplicated(keep=False),
            "filepath",
        ].head(10)
        raise ValueError(
            "Duplicate covariance paths were found. Examples: "
            + ", ".join(duplicated.tolist())
        )

    return frame


def build_acquisition_table(segment_index: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse the segment-level index into one row per acquisition.

    Each acquisition must map to exactly one geometry, label, angle, timestamp,
    and segment count.
    """
    consistency_columns = [
        "geometry",
        "label",
        "angle_deg",
        "timestamp",
    ]

    nunique = (
        segment_index.groupby("acquisition_id")[consistency_columns]
        .nunique(dropna=False)
    )

    inconsistent = nunique[(nunique > 1).any(axis=1)]
    if not inconsistent.empty:
        examples = inconsistent.index.astype(str).tolist()[:10]
        raise ValueError(
            "Some acquisition_id values map to inconsistent metadata: "
            + ", ".join(examples)
        )

    acquisitions = (
        segment_index.groupby("acquisition_id", as_index=False)
        .agg(
            geometry=("geometry", "first"),
            label=("label", "first"),
            angle_deg=("angle_deg", "first"),
            timestamp=("timestamp", "first"),
            segment_count=("filepath", "count"),
            first_segment=("segment_index", "min"),
            last_segment=("segment_index", "max"),
        )
        .sort_values(["label", "timestamp", "acquisition_id"])
        .reset_index(drop=True)
    )

    expected_segment_count = (
        acquisitions["last_segment"]
        - acquisitions["first_segment"]
        + 1
    )
    nonconsecutive = acquisitions[
        acquisitions["segment_count"] != expected_segment_count
    ]
    if not nonconsecutive.empty:
        examples = nonconsecutive["acquisition_id"].tolist()[:10]
        raise ValueError(
            "Nonconsecutive or duplicated segment indices were found for: "
            + ", ".join(examples)
        )

    return acquisitions


def validate_strata(
    acquisitions: pd.DataFrame,
    stratify_column: str,
) -> None:
    counts = acquisitions[stratify_column].value_counts(dropna=False)
    too_small = counts[counts < 3]

    if not too_small.empty:
        details = ", ".join(
            f"{stratum}={count}"
            for stratum, count in too_small.items()
        )
        raise ValueError(
            "Every stratification class needs at least three acquisitions "
            "to appear in train, validation, and test. Insufficient classes: "
            + details
        )

    number_of_classes = int(counts.size)
    total_acquisitions = int(len(acquisitions))

    if number_of_classes >= total_acquisitions:
        raise ValueError(
            "There are not enough acquisitions for stratification."
        )


def split_acquisitions(
    acquisitions: pd.DataFrame,
    stratify_column: str,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    random_seed: int,
) -> pd.DataFrame:
    """
    Perform a two-stage stratified split at acquisition level.

    Stage 1:
        development = train + validation
        test = test_ratio

    Stage 2:
        train and validation are split from development using the relative
        validation fraction validation_ratio / (train_ratio + validation_ratio).
    """
    validate_strata(acquisitions, stratify_column)

    development, test = train_test_split(
        acquisitions,
        test_size=test_ratio,
        random_state=random_seed,
        shuffle=True,
        stratify=acquisitions[stratify_column],
    )

    relative_validation_ratio = validation_ratio / (
        train_ratio + validation_ratio
    )

    train, validation = train_test_split(
        development,
        test_size=relative_validation_ratio,
        random_state=random_seed,
        shuffle=True,
        stratify=development[stratify_column],
    )

    assignments = pd.concat(
        [
            train.assign(split="train"),
            validation.assign(split="validation"),
            test.assign(split="test"),
        ],
        ignore_index=True,
    )

    assignments["split"] = pd.Categorical(
        assignments["split"],
        categories=list(SPLIT_ORDER),
        ordered=True,
    )

    assignments = assignments.sort_values(
        ["split", "label", "timestamp", "acquisition_id"]
    ).reset_index(drop=True)

    return assignments


def attach_split_to_segments(
    segment_index: pd.DataFrame,
    assignments: pd.DataFrame,
) -> pd.DataFrame:
    merged = segment_index.merge(
        assignments[["acquisition_id", "split"]],
        on="acquisition_id",
        how="left",
        validate="many_to_one",
    )

    if merged["split"].isna().any():
        missing = (
            merged.loc[merged["split"].isna(), "acquisition_id"]
            .drop_duplicates()
            .tolist()[:10]
        )
        raise ValueError(
            "Some segments did not receive a split assignment: "
            + ", ".join(missing)
        )

    merged["split"] = merged["split"].astype(str)

    return merged.sort_values(
        ["split", "label", "timestamp", "segment_index"]
    ).reset_index(drop=True)


def verify_no_group_leakage(
    segment_index_with_split: pd.DataFrame,
) -> None:
    split_counts = (
        segment_index_with_split.groupby("acquisition_id")["split"]
        .nunique()
    )

    leaked = split_counts[split_counts != 1]
    if not leaked.empty:
        examples = leaked.index.astype(str).tolist()[:10]
        raise RuntimeError(
            "Acquisition leakage was detected across partitions: "
            + ", ".join(examples)
        )

    sets = {
        split: set(
            segment_index_with_split.loc[
                segment_index_with_split["split"] == split,
                "acquisition_id",
            ].unique()
        )
        for split in SPLIT_ORDER
    }

    for index, left_name in enumerate(SPLIT_ORDER):
        for right_name in SPLIT_ORDER[index + 1 :]:
            overlap = sets[left_name] & sets[right_name]
            if overlap:
                raise RuntimeError(
                    f"Overlap between {left_name} and {right_name}: "
                    f"{sorted(overlap)[:10]}"
                )


def build_split_summary(
    assignments: pd.DataFrame,
    segment_index_with_split: pd.DataFrame,
) -> pd.DataFrame:
    acquisition_summary = (
        assignments.groupby("split", observed=True)
        .agg(
            acquisitions=("acquisition_id", "nunique"),
            labels=("label", "nunique"),
            unique_angles=("angle_deg", "nunique"),
        )
        .reindex(SPLIT_ORDER)
    )

    segment_summary = (
        segment_index_with_split.groupby("split")
        .agg(
            covariance_matrices=("filepath", "count"),
        )
        .reindex(SPLIT_ORDER)
    )

    summary = acquisition_summary.join(segment_summary).reset_index()
    summary["geometry"] = assignments["geometry"].iloc[0]

    total_acquisitions = summary["acquisitions"].sum()
    total_matrices = summary["covariance_matrices"].sum()

    summary["acquisition_ratio"] = (
        summary["acquisitions"] / total_acquisitions
    )
    summary["matrix_ratio"] = (
        summary["covariance_matrices"] / total_matrices
    )

    columns = [
        "geometry",
        "split",
        "acquisitions",
        "acquisition_ratio",
        "covariance_matrices",
        "matrix_ratio",
        "labels",
        "unique_angles",
    ]

    return summary[columns]


def build_distribution_table(
    assignments: pd.DataFrame,
    group_column: str,
) -> pd.DataFrame:
    counts = (
        assignments.groupby(
            [group_column, "split"],
            observed=True,
        )["acquisition_id"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(columns=SPLIT_ORDER, fill_value=0)
        .reset_index()
    )

    counts["total"] = counts[list(SPLIT_ORDER)].sum(axis=1)

    return counts


def find_missing_coverage(
    assignments: pd.DataFrame,
    column: str,
) -> dict[str, list[Any]]:
    all_values = set(assignments[column].dropna().unique().tolist())
    missing: dict[str, list[Any]] = {}

    for split in SPLIT_ORDER:
        split_values = set(
            assignments.loc[
                assignments["split"].astype(str) == split,
                column,
            ]
            .dropna()
            .unique()
            .tolist()
        )
        absent = sorted(all_values - split_values)
        if absent:
            missing[split] = absent

    return missing


def output_files_exist(output_dir: Path) -> bool:
    expected = [
        "group_assignments.csv",
        "index_with_split.csv",
        "train.csv",
        "validation.csv",
        "test.csv",
        "split_summary.csv",
        "distribution_by_label.csv",
        "distribution_by_angle.csv",
        "split_metadata.json",
    ]
    return any((output_dir / name).exists() for name in expected)


def write_geometry_outputs(
    output_dir: Path,
    assignments: pd.DataFrame,
    segment_index_with_split: pd.DataFrame,
    summary: pd.DataFrame,
    distribution_by_label: pd.DataFrame,
    distribution_by_angle: pd.DataFrame,
    metadata: dict[str, Any],
    overwrite: bool,
) -> None:
    if output_files_exist(output_dir) and not overwrite:
        raise FileExistsError(
            f"Split files already exist in {output_dir}. "
            "Use --overwrite to replace them."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    assignment_output = assignments.copy()
    assignment_output["split"] = assignment_output["split"].astype(str)

    assignment_output.to_csv(
        output_dir / "group_assignments.csv",
        index=False,
        encoding="utf-8-sig",
    )
    segment_index_with_split.to_csv(
        output_dir / "index_with_split.csv",
        index=False,
        encoding="utf-8-sig",
    )

    for split in SPLIT_ORDER:
        split_frame = segment_index_with_split[
            segment_index_with_split["split"] == split
        ].copy()
        split_frame.to_csv(
            output_dir / f"{split}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    summary.to_csv(
        output_dir / "split_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    distribution_by_label.to_csv(
        output_dir / "distribution_by_label.csv",
        index=False,
        encoding="utf-8-sig",
    )
    distribution_by_angle.to_csv(
        output_dir / "distribution_by_angle.csv",
        index=False,
        encoding="utf-8-sig",
    )

    with (output_dir / "split_metadata.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)


def process_geometry(
    geometry: str,
    processed_root: Path,
    output_root: Path,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    stratify_by: str,
    random_seed: int,
    overwrite: bool,
) -> tuple[pd.DataFrame, dict[str, dict[str, list[Any]]]]:
    index_path = processed_root / geometry / "index_segments.csv"
    segment_index = load_segment_index(index_path, geometry)
    acquisitions = build_acquisition_table(segment_index)

    assignments = split_acquisitions(
        acquisitions=acquisitions,
        stratify_column=stratify_by,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed,
    )

    segment_index_with_split = attach_split_to_segments(
        segment_index=segment_index,
        assignments=assignments,
    )
    verify_no_group_leakage(segment_index_with_split)

    summary = build_split_summary(
        assignments=assignments,
        segment_index_with_split=segment_index_with_split,
    )
    distribution_by_label = build_distribution_table(
        assignments=assignments,
        group_column="label",
    )
    distribution_by_angle = build_distribution_table(
        assignments=assignments,
        group_column="angle_deg",
    )

    coverage_issues = {
        "labels": find_missing_coverage(assignments, "label"),
        "angles": find_missing_coverage(assignments, "angle_deg"),
    }

    output_dir = output_root / geometry
    metadata = {
        "geometry": geometry,
        "source_index": str(index_path),
        "split_unit": "acquisition_id",
        "stratify_by": stratify_by,
        "train_ratio_requested": train_ratio,
        "validation_ratio_requested": validation_ratio,
        "test_ratio_requested": test_ratio,
        "random_seed": random_seed,
        "total_acquisitions": int(assignments["acquisition_id"].nunique()),
        "total_covariance_matrices": int(len(segment_index_with_split)),
        "leakage_check": "passed",
        "missing_label_coverage": coverage_issues["labels"],
        "missing_angle_coverage": coverage_issues["angles"],
    }

    write_geometry_outputs(
        output_dir=output_dir,
        assignments=assignments,
        segment_index_with_split=segment_index_with_split,
        summary=summary,
        distribution_by_label=distribution_by_label,
        distribution_by_angle=distribution_by_angle,
        metadata=metadata,
        overwrite=overwrite,
    )

    return summary, coverage_issues


def main() -> int:
    args = parse_arguments()

    try:
        validate_ratios(
            train_ratio=args.train_ratio,
            validation_ratio=args.validation_ratio,
            test_ratio=args.test_ratio,
        )

        root = args.root.expanduser().resolve()
        processed_root = resolve_path(
            root=root,
            value=args.processed_root,
            default=Path("processed"),
        )
        output_root = resolve_path(
            root=root,
            value=args.output_root,
            default=Path("splits"),
        )
        output_root.mkdir(parents=True, exist_ok=True)

        all_summaries: list[pd.DataFrame] = []
        any_coverage_issue = False

        print("\nGROUPED DATA SPLIT")
        print("=" * 80)
        print(f"Project root: {root}")
        print(f"Processed root: {processed_root}")
        print(f"Output root: {output_root}")
        print(
            "Requested ratios: "
            f"train={args.train_ratio:.2f}, "
            f"validation={args.validation_ratio:.2f}, "
            f"test={args.test_ratio:.2f}"
        )
        print("Split unit: acquisition_id")
        print(f"Stratification: {args.stratify_by}")
        print(f"Random seed: {args.random_seed}")
        print()

        for geometry in selected_geometries(args.geometry):
            summary, coverage_issues = process_geometry(
                geometry=geometry,
                processed_root=processed_root,
                output_root=output_root,
                train_ratio=args.train_ratio,
                validation_ratio=args.validation_ratio,
                test_ratio=args.test_ratio,
                stratify_by=args.stratify_by,
                random_seed=args.random_seed,
                overwrite=args.overwrite,
            )
            all_summaries.append(summary)

            selected_coverage_key = (
                "labels" if args.stratify_by == "label" else "angles"
            )
            has_issue = bool(coverage_issues[selected_coverage_key])
            any_coverage_issue = any_coverage_issue or has_issue

            print(summary.to_string(index=False))
            if coverage_issues["labels"]:
                prefix = "WARNING" if args.stratify_by == "label" else "INFO"
                print(
                    f"{prefix}: labels absent from at least one split: "
                    f"{coverage_issues['labels']}"
                )
            if coverage_issues["angles"]:
                prefix = "WARNING" if args.stratify_by == "angle_deg" else "INFO"
                print(
                    f"{prefix}: angles absent from at least one split: "
                    f"{coverage_issues['angles']}"
                )
            print()

        combined_summary = pd.concat(
            all_summaries,
            ignore_index=True,
        )
        combined_summary.to_csv(
            output_root / "split_summary_all_geometries.csv",
            index=False,
            encoding="utf-8-sig",
        )

        print("=" * 80)
        print("SPLIT CREATION COMPLETED")
        print(
            "Combined summary: "
            f"{output_root / 'split_summary_all_geometries.csv'}"
        )
        print("Acquisition leakage check: PASSED")

        if args.strict and any_coverage_issue:
            return 1

        return 0

    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
