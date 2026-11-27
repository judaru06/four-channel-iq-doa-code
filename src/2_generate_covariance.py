#!/usr/bin/env python3
"""
Generate sample covariance matrices from the complete four-channel IQ dataset.

The script processes every valid acquisition available for each array geometry.
It does not balance, rank, or discard acquisitions by power. Therefore, the
original angular coverage is preserved:

- ULA: all labels A0-D8, corresponding to 27 unique physical angles.
- COPRIME: all labels C0-D8, corresponding to 17 unique physical angles.
- NESTED: all released labels within C0-D8, corresponding to 16 unique physical angles.

Expected project structure
--------------------------
project_root/
├── metadata/
│   └── angle_mapping.csv
├── DOA_data_Coprime/
│   └── IQ_samps/
├── DOA_data_Nested/
│   └── IQ_samps/
├── DOA_data_ULA/
│   └── IQ_samps/
└── src/
    └── 2_generate_covariance.py

Default output structure
------------------------
project_root/
└── processed/
    ├── COPRIME/
    │   ├── covariance/
    │   ├── index_segments.csv
    │   ├── generation_audit.csv
    │   └── generation_summary.csv
    ├── NESTED/
    ├── ULA/
    └── covariance_summary.csv

Examples
--------
Process every geometry using non-overlapping windows:

    python src/2_generate_covariance.py

Process only ULA:

    python src/2_generate_covariance.py --geometry ULA

Use 50% overlap for L=2500:

    python src/2_generate_covariance.py --window-length 2500 --hop-length 1250

Remove and regenerate existing processed outputs:

    python src/2_generate_covariance.py --clean-output
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


EXPECTED_CHANNELS = (0, 1, 2, 3)

GEOMETRY_INPUT_DIRS = {
    "COPRIME": Path("DOA_data_Coprime") / "IQ_samps",
    "NESTED": Path("DOA_data_Nested") / "IQ_samps",
    "ULA": Path("DOA_data_ULA") / "IQ_samps",
}

IQ_FILENAME_RE = re.compile(
    r"^IQ_ch(?P<channel>[0-3])_"
    r"(?P<date>\d{8})_"
    r"(?P<time>\d{6})_"
    r"(?P<label>[A-D]\d)\.npy$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class Acquisition:
    """One synchronized four-channel IQ acquisition."""

    geometry: str
    label: str
    angle_deg: float
    timestamp: str
    channel_paths: dict[int, Path]

    @property
    def acquisition_id(self) -> str:
        return f"{self.geometry}_{self.timestamp}_{self.label}"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate 4x4 covariance matrices from all valid four-channel "
            "IQ acquisitions."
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
        choices=["ALL", "ULA", "COPRIME", "NESTED"],
        default="ALL",
        help="Geometry to process. Default: ALL.",
    )
    parser.add_argument(
        "--angle-mapping",
        type=Path,
        default=None,
        help=(
            "CSV mapping file with columns label and angle_deg. "
            "Default: <root>/metadata/angle_mapping.csv."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Processed-data directory. Default: <root>/processed.",
    )
    parser.add_argument(
        "--window-length",
        type=int,
        default=2500,
        help="Samples per covariance window. Default: 2500.",
    )
    parser.add_argument(
        "--hop-length",
        type=int,
        default=2500,
        help=(
            "Samples between consecutive windows. Default: 2500 "
            "(non-overlapping). Use 1250 for 50%% overlap."
        ),
    )
    parser.add_argument(
        "--mean-mode",
        choices=["take", "segment", "none"],
        default="take",
        help=(
            "Mean-removal mode. 'take' removes one mean per channel from the "
            "full acquisition; 'segment' removes it independently in every "
            "window; 'none' disables mean removal. Default: take."
        ),
    )
    parser.add_argument(
        "--max-segments-per-take",
        type=int,
        default=None,
        help="Optional maximum number of windows per acquisition.",
    )
    parser.add_argument(
        "--output-dtype",
        choices=["complex64", "complex128"],
        default="complex128",
        help="Covariance-matrix dtype. Default: complex128.",
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help=(
            "Delete the processed folder of each selected geometry before "
            "generation. Use carefully when rerunning the script."
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Stop with exit code 1 when at least one acquisition cannot be "
            "processed. Without this option, invalid acquisitions are skipped "
            "and documented."
        ),
    )
    return parser.parse_args()


def resolve_path(root: Path, path: Path | None, default: Path) -> Path:
    """Resolve a user-supplied path relative to the project root."""
    selected = default if path is None else path.expanduser()
    if not selected.is_absolute():
        selected = root / selected
    return selected.resolve()


def validate_parameters(args: argparse.Namespace) -> None:
    if args.window_length <= 0:
        raise ValueError("--window-length must be greater than zero.")

    if args.hop_length <= 0:
        raise ValueError("--hop-length must be greater than zero.")

    if (
        args.max_segments_per_take is not None
        and args.max_segments_per_take <= 0
    ):
        raise ValueError("--max-segments-per-take must be greater than zero.")


def load_angle_mapping(path: Path) -> dict[str, float]:
    """
    Load a generic label-to-angle mapping.

    Required columns:
        label, angle_deg

    Repeated labels are rejected when their angle values conflict.
    """
    if not path.exists():
        raise FileNotFoundError(f"Angle mapping file not found: {path}")

    frame = pd.read_csv(path)
    normalized = {
        str(column).strip().lower(): column
        for column in frame.columns
    }

    if "label" not in normalized or "angle_deg" not in normalized:
        raise ValueError(
            "The angle mapping CSV must contain the columns "
            "'label' and 'angle_deg'."
        )

    label_column = normalized["label"]
    angle_column = normalized["angle_deg"]

    mapping: dict[str, float] = {}

    for row_number, row in frame.iterrows():
        raw_label = row[label_column]
        raw_angle = row[angle_column]

        if pd.isna(raw_label) or pd.isna(raw_angle):
            continue

        label = str(raw_label).strip().upper()
        if IQ_FILENAME_RE.fullmatch(
            f"IQ_ch0_20000101_000000_{label}.npy"
        ) is None:
            raise ValueError(
                f"Invalid label '{label}' in row {row_number + 2} of {path}."
            )

        try:
            angle = float(raw_angle)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid angle '{raw_angle}' for label {label}."
            ) from exc

        if label in mapping and not np.isclose(mapping[label], angle):
            raise ValueError(
                f"Conflicting angles for label {label}: "
                f"{mapping[label]} and {angle}."
            )

        mapping[label] = angle

    if not mapping:
        raise ValueError(f"No valid label-to-angle rows were found in {path}.")

    return mapping


def parse_iq_filename(path: Path) -> dict[str, Any] | None:
    match = IQ_FILENAME_RE.match(path.name)
    if match is None:
        return None

    groups = match.groupdict()
    label = groups["label"].upper()
    timestamp = f"{groups['date']}_{groups['time']}"

    return {
        "channel": int(groups["channel"]),
        "label": label,
        "timestamp": timestamp,
    }


def index_acquisitions(
    geometry: str,
    iq_dir: Path,
    angle_mapping: dict[str, float],
) -> tuple[list[Acquisition], list[dict[str, Any]]]:
    """
    Group channel files by geometry, timestamp, and label.

    Incomplete, duplicated, unparsed, and unmapped acquisitions are documented
    in the returned audit rows.
    """
    audit_rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], dict[int, Path]] = defaultdict(dict)
    duplicate_channels: dict[tuple[str, str], set[int]] = defaultdict(set)

    for path in sorted(iq_dir.glob("*.npy")):
        parsed = parse_iq_filename(path)

        if parsed is None:
            audit_rows.append(
                {
                    "geometry": geometry,
                    "timestamp": "",
                    "label": "",
                    "angle_deg": np.nan,
                    "status": "SKIP_UNPARSED_FILENAME",
                    "details": path.name,
                }
            )
            continue

        key = (parsed["label"], parsed["timestamp"])
        channel = parsed["channel"]

        if channel in grouped[key]:
            duplicate_channels[key].add(channel)
        else:
            grouped[key][channel] = path

    acquisitions: list[Acquisition] = []

    for (label, timestamp), channel_paths in sorted(grouped.items()):
        channels_found = set(channel_paths)
        missing = sorted(set(EXPECTED_CHANNELS) - channels_found)
        duplicates = sorted(duplicate_channels.get((label, timestamp), set()))

        if label not in angle_mapping:
            audit_rows.append(
                {
                    "geometry": geometry,
                    "timestamp": timestamp,
                    "label": label,
                    "angle_deg": np.nan,
                    "status": "SKIP_UNMAPPED_LABEL",
                    "details": "Label absent from angle_mapping.csv",
                }
            )
            continue

        angle_deg = float(angle_mapping[label])

        if missing:
            audit_rows.append(
                {
                    "geometry": geometry,
                    "timestamp": timestamp,
                    "label": label,
                    "angle_deg": angle_deg,
                    "status": "SKIP_MISSING_CHANNELS",
                    "details": ",".join(f"ch{x}" for x in missing),
                }
            )
            continue

        if duplicates:
            audit_rows.append(
                {
                    "geometry": geometry,
                    "timestamp": timestamp,
                    "label": label,
                    "angle_deg": angle_deg,
                    "status": "SKIP_DUPLICATE_CHANNELS",
                    "details": ",".join(f"ch{x}" for x in duplicates),
                }
            )
            continue

        acquisitions.append(
            Acquisition(
                geometry=geometry,
                label=label,
                angle_deg=angle_deg,
                timestamp=timestamp,
                channel_paths={
                    channel: channel_paths[channel]
                    for channel in EXPECTED_CHANNELS
                },
            )
        )

    return acquisitions, audit_rows


def load_acquisition(
    acquisition: Acquisition,
) -> tuple[np.ndarray | None, str]:
    """
    Load and validate one synchronized four-channel acquisition.

    Returns:
        (X, "") on success, where X has shape (4, N).
        (None, reason) when validation fails.
    """
    arrays: list[np.ndarray] = []

    try:
        for channel in EXPECTED_CHANNELS:
            array = np.load(
                acquisition.channel_paths[channel],
                allow_pickle=False,
            )
            array = np.asarray(array)

            if array.ndim != 1:
                return (
                    None,
                    f"ch{channel} has shape {array.shape}; expected 1-D",
                )

            if array.size == 0:
                return None, f"ch{channel} is empty"

            if not np.issubdtype(array.dtype, np.complexfloating):
                return (
                    None,
                    f"ch{channel} has dtype {array.dtype}; expected complex",
                )

            if not (
                np.isfinite(array.real).all()
                and np.isfinite(array.imag).all()
            ):
                return None, f"ch{channel} contains NaN or infinite values"

            arrays.append(array)

    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"

    lengths = {array.size for array in arrays}
    if len(lengths) != 1:
        return None, f"channel length mismatch: {sorted(lengths)}"

    X = np.vstack(arrays)
    return X, ""


def covariance_from_window(
    window: np.ndarray,
    output_dtype: np.dtype,
) -> np.ndarray:
    """Compute Rxx = X X^H / N using complex128 arithmetic."""
    work = np.asarray(window, dtype=np.complex128)
    covariance = (work @ work.conj().T) / work.shape[1]
    return covariance.astype(output_dtype, copy=False)


def angle_token(angle_deg: float) -> str:
    """Convert 26.57 into 026p57 for portable filenames."""
    return f"{angle_deg:06.2f}".replace("-", "m").replace(".", "p")


def relative_posix(path: Path, root: Path) -> str:
    """Return a portable repository-relative path when possible."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def iter_windows(
    n_samples: int,
    window_length: int,
    hop_length: int,
    max_segments: int | None,
) -> Iterable[tuple[int, int, int]]:
    segment_index = 0
    start = 0

    while start + window_length <= n_samples:
        if max_segments is not None and segment_index >= max_segments:
            break

        stop = start + window_length
        yield segment_index, start, stop

        segment_index += 1
        start += hop_length


def prepare_geometry_output(
    geometry_output_dir: Path,
    clean_output: bool,
) -> Path:
    if clean_output and geometry_output_dir.exists():
        shutil.rmtree(geometry_output_dir)

    covariance_dir = geometry_output_dir / "covariance"

    if covariance_dir.exists() and any(covariance_dir.rglob("*.npy")):
        raise FileExistsError(
            f"Covariance files already exist in {covariance_dir}. "
            "Use --clean-output to regenerate them without mixing runs."
        )

    covariance_dir.mkdir(parents=True, exist_ok=True)
    return covariance_dir


def process_geometry(
    geometry: str,
    iq_dir: Path,
    output_root: Path,
    project_root: Path,
    angle_mapping: dict[str, float],
    window_length: int,
    hop_length: int,
    mean_mode: str,
    max_segments_per_take: int | None,
    output_dtype: np.dtype,
    clean_output: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    geometry_output_dir = output_root / geometry
    covariance_dir = prepare_geometry_output(
        geometry_output_dir=geometry_output_dir,
        clean_output=clean_output,
    )

    acquisitions, audit_rows = index_acquisitions(
        geometry=geometry,
        iq_dir=iq_dir,
        angle_mapping=angle_mapping,
    )

    index_rows: list[dict[str, Any]] = []
    total_segments = 0

    for acquisition in acquisitions:
        X, load_error = load_acquisition(acquisition)

        if X is None:
            audit_rows.append(
                {
                    "geometry": geometry,
                    "timestamp": acquisition.timestamp,
                    "label": acquisition.label,
                    "angle_deg": acquisition.angle_deg,
                    "status": "SKIP_INVALID_IQ",
                    "details": load_error,
                }
            )
            continue

        if mean_mode == "take":
            X = X - X.mean(axis=1, keepdims=True)

        n_samples = int(X.shape[1])

        if n_samples < window_length:
            audit_rows.append(
                {
                    "geometry": geometry,
                    "timestamp": acquisition.timestamp,
                    "label": acquisition.label,
                    "angle_deg": acquisition.angle_deg,
                    "status": "SKIP_SHORT_ACQUISITION",
                    "details": (
                        f"n_samples={n_samples}, "
                        f"window_length={window_length}"
                    ),
                }
            )
            continue

        segments_created = 0

        for segment_index, start, stop in iter_windows(
            n_samples=n_samples,
            window_length=window_length,
            hop_length=hop_length,
            max_segments=max_segments_per_take,
        ):
            window = X[:, start:stop]

            if mean_mode == "segment":
                window = window - window.mean(axis=1, keepdims=True)

            covariance = covariance_from_window(
                window=window,
                output_dtype=output_dtype,
            )

            filename = (
                f"Rxx_{geometry}_{acquisition.label}_"
                f"{angle_token(acquisition.angle_deg)}deg_"
                f"{acquisition.timestamp}_seg{segment_index:04d}.npy"
            )
            label_output_dir = covariance_dir / acquisition.label
            label_output_dir.mkdir(parents=True, exist_ok=True)
            output_path = label_output_dir / filename
            np.save(output_path, covariance, allow_pickle=False)

            index_rows.append(
                {
                    "geometry": geometry,
                    "label": acquisition.label,
                    "angle_deg": acquisition.angle_deg,
                    "timestamp": acquisition.timestamp,
                    "acquisition_id": acquisition.acquisition_id,
                    "segment_index": segment_index,
                    "start_sample": start,
                    "stop_sample": stop,
                    "n_samples_in_take": n_samples,
                    "source_dtype": str(X.dtype),
                    "source_ch0": relative_posix(
                        acquisition.channel_paths[0], project_root
                    ),
                    "source_ch1": relative_posix(
                        acquisition.channel_paths[1], project_root
                    ),
                    "source_ch2": relative_posix(
                        acquisition.channel_paths[2], project_root
                    ),
                    "source_ch3": relative_posix(
                        acquisition.channel_paths[3], project_root
                    ),
                    "window_length": window_length,
                    "hop_length": hop_length,
                    "overlap_samples": max(0, window_length - hop_length),
                    "mean_mode": mean_mode,
                    "covariance_shape": "4x4",
                    "covariance_dtype": str(covariance.dtype),
                    "filepath": relative_posix(output_path, project_root),
                }
            )

            segments_created += 1
            total_segments += 1

        audit_rows.append(
            {
                "geometry": geometry,
                "timestamp": acquisition.timestamp,
                "label": acquisition.label,
                "angle_deg": acquisition.angle_deg,
                "status": "OK",
                "details": (
                    f"n_samples={n_samples}; "
                    f"segments={segments_created}"
                ),
            }
        )

    index_frame = pd.DataFrame(index_rows)
    audit_frame = pd.DataFrame(audit_rows)

    ok_audit = audit_frame[audit_frame["status"] == "OK"].copy()
    unique_angles = (
        int(ok_audit["angle_deg"].nunique())
        if not ok_audit.empty
        else 0
    )
    unique_labels = (
        int(ok_audit["label"].nunique())
        if not ok_audit.empty
        else 0
    )
    valid_takes = int(len(ok_audit))
    skipped_takes = int(
        audit_frame["status"].astype(str).str.startswith("SKIP").sum()
    )

    summary_frame = pd.DataFrame(
        [
            {
                "geometry": geometry,
                "iq_directory": relative_posix(iq_dir, project_root),
                "available_complete_acquisitions": len(acquisitions),
                "processed_acquisitions": valid_takes,
                "skipped_records": skipped_takes,
                "unique_labels_processed": unique_labels,
                "unique_angles_processed": unique_angles,
                "covariance_matrices_generated": total_segments,
                "window_length": window_length,
                "hop_length": hop_length,
                "overlap_samples": max(0, window_length - hop_length),
                "mean_mode": mean_mode,
                "output_dtype": str(output_dtype),
            }
        ]
    )

    index_frame.to_csv(
        geometry_output_dir / "index_segments.csv",
        index=False,
        encoding="utf-8-sig",
    )
    audit_frame.to_csv(
        geometry_output_dir / "generation_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary_frame.to_csv(
        geometry_output_dir / "generation_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return index_frame, audit_frame, summary_frame


def selected_geometries(name: str) -> list[str]:
    if name == "ALL":
        return ["COPRIME", "NESTED", "ULA"]
    return [name]


def main() -> int:
    args = parse_arguments()

    try:
        validate_parameters(args)

        project_root = args.root.expanduser().resolve()
        angle_mapping_path = resolve_path(
            root=project_root,
            path=args.angle_mapping,
            default=Path("metadata") / "angle_mapping.csv",
        )
        output_root = resolve_path(
            root=project_root,
            path=args.output_root,
            default=Path("processed"),
        )

        angle_mapping = load_angle_mapping(angle_mapping_path)
        output_root.mkdir(parents=True, exist_ok=True)

        geometry_summaries: list[pd.DataFrame] = []
        total_skipped = 0

        print("\nCOVARIANCE GENERATION")
        print("=" * 80)
        print(f"Project root: {project_root}")
        print(f"Angle mapping: {angle_mapping_path}")
        print(f"Output root: {output_root}")
        print(f"Window length: {args.window_length}")
        print(f"Hop length: {args.hop_length}")
        print(f"Mean mode: {args.mean_mode}")
        print()

        for geometry in selected_geometries(args.geometry):
            iq_dir = (project_root / GEOMETRY_INPUT_DIRS[geometry]).resolve()

            if not iq_dir.exists():
                raise FileNotFoundError(
                    f"IQ directory not found for {geometry}: {iq_dir}"
                )

            _, audit_frame, summary_frame = process_geometry(
                geometry=geometry,
                iq_dir=iq_dir,
                output_root=output_root,
                project_root=project_root,
                angle_mapping=angle_mapping,
                window_length=args.window_length,
                hop_length=args.hop_length,
                mean_mode=args.mean_mode,
                max_segments_per_take=args.max_segments_per_take,
                output_dtype=np.dtype(args.output_dtype),
                clean_output=args.clean_output,
            )

            geometry_summaries.append(summary_frame)
            skipped = int(
                audit_frame["status"].astype(str).str.startswith("SKIP").sum()
            )
            total_skipped += skipped

            print(summary_frame.to_string(index=False))
            print()

        combined_summary = pd.concat(
            geometry_summaries,
            ignore_index=True,
        )
        combined_summary.to_csv(
            output_root / "covariance_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )

        print("=" * 80)
        print("GENERATION COMPLETED")
        print(f"Combined summary: {output_root / 'covariance_summary.csv'}")

        if total_skipped:
            print(
                f"WARNING: {total_skipped} records were skipped. "
                "Review generation_audit.csv."
            )
        else:
            print("All indexed acquisitions were processed successfully.")

        if args.strict and total_skipped:
            return 1

        return 0

    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
