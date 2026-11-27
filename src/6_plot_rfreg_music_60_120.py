#!/usr/bin/env python3
"""
Compare RF-Reg and MUSIC over the common angular interval 60°-120°.

The script uses the current article repository:

splits/<GEOMETRY>/test.csv
outputs/rf_regression/<GEOMETRY>/predictions_test.csv

For MUSIC, the covariance matrices listed in the test split are loaded and
evaluated using the physical sensor positions of each array.

Run from the project root:

    python src/6_plot_rfreg_music_60_120.py

Use --overwrite to recompute cached MUSIC predictions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


GEOMETRIES = ("COPRIME", "NESTED", "ULA")
POSITIONS_LAMBDA = {
    "COPRIME": np.array([0.0, 1.0, 1.5, 2.0]),
    "NESTED": np.array([0.0, 0.5, 1.0, 2.5]),
    "ULA": np.array([0.0, 0.5, 1.0, 1.5]),
}

ANGLE_MIN = 60.0
ANGLE_MAX = 120.0
SCAN_ANGLES = np.arange(20.0, 160.0 + 0.25, 0.25)
EPS = 1e-12


# =============================================================================
# Common figure style
# =============================================================================
# A 9-point font is used consistently in all article figures. The PDF font
# settings preserve editable TrueType text when the figures are included in
# LaTeX.
FONT_SIZE = 9

plt.rcParams.update(
    {
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
        "figure.titlesize": FONT_SIZE,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--splits-root", type=Path, required=True)
    parser.add_argument("--rf-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_covariance_path(root: Path, stored_path: str) -> Path:
    path = Path(stored_path)
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def steering_matrix(
    scan_angles_deg: np.ndarray,
    positions_lambda: np.ndarray,
) -> np.ndarray:
    angles_rad = np.deg2rad(scan_angles_deg)
    return np.exp(
        -1j
        * 2.0
        * np.pi
        * np.outer(positions_lambda, np.cos(angles_rad))
    )


def music_spectrum(
    covariance: np.ndarray,
    steering: np.ndarray,
    signal_dim: int = 1,
    diagonal_loading: float = 1e-6,
) -> np.ndarray:
    covariance = np.asarray(covariance, dtype=np.complex128)
    covariance = 0.5 * (covariance + covariance.conj().T)

    n_channels = covariance.shape[0]
    trace = float(np.trace(covariance).real)
    if not np.isfinite(trace) or trace <= 0:
        trace = 1.0

    covariance = covariance + (
        diagonal_loading * trace / n_channels
    ) * np.eye(n_channels, dtype=np.complex128)

    _, eigenvectors = np.linalg.eigh(covariance)
    noise_subspace = eigenvectors[:, : n_channels - signal_dim]

    projected = noise_subspace.conj().T @ steering
    denominator = np.sum(np.abs(projected) ** 2, axis=0)
    return 1.0 / np.maximum(denominator, EPS)


def compute_music_predictions(
    root: Path,
    geometry: str,
    split_frame: pd.DataFrame,
) -> pd.DataFrame:
    steering = steering_matrix(
        SCAN_ANGLES,
        POSITIONS_LAMBDA[geometry],
    )

    rows = []
    total = len(split_frame)

    for number, row in enumerate(
        split_frame.itertuples(index=False),
        start=1,
    ):
        covariance_path = resolve_covariance_path(
            root,
            row.filepath,
        )
        covariance = np.load(
            covariance_path,
            allow_pickle=False,
        )

        spectrum = music_spectrum(
            covariance,
            steering,
        )
        music_estimate = float(
            SCAN_ANGLES[int(np.argmax(spectrum))]
        )

        rows.append(
            {
                "geometry": geometry,
                "acquisition_id": row.acquisition_id,
                "segment_index": int(row.segment_index),
                "filepath": row.filepath,
                "angle_true_deg": float(row.angle_deg),
                "angle_music_deg": music_estimate,
            }
        )

        if number % 1000 == 0 or number == total:
            print(
                f"{geometry}: MUSIC {number}/{total} matrices"
            )

    return pd.DataFrame(rows)


def load_rf_predictions(
    path: Path,
    geometry: str,
) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "geometry",
        "acquisition_id",
        "segment_index",
        "filepath",
        "angle_true_deg",
        "angle_pred_deg",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"{path} is missing columns: {sorted(missing)}"
        )

    frame = frame.copy()
    frame["geometry"] = frame["geometry"].astype(str).str.upper()
    frame = frame[frame["geometry"] == geometry]

    return frame[
        [
            "geometry",
            "acquisition_id",
            "segment_index",
            "filepath",
            "angle_true_deg",
            "angle_pred_deg",
        ]
    ].rename(
        columns={"angle_pred_deg": "angle_rf_reg_deg"}
    )


def plot_comparison(
    means: pd.DataFrame,
    output_stem: Path,
) -> None:
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(7.2, 4.2),
        sharex=True,
    )
    fig.subplots_adjust(hspace=0.25, wspace=0.22)

    for column, geometry in enumerate(GEOMETRIES):
        selected = (
            means[means["geometry"] == geometry]
            .sort_values("angle_true_deg")
        )

        axes[0, column].set_title(
            geometry,
            fontsize=FONT_SIZE,
        )

        axes[0, column].plot(
            selected["angle_true_deg"],
            selected["angle_rf_reg_deg"],
            marker="o",
            linestyle="none",
            color="red",
            markersize=4,
            label=r"$\hat{\theta}_{RF-Reg}$",
        )
        axes[0, column].plot(
            selected["angle_true_deg"],
            selected["angle_true_deg"],
            linestyle="--",
            color="black",
            linewidth=1.2,
            label=r"$\theta$",
        )

        axes[1, column].plot(
            selected["angle_true_deg"],
            selected["angle_music_deg"],
            marker="^",
            linestyle="none",
            color="tab:blue",
            markersize=4,
            label=r"$\hat{\theta}_{MUSIC}$",
        )
        axes[1, column].plot(
            selected["angle_true_deg"],
            selected["angle_true_deg"],
            linestyle="--",
            color="black",
            linewidth=1.2,
            label=r"$\theta$",
        )

        for row in range(2):
            axes[row, column].set_xlim(
                ANGLE_MIN,
                ANGLE_MAX,
            )
            axes[row, column].grid(
                True,
                alpha=0.3,
            )
            axes[row, column].tick_params(
                axis="both",
                labelsize=FONT_SIZE,
            )

        axes[0, column].set_ylim(55, 125)
        axes[1, column].set_ylim(20, 160)
        axes[1, column].set_xlabel(
            "True DoA (degrees)"
        )

    axes[0, 0].set_ylabel(
        "(a) RF-Reg\nEstimated DoA (degrees)"
    )
    axes[1, 0].set_ylabel(
        "(b) MUSIC\nEstimated DoA (degrees)"
    )

    axes[0, 0].legend(
        frameon=False,
        loc="upper left",
    )
    axes[1, 0].legend(
        frameon=False,
        loc="upper left",
    )

    fig.savefig(
        output_stem.with_suffix(".png"),
        dpi=600,
        bbox_inches="tight",
    )
    fig.savefig(
        output_stem.with_suffix(".pdf"),
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    args = parse_args()
    root = args.root.resolve()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    all_merged = []

    for geometry in GEOMETRIES:
        split_path = args.splits_root.resolve() / geometry / "test.csv"
        rf_path = (
            args.rf_root.resolve()
            / geometry
            / "predictions_test.csv"
        )
        music_path = (
            output_dir
            / f"{geometry}_music_predictions_test_60_120.csv"
        )

        split_frame = pd.read_csv(split_path)
        split_frame["geometry"] = (
            split_frame["geometry"].astype(str).str.upper()
        )
        split_frame["angle_deg"] = pd.to_numeric(
            split_frame["angle_deg"],
            errors="raise",
        )

        split_frame = split_frame[
            (split_frame["angle_deg"] >= ANGLE_MIN)
            & (split_frame["angle_deg"] <= ANGLE_MAX)
        ].copy()

        if music_path.exists() and not args.overwrite:
            raise FileExistsError("Existing MUSIC output; use a new output directory or explicit --overwrite")
        else:
            music = compute_music_predictions(
                root,
                geometry,
                split_frame,
            )
            music.to_csv(
                music_path,
                index=False,
                encoding="utf-8-sig",
            )

        rf = load_rf_predictions(
            rf_path,
            geometry,
        )
        rf = rf[
            (rf["angle_true_deg"] >= ANGLE_MIN)
            & (rf["angle_true_deg"] <= ANGLE_MAX)
        ].copy()

        merged = rf.merge(
            music,
            on=[
                "geometry",
                "acquisition_id",
                "segment_index",
                "filepath",
                "angle_true_deg",
            ],
            how="inner",
            validate="one_to_one",
        )

        if len(merged) != len(music):
            raise RuntimeError(
                f"{geometry}: RF and MUSIC rows did not match."
            )

        all_merged.append(merged)

    comparison = pd.concat(
        all_merged,
        ignore_index=True,
    )

    comparison.to_csv(
        output_dir / "rfreg_music_predictions_test_60_120.csv",
        index=False,
        encoding="utf-8-sig",
    )

    means = (
        comparison.groupby(
            ["geometry", "angle_true_deg"],
            as_index=False,
        )
        .agg(
            n_matrices=("angle_true_deg", "size"),
            angle_rf_reg_deg=("angle_rf_reg_deg", "mean"),
            angle_music_deg=("angle_music_deg", "mean"),
        )
        .sort_values(
            ["geometry", "angle_true_deg"]
        )
    )

    means.to_csv(
        output_dir / "rfreg_music_mean_by_angle_60_120.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_comparison(
        means,
        output_dir / "DoA_RFReg_MUSIC_3Arrays_60_120",
    )

    print(f"\nOutputs saved in: {output_dir}")


if __name__ == "__main__":
    main()
