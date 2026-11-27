#!/usr/bin/env python3
"""
Plot MUSIC spectra and RF-Reg estimates for three common angles.

Angles:
    63.43°, 90°, and 116.57°

For each geometry and angle, one test acquisition is selected
deterministically. All covariance matrices from that acquisition are used:

- RF-Reg: mean of the segment-level predictions.
- MUSIC: spectrum computed from the mean covariance matrix.

Run from the project root:

    python src/7_plot_rfreg_music_three_angles.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


GEOMETRIES = ("COPRIME", "NESTED", "ULA")
ANGLES = (63.43, 90.0, 116.57)

POSITIONS_LAMBDA = {
    "COPRIME": np.array([0.0, 1.0, 1.5, 2.0]),
    "NESTED": np.array([0.0, 0.5, 1.0, 2.5]),
    "ULA": np.array([0.0, 0.5, 1.0, 1.5]),
}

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
    covariance = 0.5 * (
        covariance + covariance.conj().T
    )

    n_channels = covariance.shape[0]
    trace = float(np.trace(covariance).real)
    if not np.isfinite(trace) or trace <= 0:
        trace = 1.0

    covariance = covariance + (
        diagonal_loading * trace / n_channels
    ) * np.eye(n_channels, dtype=np.complex128)

    _, eigenvectors = np.linalg.eigh(covariance)
    noise_subspace = eigenvectors[
        :, : n_channels - signal_dim
    ]

    projected = noise_subspace.conj().T @ steering
    denominator = np.sum(
        np.abs(projected) ** 2,
        axis=0,
    )
    return 1.0 / np.maximum(denominator, EPS)


def select_test_acquisition(
    split_frame: pd.DataFrame,
    target_angle: float,
) -> pd.DataFrame:
    selected = split_frame[
        np.isclose(
            split_frame["angle_deg"],
            target_angle,
            atol=0.01,
        )
    ].copy()

    if selected.empty:
        raise ValueError(
            f"No test acquisition found for {target_angle}°."
        )

    acquisition_id = sorted(
        selected["acquisition_id"].astype(str).unique()
    )[0]

    return (
        selected[
            selected["acquisition_id"].astype(str)
            == acquisition_id
        ]
        .sort_values("segment_index")
        .reset_index(drop=True)
    )


def load_mean_covariance(
    root: Path,
    acquisition_rows: pd.DataFrame,
) -> np.ndarray:
    matrices = []

    for stored_path in acquisition_rows["filepath"]:
        covariance_path = resolve_covariance_path(
            root,
            stored_path,
        )
        matrices.append(
            np.load(
                covariance_path,
                allow_pickle=False,
            )
        )

    return np.mean(
        np.stack(matrices, axis=0),
        axis=0,
    )


def mean_rf_prediction(
    predictions: pd.DataFrame,
    acquisition_id: str,
) -> float:
    selected = predictions[
        predictions["acquisition_id"].astype(str)
        == acquisition_id
    ]

    if selected.empty:
        raise ValueError(
            f"RF predictions not found for {acquisition_id}."
        )

    return float(selected["angle_pred_deg"].mean())


def main() -> None:
    args = parse_args()
    root = args.root.resolve()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        len(ANGLES),
        len(GEOMETRIES),
        figsize=(7.2, 4.8),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(
        hspace=0.28,
        wspace=0.18,
        top=0.88,
    )

    fig.supylabel(
    "Normalized spectrum (dB)",
    fontsize=FONT_SIZE,
    x=0.02,
    )
    

    legend = [
        Line2D(
            [0],
            [0],
            color="black",
            linestyle="--",
            linewidth=1.2,
            label=r"$\theta_0$",
        ),
        Line2D(
            [0],
            [0],
            color="tab:blue",
            linestyle=":",
            linewidth=1.6,
            label=r"$\hat{\theta}_{MUSIC}$",
        ),
        Line2D(
            [0],
            [0],
            color="red",
            linestyle="-",
            linewidth=1.6,
            label=r"$\hat{\theta}_{RF-Reg}$",
        ),
    ]

    fig.legend(
        handles=legend,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=FONT_SIZE,
        bbox_to_anchor=(0.5, 0.99),
    )

    selected_rows = []

    for column, geometry in enumerate(GEOMETRIES):
        axes[0, column].set_title(
            geometry,
            fontsize=FONT_SIZE,
        )

        split_path = (
            args.splits_root.resolve() / geometry / "test.csv"
        )
        prediction_path = (
            args.rf_root.resolve()
            / geometry
            / "predictions_test.csv"
        )

        split_frame = pd.read_csv(split_path)
        split_frame["angle_deg"] = pd.to_numeric(
            split_frame["angle_deg"],
            errors="raise",
        )
        split_frame["segment_index"] = pd.to_numeric(
            split_frame["segment_index"],
            errors="raise",
        )

        predictions = pd.read_csv(prediction_path)
        steering = steering_matrix(
            SCAN_ANGLES,
            POSITIONS_LAMBDA[geometry],
        )

        for row, target_angle in enumerate(ANGLES):
            axis = axes[row, column]

            acquisition = select_test_acquisition(
                split_frame,
                target_angle,
            )
            acquisition_id = str(
                acquisition["acquisition_id"].iloc[0]
            )

            mean_covariance = load_mean_covariance(
                root,
                acquisition,
            )
            spectrum = music_spectrum(
                mean_covariance,
                steering,
            )
            spectrum = spectrum / (
                np.max(spectrum) + EPS
            )
            spectrum_db = 10.0 * np.log10(
                spectrum + EPS
            )

            music_estimate = float(
                SCAN_ANGLES[int(np.argmax(spectrum))]
            )
            rf_estimate = mean_rf_prediction(
                predictions,
                acquisition_id,
            )

            axis.plot(
                SCAN_ANGLES,
                spectrum_db,
                color="tab:blue",
                linewidth=1.8,
            )
            axis.axvline(
                target_angle,
                color="black",
                linestyle="--",
                linewidth=1.2,
            )
            axis.axvline(
                music_estimate,
                color="tab:blue",
                linestyle=":",
                linewidth=1.6,
            )
            axis.axvline(
                rf_estimate,
                color="red",
                linestyle="-",
                linewidth=1.6,
            )

            axis.set_xlim(20, 160)
            axis.set_ylim(-12, 0.5)
            axis.grid(True, alpha=0.25)
            axis.tick_params(
                axis="both",
                labelsize=FONT_SIZE,
            )

            if column == 0:
                axis.set_ylabel(
                    f"{target_angle:.2f}°",
                    fontsize=FONT_SIZE,
                )

            if row == len(ANGLES) - 1:
                axis.set_xlabel(
                    "Scan angle (degrees)"
                )

            selected_rows.append(
                {
                    "geometry": geometry,
                    "true_angle_deg": target_angle,
                    "acquisition_id": acquisition_id,
                    "n_segments": len(acquisition),
                    "rf_reg_mean_deg": rf_estimate,
                    "music_peak_deg": music_estimate,
                }
            )

    png_path = (
        output_dir
        / "MUSIC_spectra_RFReg_63p43_90_116p57.png"
    )
    pdf_path = (
        output_dir
        / "MUSIC_spectra_RFReg_63p43_90_116p57.pdf"
    )

    fig.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
    )
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )
    plt.close(fig)

    pd.DataFrame(selected_rows).to_csv(
        output_dir
        / "selected_test_acquisitions_63p43_90_116p57.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Figure saved in: {pdf_path}")
    print(
        "Selection table saved in: "
        f"{output_dir / 'selected_test_acquisitions_63p43_90_116p57.csv'}"
    )


if __name__ == "__main__":
    main()
