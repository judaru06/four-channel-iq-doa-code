#!/usr/bin/env python3
"""
Final evaluation of the Random Forest regression models.

The script reads the prediction files produced by 4_train_rf_regression.py and
creates:

1. Global validation and test metrics.
2. Metrics by acquisition.
3. Metrics by physical DoA angle.
4. Feature-importance figures.
5. Total RMSE comparison among COPRIME, NESTED, and ULA.
6. RMSE-by-angle comparison using all available angles.
7. RMSE-by-angle comparison restricted to angles shared by all geometries.

The script does not train models, create new splits, or remove acquisitions.

Run from the project root:

    python src/5_evaluate_rf_regression.py

Regenerate an existing evaluation:

    python src/5_evaluate_rf_regression.py --overwrite
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


GEOMETRIES = ("COPRIME", "NESTED", "ULA")
SPLITS = ("validation", "test")
ANGLE_ROUND_DECIMALS = 2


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

REQUIRED_PREDICTION_COLUMNS = {
    "geometry",
    "split",
    "label",
    "angle_true_deg",
    "angle_pred_deg",
    "error_deg",
    "abs_error_deg",
    "acquisition_id",
    "timestamp",
    "segment_index",
    "filepath",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate final RF regression outputs."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Project root. Default: current directory.",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="Default: <root>/outputs/rf_regression.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: <results-root>/evaluation.",
    )
    parser.add_argument(
        "--diagnostic-threshold-deg",
        type=float,
        default=28.0,
        help=(
            "Absolute-error threshold used only to flag acquisitions for "
            "diagnostic review. Default: 28 degrees."
        ),
    )
    parser.add_argument(
        "--top-acquisitions",
        type=int,
        default=10,
        help="Number of highest-RMSE acquisitions saved per split.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing evaluation directory.",
    )
    return parser.parse_args()


def resolve_path(
    root: Path,
    value: Path | None,
    default: Path,
) -> Path:
    path = default if value is None else value.expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def prepare_output_directory(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Evaluation outputs already exist in {path}. "
                "Use --overwrite to replace them."
            )
        shutil.rmtree(path)

    path.mkdir(parents=True, exist_ok=True)


def save_figure(
    figure: plt.Figure,
    output_path_without_suffix: Path,
) -> None:
    """Save every article figure as PNG and PDF."""
    figure.savefig(
        output_path_without_suffix.with_suffix(".png"),
        dpi=300,
        bbox_inches="tight",
    )
    figure.savefig(
        output_path_without_suffix.with_suffix(".pdf"),
        bbox_inches="tight",
    )
    plt.close(figure)


def load_predictions(
    path: Path,
    geometry: str,
    split_name: str,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Prediction file not found: {path}")

    frame = pd.read_csv(path)

    missing = sorted(
        REQUIRED_PREDICTION_COLUMNS - set(frame.columns)
    )
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    if frame.empty:
        raise ValueError(f"Prediction file is empty: {path}")

    frame = frame.copy()
    frame["geometry"] = frame["geometry"].astype(str).str.upper()
    frame["split"] = frame["split"].astype(str).str.lower()
    frame["label"] = frame["label"].astype(str).str.upper()
    frame["acquisition_id"] = frame["acquisition_id"].astype(str)
    frame["timestamp"] = frame["timestamp"].astype(str)

    numeric_columns = [
        "angle_true_deg",
        "angle_pred_deg",
        "error_deg",
        "abs_error_deg",
        "segment_index",
    ]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise",
        )

    if set(frame["geometry"].unique()) != {geometry}:
        raise ValueError(
            f"{path} contains an unexpected geometry."
        )

    if set(frame["split"].unique()) != {split_name}:
        raise ValueError(
            f"{path} contains an unexpected split."
        )

    return frame


def calculate_global_metrics(frame: pd.DataFrame) -> dict:
    y_true = frame["angle_true_deg"].to_numpy(dtype=float)
    y_pred = frame["angle_pred_deg"].to_numpy(dtype=float)
    error = y_pred - y_true
    absolute_error = np.abs(error)

    denominator = np.sum(
        (y_true - np.mean(y_true)) ** 2
    )
    r2 = (
        np.nan
        if denominator == 0
        else 1.0 - np.sum(error**2) / denominator
    )

    return {
        "geometry": frame["geometry"].iloc[0],
        "split": frame["split"].iloc[0],
        "n_matrices": int(len(frame)),
        "n_acquisitions": int(
            frame["acquisition_id"].nunique()
        ),
        "n_labels": int(frame["label"].nunique()),
        "n_unique_angles": int(
            frame["angle_true_deg"].nunique()
        ),
        "rmse_deg": float(
            np.sqrt(np.mean(error**2))
        ),
        "mae_deg": float(np.mean(absolute_error)),
        "median_abs_error_deg": float(
            np.median(absolute_error)
        ),
        "max_abs_error_deg": float(
            np.max(absolute_error)
        ),
        "r2": float(r2),
        "within_1deg_pct": float(
            100.0 * np.mean(absolute_error <= 1.0)
        ),
    }


def summarize_by_acquisition(
    frame: pd.DataFrame,
    threshold_deg: float,
) -> pd.DataFrame:
    summary = (
        frame.groupby(
            [
                "geometry",
                "split",
                "acquisition_id",
                "label",
                "angle_true_deg",
                "timestamp",
            ],
            as_index=False,
        )
        .agg(
            n_segments=("abs_error_deg", "size"),
            prediction_mean_deg=("angle_pred_deg", "mean"),
            prediction_median_deg=(
                "angle_pred_deg",
                "median",
            ),
            prediction_std_deg=("angle_pred_deg", "std"),
            mean_error_deg=("error_deg", "mean"),
            mae_deg=("abs_error_deg", "mean"),
            median_abs_error_deg=(
                "abs_error_deg",
                "median",
            ),
            max_abs_error_deg=("abs_error_deg", "max"),
            rmse_deg=(
                "error_deg",
                lambda values: float(
                    np.sqrt(np.mean(np.square(values)))
                ),
            ),
            segments_over_1deg=(
                "abs_error_deg",
                lambda values: int(
                    (values > 1.0).sum()
                ),
            ),
            segments_over_threshold=(
                "abs_error_deg",
                lambda values: int(
                    (values > threshold_deg).sum()
                ),
            ),
        )
    )

    summary["pct_over_1deg"] = (
        100.0
        * summary["segments_over_1deg"]
        / summary["n_segments"]
    )
    summary["pct_over_threshold"] = (
        100.0
        * summary["segments_over_threshold"]
        / summary["n_segments"]
    )
    summary["diagnostic_flag"] = (
        summary["segments_over_threshold"] > 0
    )

    return summary.sort_values(
        "rmse_deg",
        ascending=False,
    ).reset_index(drop=True)


def summarize_by_angle(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    summary = (
        frame.groupby(
            ["geometry", "split", "angle_true_deg"],
            as_index=False,
        )
        .agg(
            n_matrices=("abs_error_deg", "size"),
            n_acquisitions=("acquisition_id", "nunique"),
            prediction_mean_deg=("angle_pred_deg", "mean"),
            prediction_std_deg=("angle_pred_deg", "std"),
            mae_deg=("abs_error_deg", "mean"),
            median_abs_error_deg=(
                "abs_error_deg",
                "median",
            ),
            max_abs_error_deg=("abs_error_deg", "max"),
            rmse_deg=(
                "error_deg",
                lambda values: float(
                    np.sqrt(np.mean(np.square(values)))
                ),
            ),
            within_1deg_pct=(
                "abs_error_deg",
                lambda values: float(
                    100.0 * np.mean(values <= 1.0)
                ),
            ),
        )
        .rename(columns={"angle_true_deg": "angle_deg"})
        .sort_values(["geometry", "split", "angle_deg"])
    )

    summary["angle_key"] = summary["angle_deg"].round(
        ANGLE_ROUND_DECIMALS
    )
    return summary


def load_feature_importance(
    geometry_dir: Path,
    geometry: str,
) -> pd.DataFrame:
    path = geometry_dir / "feature_importance.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Feature-importance file not found: {path}"
        )

    frame = pd.read_csv(path)
    required = {"feature", "importance"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            f"{path} is missing columns: {missing}"
        )

    frame = frame.copy()
    frame["importance"] = pd.to_numeric(
        frame["importance"],
        errors="raise",
    )
    frame["geometry"] = geometry
    return frame[["geometry", "feature", "importance"]]


def plot_mean_prediction_by_angle(
    angle_summary: pd.DataFrame,
    geometry: str,
    split_name: str,
    output_stem: Path,
) -> None:
    selected = angle_summary[
        (angle_summary["geometry"] == geometry)
        & (angle_summary["split"] == split_name)
    ].sort_values("angle_deg")

    figure, axis = plt.subplots(figsize=(7.2, 4.5))
    axis.plot(
        selected["angle_deg"],
        selected["prediction_mean_deg"],
        marker="o",
        linewidth=1.2,
        label="Mean RF prediction",
    )
    axis.plot(
        selected["angle_deg"],
        selected["angle_deg"],
        linestyle="--",
        linewidth=1.2,
        label="Ideal prediction",
    )
    axis.set_xlabel("True DoA (degrees)")
    axis.set_ylabel("Mean predicted DoA (degrees)")
    axis.set_title(
        f"{geometry}: predicted versus true DoA ({split_name})"
    )
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    save_figure(figure, output_stem)


def plot_rmse_by_angle_single_geometry(
    angle_summary: pd.DataFrame,
    geometry: str,
    split_name: str,
    output_stem: Path,
) -> None:
    selected = angle_summary[
        (angle_summary["geometry"] == geometry)
        & (angle_summary["split"] == split_name)
    ].sort_values("angle_deg")

    figure, axis = plt.subplots(figsize=(7.2, 4.0))
    axis.bar(
        selected["angle_deg"].astype(str),
        selected["rmse_deg"],
    )
    axis.set_xlabel("True DoA (degrees)")
    axis.set_ylabel("RMSE (degrees)")
    axis.set_title(
        f"{geometry}: RMSE by angle ({split_name})"
    )
    axis.tick_params(axis="x", rotation=90)
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    save_figure(figure, output_stem)


def plot_feature_importance(
    importance: pd.DataFrame,
    geometry: str,
    output_stem: Path,
) -> None:
    selected = (
        importance[importance["geometry"] == geometry]
        .sort_values("importance", ascending=True)
    )

    figure, axis = plt.subplots(figsize=(7.2, 4.5))
    axis.barh(
        selected["feature"],
        selected["importance"],
    )
    axis.set_xlabel("Feature importance")
    axis.set_ylabel("Covariance feature")
    axis.set_title(
        f"{geometry}: Random Forest feature importance"
    )
    axis.grid(True, axis="x", alpha=0.3)
    figure.tight_layout()
    save_figure(figure, output_stem)


def plot_total_rmse_comparison(
    metrics: pd.DataFrame,
    split_name: str,
    output_stem: Path,
) -> None:
    selected = (
        metrics[metrics["split"] == split_name]
        .set_index("geometry")
        .reindex(GEOMETRIES)
        .reset_index()
    )

    figure, axis = plt.subplots(figsize=(5.2, 3.6))
    bars = axis.bar(
        selected["geometry"],
        selected["rmse_deg"],
    )

    for bar, value in zip(
        bars,
        selected["rmse_deg"],
    ):
        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=FONT_SIZE,
        )

    axis.set_xlabel("Array geometry")
    axis.set_ylabel("Overall RMSE (degrees)")
    axis.set_title(
        f"Overall RMSE comparison ({split_name})"
    )
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    save_figure(figure, output_stem)


def plot_rmse_by_angle_all_geometries(
    angle_summary: pd.DataFrame,
    split_name: str,
    output_stem: Path,
) -> None:
    selected = angle_summary[
        angle_summary["split"] == split_name
    ].copy()

    figure, axis = plt.subplots(figsize=(7.2, 3.8))

    markers = {
        "COPRIME": "o",
        "NESTED": "s",
        "ULA": "^",
    }

    for geometry in GEOMETRIES:
        geometry_data = selected[
            selected["geometry"] == geometry
        ].sort_values("angle_deg")

        axis.plot(
            geometry_data["angle_deg"],
            geometry_data["rmse_deg"],
            marker=markers[geometry],
            linewidth=1.2,
            label=geometry,
        )

    axis.set_xlabel("True DoA (degrees)")
    axis.set_ylabel("RMSE (degrees)")
    axis.set_title(
        f"RMSE by angle for all geometries ({split_name})"
    )
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    save_figure(figure, output_stem)


def common_angle_table(
    angle_summary: pd.DataFrame,
    split_name: str,
) -> pd.DataFrame:
    selected = angle_summary[
        angle_summary["split"] == split_name
    ].copy()

    geometry_counts = (
        selected.groupby("angle_key")["geometry"]
        .nunique()
    )
    common_keys = geometry_counts[
        geometry_counts == len(GEOMETRIES)
    ].index

    common = selected[
        selected["angle_key"].isin(common_keys)
    ].copy()

    return common.sort_values(
        ["angle_key", "geometry"]
    ).reset_index(drop=True)


def plot_rmse_common_angles(
    common_angles: pd.DataFrame,
    split_name: str,
    output_stem: Path,
) -> None:
    if common_angles.empty:
        return

    figure, axis = plt.subplots(figsize=(7.2, 4.0))

    markers = {
        "COPRIME": "o",
        "NESTED": "s",
        "ULA": "^",
    }

    for geometry in GEOMETRIES:
        geometry_data = common_angles[
            common_angles["geometry"] == geometry
        ].sort_values("angle_key")

        axis.plot(
            geometry_data["angle_key"],
            geometry_data["rmse_deg"],
            marker=markers[geometry],
            linewidth=1.2,
            label=geometry,
        )

    axis.set_xlabel("Common true DoA (degrees)")
    axis.set_ylabel("RMSE (degrees)")
    axis.set_title(
        f"RMSE comparison at common angles ({split_name})"
    )
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    save_figure(figure, output_stem)


def main() -> int:
    args = parse_args()

    try:
        if args.diagnostic_threshold_deg <= 0:
            raise ValueError(
                "--diagnostic-threshold-deg must be greater than zero."
            )
        if args.top_acquisitions <= 0:
            raise ValueError(
                "--top-acquisitions must be greater than zero."
            )

        project_root = args.root.expanduser().resolve()
        results_root = resolve_path(
            project_root,
            args.results_root,
            Path("outputs") / "rf_regression",
        )
        output_dir = resolve_path(
            project_root,
            args.output_dir,
            Path("outputs") / "rf_regression" / "evaluation",
        )

        prepare_output_directory(
            output_dir,
            args.overwrite,
        )

        metric_rows: list[dict] = []
        acquisition_summaries: list[pd.DataFrame] = []
        angle_summaries: list[pd.DataFrame] = []
        feature_importances: list[pd.DataFrame] = []

        print("\nRF REGRESSION FINAL EVALUATION")
        print("=" * 80)
        print(f"Results root: {results_root}")
        print(f"Evaluation output: {output_dir}")
        print()

        for geometry in GEOMETRIES:
            geometry_dir = results_root / geometry
            geometry_output = output_dir / geometry
            geometry_output.mkdir(
                parents=True,
                exist_ok=True,
            )

            for split_name in SPLITS:
                predictions = load_predictions(
                    geometry_dir
                    / f"predictions_{split_name}.csv",
                    geometry,
                    split_name,
                )

                metric_rows.append(
                    calculate_global_metrics(predictions)
                )

                acquisition_summary = (
                    summarize_by_acquisition(
                        predictions,
                        args.diagnostic_threshold_deg,
                    )
                )
                acquisition_summaries.append(
                    acquisition_summary
                )
                acquisition_summary.to_csv(
                    geometry_output
                    / f"{split_name}_metrics_by_acquisition.csv",
                    index=False,
                    encoding="utf-8-sig",
                )
                acquisition_summary.head(
                    args.top_acquisitions
                ).to_csv(
                    geometry_output
                    / f"{split_name}_worst_acquisitions.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

                angle_summary = summarize_by_angle(
                    predictions
                )
                angle_summaries.append(angle_summary)
                angle_summary.drop(
                    columns=["angle_key"]
                ).to_csv(
                    geometry_output
                    / f"{split_name}_metrics_by_angle.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

                plot_mean_prediction_by_angle(
                    angle_summary,
                    geometry,
                    split_name,
                    geometry_output
                    / f"mean_prediction_by_angle_{split_name}",
                )
                plot_rmse_by_angle_single_geometry(
                    angle_summary,
                    geometry,
                    split_name,
                    geometry_output
                    / f"rmse_by_angle_{split_name}",
                )

            importance = load_feature_importance(
                geometry_dir,
                geometry,
            )
            feature_importances.append(importance)
            plot_feature_importance(
                importance,
                geometry,
                geometry_output / "feature_importance",
            )

        metrics = pd.DataFrame(metric_rows)
        acquisition_all = pd.concat(
            acquisition_summaries,
            ignore_index=True,
        )
        angle_all = pd.concat(
            angle_summaries,
            ignore_index=True,
        )
        importance_all = pd.concat(
            feature_importances,
            ignore_index=True,
        )

        metrics.to_csv(
            output_dir / "metrics_validation_and_test.csv",
            index=False,
            encoding="utf-8-sig",
        )
        metrics[
            metrics["split"] == "validation"
        ].to_csv(
            output_dir / "validation_metrics_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )
        metrics[
            metrics["split"] == "test"
        ].to_csv(
            output_dir / "test_metrics_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )
        acquisition_all.to_csv(
            output_dir
            / "acquisition_metrics_all_geometries.csv",
            index=False,
            encoding="utf-8-sig",
        )
        angle_all.drop(
            columns=["angle_key"]
        ).to_csv(
            output_dir
            / "angle_metrics_all_geometries.csv",
            index=False,
            encoding="utf-8-sig",
        )
        importance_all.to_csv(
            output_dir
            / "feature_importance_all_geometries.csv",
            index=False,
            encoding="utf-8-sig",
        )

        for split_name in SPLITS:
            split_angle = angle_all[
                angle_all["split"] == split_name
            ].copy()
            split_angle.drop(
                columns=["angle_key"]
            ).to_csv(
                output_dir
                / f"rmse_by_angle_comparison_{split_name}.csv",
                index=False,
                encoding="utf-8-sig",
            )

            common = common_angle_table(
                angle_all,
                split_name,
            )
            common.drop(
                columns=["angle_key"]
            ).to_csv(
                output_dir
                / f"rmse_common_angles_{split_name}.csv",
                index=False,
                encoding="utf-8-sig",
            )

            plot_total_rmse_comparison(
                metrics,
                split_name,
                output_dir
                / f"overall_rmse_comparison_{split_name}",
            )
            plot_rmse_by_angle_all_geometries(
                angle_all,
                split_name,
                output_dir
                / f"rmse_by_angle_all_geometries_{split_name}",
            )
            plot_rmse_common_angles(
                common,
                split_name,
                output_dir
                / f"rmse_common_angles_{split_name}",
            )

        print("VALIDATION SUMMARY")
        print("-" * 80)
        print(
            metrics[
                metrics["split"] == "validation"
            ].to_string(index=False)
        )
        print()
        print("TEST SUMMARY")
        print("-" * 80)
        print(
            metrics[
                metrics["split"] == "test"
            ].to_string(index=False)
        )
        print()
        print(f"Evaluation saved in: {output_dir}")

        return 0

    except Exception as exc:  # noqa: BLE001
        print(
            f"ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
