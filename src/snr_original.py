#!/usr/bin/env python3
"""
1_audit_snr_all_geometries.py

Auditoría general y no destructiva de calidad de señal para:
- ULA
- NESTED
- COPRIME

Criterio de SNR utilizado:
1. Se calcula el SNR con precisión completa.
2. Se redondea al dB entero más cercano.
3. Se marca como baja calidad cuando:

       SNR_redondeado <= 15 dB

Se conserva también el SNR exacto para trazabilidad.

Además se verifica:
- longitud esperada de 256,000 muestras;
- tipo de dato complejo;
- NaN / Inf;
- amplitud máxima |x|;
- corrupción por |x| > 1.

IMPORTANTE:
- Este script NO elimina archivos.
- Solo audita y genera reportes CSV.

Salidas
-------
outputs/audit_signal_quality/
    signal_quality_all_files.csv
    signal_quality_summary_by_geometry.csv
    signal_quality_snr_le_15_rounded.csv
    signal_quality_corrupted_abs_gt_1.csv
    signal_quality_threshold_comparison.csv

Ejecución
---------
python src\\1_audit_snr_all_geometries.py
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Parámetros
# ============================================================

FS_HZ = 1_024_000.0
N_EXPECTED = 256_000

TONE_NOMINAL_HZ = 150_000.0
SEARCH_HALF_WIDTH_HZ = 2_000.0
TONE_HALF_WIDTH_HZ = 1_000.0

SNR_THRESHOLD_DB = 15.0
SNR_ROUND_DECIMALS = 0

ABS_CORRUPTION_THRESHOLD = 1.0

GEOMETRIES = {
    "ULA": "DOA_data_ULA",
    "NESTED": "DOA_data_Nested",
    "COPRIME": "DOA_data_Coprime",
}

IQ_RE = re.compile(
    r"^IQ_ch(?P<channel>[0-3])_"
    r"(?P<date>\d{8})_"
    r"(?P<time>\d{6})_"
    r"(?P<label>[A-Za-z]+\d+)\.npy$",
    re.IGNORECASE,
)


# ============================================================
# Argumentos
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audita SNR e integridad numérica en ULA, Nested y Coprime."
        )
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Raíz del proyecto.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Por defecto: <root>/outputs/audit_signal_quality",
    )

    return parser.parse_args()


# ============================================================
# Utilidades
# ============================================================

def parse_filename(path: Path) -> dict | None:
    match = IQ_RE.match(path.name)

    if match is None:
        return None

    channel = int(match.group("channel"))
    date = match.group("date")
    time = match.group("time")
    label = match.group("label").upper()

    return {
        "channel": channel,
        "date": date,
        "time": time,
        "label": label,
        "acquisition_id": f"{date}_{time}_{label}",
    }


def parabolic_frequency(
    freq: np.ndarray,
    power: np.ndarray,
    peak_index: int,
) -> float:

    if peak_index <= 0 or peak_index >= len(power) - 1:
        return float(freq[peak_index])

    tiny = np.finfo(np.float64).tiny

    y1 = np.log(power[peak_index - 1] + tiny)
    y2 = np.log(power[peak_index] + tiny)
    y3 = np.log(power[peak_index + 1] + tiny)

    denominator = y1 - 2.0 * y2 + y3

    if abs(denominator) < 1e-30:
        return float(freq[peak_index])

    delta = 0.5 * (y1 - y3) / denominator
    df = freq[1] - freq[0]

    return float(freq[peak_index] + delta * df)


def compute_snr(x: np.ndarray) -> dict:
    """
    Calcula el tono y el SNR usando el registro completo.

    SNR =
        potencia integrada del tono en ±1 kHz
        --------------------------------------
        mediana de bins de ruido × N FFT bins
    """

    x64 = x.astype(np.complex128, copy=False)

    spectrum = np.fft.fftshift(
        np.fft.fft(x64, n=N_EXPECTED)
    )

    power = (
        np.abs(spectrum) ** 2
    ) / (N_EXPECTED ** 2)

    freq = np.fft.fftshift(
        np.fft.fftfreq(
            N_EXPECTED,
            d=1.0 / FS_HZ,
        )
    )

    # --------------------------------------------------------
    # Buscar pico cercano al tono nominal
    # --------------------------------------------------------

    search_mask = (
        np.abs(freq - TONE_NOMINAL_HZ)
        <= SEARCH_HALF_WIDTH_HZ
    )

    search_indices = np.flatnonzero(search_mask)

    if search_indices.size == 0:
        raise RuntimeError("Ventana de búsqueda vacía.")

    peak_index = int(
        search_indices[
            np.argmax(power[search_mask])
        ]
    )

    tone_freq_hz = parabolic_frequency(
        freq,
        power,
        peak_index,
    )

    # --------------------------------------------------------
    # Potencia de tono y ruido
    # --------------------------------------------------------

    tone_mask = (
        np.abs(freq - tone_freq_hz)
        <= TONE_HALF_WIDTH_HZ
    )

    noise_mask = ~tone_mask

    tone_power = float(
        np.sum(power[tone_mask])
    )

    noise_floor_per_bin = float(
        np.median(power[noise_mask])
    )

    noise_power_fullband = (
        noise_floor_per_bin * len(power)
    )

    tiny = np.finfo(np.float64).tiny

    snr_db_exact = 10.0 * np.log10(
        max(tone_power, tiny)
        / max(noise_power_fullband, tiny)
    )

    snr_db_rounded = float(
        np.round(
            snr_db_exact,
            decimals=SNR_ROUND_DECIMALS,
        )
    )

    return {
        "tone_freq_hz": float(tone_freq_hz),
        "frequency_offset_hz": float(
            tone_freq_hz - TONE_NOMINAL_HZ
        ),
        "tone_power": tone_power,
        "noise_floor_per_bin": noise_floor_per_bin,
        "noise_power_fullband": float(
            noise_power_fullband
        ),
        "snr_db_exact": float(snr_db_exact),
        "snr_db_rounded": snr_db_rounded,
        "low_snr_exact_le_15": bool(
            snr_db_exact <= SNR_THRESHOLD_DB
        ),
        "low_snr_rounded_le_15": bool(
            snr_db_rounded <= SNR_THRESHOLD_DB
        ),
    }


# ============================================================
# Análisis de cada archivo
# ============================================================

def analyze_file(
    path: Path,
    geometry: str,
) -> dict:

    meta = parse_filename(path)

    if meta is None:
        return {
            "geometry": geometry,
            "filename": path.name,
            "quality_status": "BAD_FILENAME",
        }

    row = {
        "geometry": geometry,
        "filename": path.name,
        **meta,
        "length": np.nan,
        "dtype": "",
        "has_nan": False,
        "has_inf": False,
        "max_abs": np.nan,
        "corrupted_abs_gt_1": False,
        "fft_resolution_hz": FS_HZ / N_EXPECTED,
        "tone_freq_hz": np.nan,
        "frequency_offset_hz": np.nan,
        "tone_power": np.nan,
        "noise_floor_per_bin": np.nan,
        "noise_power_fullband": np.nan,
        "snr_db_exact": np.nan,
        "snr_db_rounded": np.nan,
        "low_snr_exact_le_15": False,
        "low_snr_rounded_le_15": False,
        "quality_status": "",
    }

    try:
        x = np.load(
            path,
            allow_pickle=False,
        )
    except Exception as exc:
        row["quality_status"] = (
            f"LOAD_ERROR:{type(exc).__name__}"
        )
        return row

    row["length"] = int(x.size)
    row["dtype"] = str(x.dtype)

    # --------------------------------------------------------
    # Validación estructural
    # --------------------------------------------------------

    if x.ndim != 1 or x.size != N_EXPECTED:
        row["quality_status"] = "WRONG_LENGTH"
        return row

    if not np.issubdtype(
        x.dtype,
        np.complexfloating,
    ):
        row["quality_status"] = "NOT_COMPLEX"
        return row

    row["has_nan"] = bool(
        np.isnan(x.real).any()
        or np.isnan(x.imag).any()
    )

    row["has_inf"] = bool(
        np.isinf(x.real).any()
        or np.isinf(x.imag).any()
    )

    if row["has_nan"] or row["has_inf"]:
        row["quality_status"] = "NON_FINITE"
        return row

    row["max_abs"] = float(
        np.max(np.abs(x))
    )

    row["corrupted_abs_gt_1"] = bool(
        row["max_abs"]
        > ABS_CORRUPTION_THRESHOLD
    )

    # --------------------------------------------------------
    # Análisis espectral
    # --------------------------------------------------------

    metrics = compute_snr(x)
    row.update(metrics)

    issues = []

    if row["corrupted_abs_gt_1"]:
        issues.append("ABS_GT_1")

    if row["low_snr_rounded_le_15"]:
        issues.append("SNR_LE_15_ROUNDED")

    row["quality_status"] = (
        "OK"
        if not issues
        else ";".join(issues)
    )

    return row


# ============================================================
# Programa principal
# ============================================================

def main() -> int:
    args = parse_args()

    root = (
        args.root
        .expanduser()
        .resolve()
    )

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else root / "outputs" / "audit_signal_quality"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = []

    print()
    print("=" * 90)
    print("AUDITORÍA GENERAL DE CALIDAD DE SEÑAL")
    print("=" * 90)
    print(
        f"Criterio principal: "
        f"SNR redondeado <= {SNR_THRESHOLD_DB:.0f} dB"
    )
    print()

    for geometry, folder_name in GEOMETRIES.items():

        iq_dir = (
            root
            / folder_name
            / "IQ_samps"
        )

        if not iq_dir.exists():
            print(
                f"[WARNING] No existe {geometry}: "
                f"{iq_dir}"
            )
            continue

        files = sorted(
            iq_dir.glob("IQ_ch*_*.npy")
        )

        print(
            f"{geometry}: {len(files)} files"
        )

        for i, path in enumerate(
            files,
            start=1,
        ):

            rows.append(
                analyze_file(
                    path,
                    geometry,
                )
            )

            if (
                i % 100 == 0
                or i == len(files)
            ):
                print(
                    f"  {i}/{len(files)}"
                )

    if not rows:
        raise RuntimeError(
            "No se encontraron archivos IQ."
        )

    df = pd.DataFrame(rows)

    # --------------------------------------------------------
    # Archivo completo
    # --------------------------------------------------------

    all_csv = (
        output_dir
        / "signal_quality_all_files.csv"
    )

    df.to_csv(
        all_csv,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Baja SNR según criterio redondeado
    # --------------------------------------------------------

    low_snr = df[
        df["low_snr_rounded_le_15"] == True
    ].copy()

    low_snr_csv = (
        output_dir
        / "signal_quality_snr_le_15_rounded.csv"
    )

    low_snr.to_csv(
        low_snr_csv,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Corrupción de amplitud
    # --------------------------------------------------------

    corrupted = df[
        df["corrupted_abs_gt_1"] == True
    ].copy()

    corrupted_csv = (
        output_dir
        / "signal_quality_corrupted_abs_gt_1.csv"
    )

    corrupted.to_csv(
        corrupted_csv,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Resumen por geometría
    # --------------------------------------------------------

    summary_rows = []

    for geometry, group in df.groupby(
        "geometry"
    ):

        snr = pd.to_numeric(
            group["snr_db_exact"],
            errors="coerce",
        )

        offsets = pd.to_numeric(
            group["frequency_offset_hz"],
            errors="coerce",
        )

        valid_snr = snr[np.isfinite(snr)]
        valid_offsets = offsets[
            np.isfinite(offsets)
        ]

        summary_rows.append(
            {
                "geometry": geometry,
                "n_files_analyzed": len(group),
                "n_snr_exact_le_15": int(
                    group[
                        "low_snr_exact_le_15"
                    ].sum()
                ),
                "n_snr_rounded_le_15": int(
                    group[
                        "low_snr_rounded_le_15"
                    ].sum()
                ),
                "n_abs_gt_1": int(
                    group[
                        "corrupted_abs_gt_1"
                    ].sum()
                ),
                "snr_p10_db": float(
                    np.percentile(
                        valid_snr,
                        10,
                    )
                ),
                "snr_median_db": float(
                    np.median(valid_snr)
                ),
                "snr_p90_db": float(
                    np.percentile(
                        valid_snr,
                        90,
                    )
                ),
                "freq_offset_min_hz": float(
                    np.min(valid_offsets)
                ),
                "freq_offset_median_hz": float(
                    np.median(valid_offsets)
                ),
                "freq_offset_max_hz": float(
                    np.max(valid_offsets)
                ),
            }
        )

    summary = pd.DataFrame(
        summary_rows
    )

    summary_csv = (
        output_dir
        / "signal_quality_summary_by_geometry.csv"
    )

    summary.to_csv(
        summary_csv,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Comparación exacto vs redondeado
    # --------------------------------------------------------

    threshold_rows = []

    for geometry, group in df.groupby(
        "geometry"
    ):

        threshold_rows.append(
            {
                "geometry": geometry,
                "criterion": (
                    "SNR exacto <= 15 dB"
                ),
                "n_files": int(
                    group[
                        "low_snr_exact_le_15"
                    ].sum()
                ),
            }
        )

        threshold_rows.append(
            {
                "geometry": geometry,
                "criterion": (
                    "SNR redondeado <= 15 dB"
                ),
                "n_files": int(
                    group[
                        "low_snr_rounded_le_15"
                    ].sum()
                ),
            }
        )

    threshold_comparison = pd.DataFrame(
        threshold_rows
    )

    threshold_csv = (
        output_dir
        / "signal_quality_threshold_comparison.csv"
    )

    threshold_comparison.to_csv(
        threshold_csv,
        index=False,
        encoding="utf-8-sig",
    )

    # ========================================================
    # Consola
    # ========================================================

    print()
    print("SUMMARY")
    print("=" * 110)
    print(
        summary.to_string(index=False)
    )

    print()
    print(
        "Low-SNR counts by geometry/label "
        "(rounded SNR <= 15 dB):"
    )

    if low_snr.empty:
        print("None")
    else:
        print(
            low_snr.groupby(
                ["geometry", "label"]
            )
            .size()
            .rename("n_files")
            .reset_index()
            .to_string(index=False)
        )

    print()
    print(
        "Threshold comparison:"
    )
    print(
        threshold_comparison.to_string(
            index=False
        )
    )

    print()
    print("Saved:")
    print(f"  {all_csv}")
    print(f"  {summary_csv}")
    print(f"  {low_snr_csv}")
    print(f"  {corrupted_csv}")
    print(f"  {threshold_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
