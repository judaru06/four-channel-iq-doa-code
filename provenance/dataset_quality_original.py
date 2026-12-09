#!/usr/bin/env python3
"""
RF Signal Quality + Dataset Descriptor Report
================================================

Generates two things from a set of measured single-tone IQ captures
(complex .npy files) collected across different sparse-array
configurations (ULA / Nested / Coprime):

  1. Signal/RF quality metrics, computed per file and aggregated per
     channel and per array type:
       - SNR (dB)                   - dominant-tone peak vs noise floor
       - Frequency offset (Hz)      - measured tone freq vs nominal, via
                                       parabolic (sub-bin) peak interpolation
       - RX DC offset (dBc, dBFS)   - X410 residual DC at exactly 0 Hz,
                                       rel. to tone peak (dBc) and rel. to
                                       full scale (dBFS, |x|=1 -> 0 dBFS)
       - TX carrier leakage (dBc)   - B200 LO feedthrough, received at
                                       0 Hz + df (df = TX-RX LO offset)
       - TX image rejection (dB)    - B200 IQ gain/phase imbalance: tone
                                       peak vs its image at -tone_freq + df

  2. A dataset descriptor (JSON + printed summary) following the metadata
     conventions used in RF/DOA dataset papers: sample counts, snapshot
     length, sampling rate, center frequency, array geometry, capture
     date range, distinct capture positions, and SNR range per array type.

  3. A pooled, per-array-type "Table 3" reproduction (see
     build_table3_summary): SNR median [P10, P90], frequency-offset
     median/range/drift (Hz/s), RX DC offset dBFS/dBc per-channel median
     range, TX carrier leakage median, TX image rejection median, and
     inter-channel power spread (median, per acquisition). This
     consolidates every statistic published in the article's dataset
     signal-quality table into this one script, so it is reproducible
     from a single, shared source rather than split across ad hoc
     analyses that weren't kept.

BEFORE RUNNING: edit the CONFIG section below — folder paths, element
counts/spacing, and especially the "Coprime" folder (currently pointed at
the same folder as "Nested", since that's what SNR_outliers_coprime.py
used — confirm/fix this if your coprime captures actually live elsewhere).

2026-12-04 update: added dBFS fields (rx_dc_offset_dbfs, peak_dbfs) using
the |FFT|^2/N^2 full-scale convention from spectrum_compare.py; added an
explicit, documented per-array `exclude_positions` QC rule (Nested/D7,
per the dataset's QC section: 22 acquisitions removed for low SNR); and
added build_table3_summary() to compute the pooled statistics above
directly from the per-file metrics, so this single script is what should
be shared as the source of the dataset's published signal-quality table.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless-safe; figures are saved to disk, not shown
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# ============================== CONFIG ===================================

# Paths are resolved relative to this script's location, so the same code
# works on any machine where the MEGA folder keeps the same layout:
#   Experiment/
#     PerceptiveRadioLab/            <- DATA_ROOT
#     P23204_DOA_DataDriven_IMEC/
#       Python_scripts/              <- SCRIPT_DIR (this file)
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = SCRIPT_DIR.parent.parent / "PerceptiveRadioLab/Processed"

# One entry per array geometry you want to report on. Adjust folder,
# n_elements and element_spacing_m to match your actual hardware setup.
# `exclude_positions` documents a QC exclusion applied before any metric
# is computed (not just a corrupted-sample filter) — currently only the
# Nested array's position D7, which the paper's QC section documents as
# removed for low SNR (22 acquisitions / 88 files).
ARRAY_CONFIGS = [
    dict(
        name="ULA",
        folder=DATA_ROOT / "DOA_data_ULA" / "IQ_samps",
        n_elements=4,
        element_spacing_m=None,   # TODO: fill in, e.g. 0.5 * wavelength
        geometry_note="Uniform linear array, 4 elements",
        exclude_positions=[],
    ),
    dict(
        name="Nested",
        folder=DATA_ROOT / "DOA_data_Nested" / "IQ_samps",
        n_elements=4,
        element_spacing_m=None,   # TODO: fill in (inner/outer spacing)
        geometry_note="Nested array, 4 physical channels",
        exclude_positions=["D7"],  # documented QC exclusion: low SNR (<=15 dB)
    ),

    dict(
        name="Coprime",
        folder=DATA_ROOT / "DOA_data_Coprime" / "IQ_samps",
        n_elements=4,
        element_spacing_m=None,   # TODO: fill in (M, N spacing pair)
        geometry_note="Coprime array, 4 physical channels",
        exclude_positions=[],
    ),
]

ARRAY_TYPE_ORDER = [cfg["name"] for cfg in ARRAY_CONFIGS]  # figures follow this, not alphabetical

FS = 1.024e6          # sample rate, Hz
TONE_FREQ = 150e3     # nominal single-tone frequency, Hz
GLOB_PATTERN = "IQ_ch*.npy"
TONE_GUARD_BINS = 250  # ±1 kHz at 4 Hz/bin: tone skirt (phase noise/drift) is signal, not noise
DC_GUARD_BINS = 5
TONE_SEARCH_HZ = 2000  # search ±this around TONE_FREQ for the actual tone peak
MAX_ABS_SAMPLE = 1.0   # SDR samples are normalized to ±1; above this = corrupt file

OUTPUT_DIR = SCRIPT_DIR / "rf_quality_report"

# ===========================================================================

# ------------------------------ Chart palette -----------------------------
# Fixed categorical order (never cycled/re-ranked) — channel N always gets
# the same slot across every figure. Sequential ramp is used only for the
# SNR heatmap (single hue, light->dark = low->high magnitude).
CAT_SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
             "#e87ba4", "#008300", "#4a3aa7", "#e34948"]  # blue,orange,aqua,yellow,...
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
            "#256abf", "#184f95", "#0d366b"]               # 100->700

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
SURFACE = "#fcfcfb"


def _channel_color(channel: int, all_channels: list[int]) -> str:
    """Fixed categorical color by channel identity (not by sort rank),
    so a channel keeps its color across every figure and every subset."""
    idx = sorted(all_channels).index(channel) % len(CAT_SLOTS)
    return CAT_SLOTS[idx]


def _style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK_MUTED)
    ax.spines["bottom"].set_color(INK_MUTED)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_facecolor(SURFACE)


FILENAME_RE = re.compile(
    r"IQ_ch(?P<ch>\d+)_(?P<date>\d{8})_(?P<time>\d{6})_(?P<pos>.+)\.npy$"
)


def load_iq(path: Path) -> np.ndarray:
    """Load a .npy capture and return a 1-D complex array, regardless of
    whether it was stored as complex, or as a real (N,2) / (2,N) I/Q pair."""
    # Promote to double precision: |FFT|^2 of complex64 captures can
    # overflow float32 to inf, which then poisons the peak interpolation.
    x = np.load(path)
    if np.iscomplexobj(x):
        return x.reshape(-1).astype(np.complex128)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2 and x.shape[1] == 2:
        return x[:, 0] + 1j * x[:, 1]
    if x.ndim == 2 and x.shape[0] == 2:
        return x[0, :] + 1j * x[1, :]
    raise ValueError(f"Unrecognized IQ storage format in {path} "
                      f"(dtype={x.dtype}, shape={x.shape})")


def parse_filename(path: Path):
    m = FILENAME_RE.search(path.name)
    if not m:
        return None
    ts = datetime.strptime(m.group("date") + m.group("time"), "%Y%m%d%H%M%S")
    return dict(channel=int(m.group("ch")), timestamp=ts, position=m.group("pos"))


def parabolic_peak_interp(power: np.ndarray, k: int) -> float:
    """Quadratic interpolation around bin k for a sub-bin peak estimate.
    Returns a fractional bin offset in [-0.5, 0.5]."""
    if k <= 0 or k >= len(power) - 1:
        return 0.0
    y0, y1, y2 = power[k - 1], power[k], power[k + 1]
    if not np.all(np.isfinite([y0, y1, y2])):
        return 0.0
    denom = (y0 - 2 * y1 + y2)
    if denom == 0:
        return 0.0
    return 0.5 * (y0 - y2) / denom


def guard_slice(center: int, guard: int, n: int) -> slice:
    """Guard-band slice around `center`, safely clipped so a small/edge
    `center` never wraps around via a negative start index."""
    lo = max(0, center - guard)
    hi = min(n, center + guard + 1)
    return slice(lo, hi)


def rf_quality_metrics(iq: np.ndarray, fs: float, tone_freq: float,
                        tone_guard_bins: int = 3, dc_guard_bins: int = 5,
                        tone_search_hz: float = 2000.0,
                        spur_guard_bins: int = 3) -> dict:
    N = len(iq)
    spectrum = np.fft.fftshift(np.fft.fft(iq))
    power = np.abs(spectrum) ** 2
    freqs = np.fft.fftshift(np.fft.fftfreq(N, d=1 / fs))
    bin_hz = fs / N

    # The received tone sits a few hundred Hz off nominal (LO offset between
    # TX and RX), i.e. ~100 bins away at 4 Hz/bin. Locate the actual peak
    # within ±tone_search_hz instead of assuming the nominal bin, otherwise
    # the "signal" is read from an empty bin and the tone lands in "noise".
    search = np.flatnonzero(np.abs(freqs - tone_freq) <= tone_search_hz)
    tone_bin = int(search[np.argmax(power[search])])
    dc_bin = int(np.argmin(np.abs(freqs)))

    # The whole TX spectrum arrives shifted by the same TX-RX LO offset df,
    # so the B200's own spurs sit at their nominal frequency + df:
    #   carrier (LO) leakage at 0 + df, IQ image at -tone_freq + df.
    # (An RX-side image would instead sit at -(tone_freq + df); the measured
    # image is the TX one, which is ~40 dB stronger.)
    df_hz = freqs[tone_bin] - tone_freq
    tx_lo_bin = int(np.argmin(np.abs(freqs - df_hz)))
    tx_image_bin = int(np.argmin(np.abs(freqs - (df_hz - tone_freq))))

    sig_slice = guard_slice(tone_bin, tone_guard_bins, N)
    dc_slice = guard_slice(dc_bin, dc_guard_bins, N)
    tx_lo_slice = guard_slice(tx_lo_bin, spur_guard_bins, N)
    img_slice = guard_slice(tx_image_bin, spur_guard_bins, N)

    exclude_mask = np.zeros(N, dtype=bool)
    exclude_mask[sig_slice] = True
    exclude_mask[dc_slice] = True
    noise_mask = ~exclude_mask

    # Median-based noise floor: robust to discrete spurs (image, harmonics,
    # LO leakage) that would inflate a mean. For exponentially distributed
    # noise-bin power, mean = median / ln 2.
    p_noise_bin = (float(np.median(power[noise_mask])) / np.log(2)
                   if noise_mask.any() else np.nan)
    p_peak = float(np.max(power[sig_slice]))
    # RX DC: only bin 0 Hz itself. With |df| small (Coprime reaches ~0 Hz)
    # the TX carrier leakage can fall inside dc_slice, so exclude its bins.
    dc_bins = np.arange(dc_slice.start, dc_slice.stop)
    dc_bins = dc_bins[(dc_bins < tx_lo_slice.start) | (dc_bins >= tx_lo_slice.stop)]
    p_dc = float(power[dc_bin]) if dc_bin in dc_bins else np.nan
    p_tx_lo = float(np.max(power[tx_lo_slice]))
    p_image = float(np.max(power[img_slice]))

    # SNR over the full sampled bandwidth (fs): tone power integrated over
    # its guard band (noise contribution removed) vs total noise in N bins.
    # A peak-bin / noise-bin ratio would instead scale with N (+10log10 N).
    n_sig_bins = sig_slice.stop - sig_slice.start
    p_signal = float(np.sum(power[sig_slice])) - n_sig_bins * p_noise_bin
    p_noise_total = p_noise_bin * N
    snr_db = (10 * np.log10(p_signal / p_noise_total)
              if p_signal > 0 and p_noise_total > 0 else np.nan)
    rx_dc_offset_dbc = 10 * np.log10(p_dc / p_peak) if p_peak > 0 else np.nan
    tx_carrier_leakage_dbc = 10 * np.log10(p_tx_lo / p_peak) if p_peak > 0 else np.nan
    tx_image_rejection_db = 10 * np.log10(p_peak / p_image) if p_image > 0 else np.nan

    # Full-scale (dBFS) variants: P_dBFS = 10*log10(|FFT|^2 / N^2), so a
    # full-scale (|x| = 1) complex tone peaks at 0 dBFS. This is the same
    # normalization convention used in spectrum_compare.py, and is needed
    # to report absolute levels (e.g. Rx DC offset, inter-channel power
    # spread) independent of the dBc metrics above, which are all relative
    # to this file's own tone peak.
    peak_dbfs = 10 * np.log10(p_peak / N ** 2) if p_peak > 0 else np.nan
    rx_dc_offset_dbfs = 10 * np.log10(p_dc / N ** 2) if p_dc > 0 else np.nan

    frac_offset = parabolic_peak_interp(power, tone_bin)
    measured_freq = freqs[tone_bin] + frac_offset * bin_hz
    freq_offset_hz = measured_freq - tone_freq

    return dict(
        snr_db=snr_db,
        freq_offset_hz=freq_offset_hz,
        rx_dc_offset_dbc=rx_dc_offset_dbc,
        tx_carrier_leakage_dbc=tx_carrier_leakage_dbc,
        tx_image_rejection_db=tx_image_rejection_db,
        peak_dbfs=peak_dbfs,
        rx_dc_offset_dbfs=rx_dc_offset_dbfs,
        n_samples=N,
    )


# Named quantile helpers so pandas' groupby summary gets readable column
# names (p10 / p25 / p75 / p90) instead of "<lambda_0>" / "<lambda_1>".
def p10(s):
    return s.quantile(0.10)


def p25(s):
    return s.quantile(0.25)


def p75(s):
    return s.quantile(0.75)


def p90(s):
    return s.quantile(0.90)


p10.__name__ = "p10"
p25.__name__ = "p25"
p75.__name__ = "p75"
p90.__name__ = "p90"


def make_snr_boxplot(df: pd.DataFrame, figures_dir: Path):
    """SNR distribution per channel, one panel per array type (small
    multiples) — the right form for 'compare a distribution across
    categories', and it keeps the outlier low-SNR files visible."""
    present = set(df["array_type"])
    array_types = [a for a in ARRAY_TYPE_ORDER if a in present]
    all_channels = sorted(df["channel"].unique())
    n = len(array_types)

    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.2), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, atype in zip(axes, array_types):
        sub = df[df["array_type"] == atype]
        data, colors, labels = [], [], []
        for ch in all_channels:
            vals = sub.loc[sub["channel"] == ch, "snr_db"].dropna()
            if vals.empty:
                continue
            data.append(vals.values)
            colors.append(_channel_color(ch, all_channels))
            labels.append(f"Ch{ch}")

        bp = ax.boxplot(data, patch_artist=True, widths=0.55,
                         medianprops=dict(color=INK_PRIMARY, linewidth=1.5),
                         whiskerprops=dict(color=INK_SECONDARY, linewidth=1),
                         capprops=dict(color=INK_SECONDARY, linewidth=1),
                         flierprops=dict(marker="o", markersize=3,
                                          markerfacecolor=INK_MUTED,
                                          markeredgecolor="none", alpha=0.6))
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.85)
            patch.set_edgecolor(SURFACE)
            patch.set_linewidth(1.5)

        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels)
        ax.set_title(atype, color=INK_PRIMARY, fontsize=11, fontweight="bold")
        _style_axes(ax)

    axes[0].set_ylabel("SNR (dB)", color=INK_SECONDARY, fontsize=10)
    fig.suptitle("SNR distribution by channel and array type",
                 color=INK_PRIMARY, fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    out = figures_dir / "snr_distribution_boxplot.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out


def make_metric_bars(summary: pd.DataFrame, figures_dir: Path):
    """Grouped bar chart (mean +/- std) per metric, one subplot per metric
    (never a dual axis) — x = array type, bars = channel (fixed color)."""
    metrics = [
        ("snr_db", "SNR (dB)"),
        ("freq_offset_hz", "Frequency offset (Hz)"),
        ("rx_dc_offset_dbc", "RX (X410) DC offset (dBc)"),
        ("tx_carrier_leakage_dbc", "TX (B200) carrier leakage (dBc)"),
        ("tx_image_rejection_db", "TX (B200) image rejection (dB)"),
    ]
    present = set(summary["array_type"])
    array_types = [a for a in ARRAY_TYPE_ORDER if a in present]
    all_channels = sorted(summary["channel"].unique())
    n_ch = len(all_channels)
    x = np.arange(len(array_types))
    width = 0.8 / max(n_ch, 1)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()
    for ax in axes[len(metrics):]:
        ax.set_visible(False)

    for ax, (col, label) in zip(axes, metrics):
        for i, ch in enumerate(all_channels):
            sub = summary[summary["channel"] == ch].set_index("array_type")
            means = [sub[f"{col}_mean"].get(a, np.nan) for a in array_types]
            stds = [sub[f"{col}_std"].get(a, 0.0) for a in array_types]
            offset = (i - (n_ch - 1) / 2) * width
            ax.bar(x + offset, means, width=width * 0.9,
                   yerr=stds, capsize=2, color=_channel_color(ch, all_channels),
                   edgecolor=SURFACE, linewidth=1, label=f"Ch{ch}",
                   error_kw=dict(ecolor=INK_MUTED, elinewidth=1))
        ax.set_xticks(x)
        ax.set_xticklabels(array_types)
        ax.set_title(label, color=INK_PRIMARY, fontsize=10, fontweight="bold")
        _style_axes(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=n_ch,
               frameon=False, bbox_to_anchor=(0.5, 1.02),
               labelcolor=INK_SECONDARY, fontsize=9)
    fig.suptitle("RF quality metrics — mean ± std by channel and array type",
                 color=INK_PRIMARY, fontsize=13, fontweight="bold", y=1.06)
    fig.tight_layout()
    out = figures_dir / "rf_quality_metric_bars.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out


def make_snr_heatmap(summary: pd.DataFrame, figures_dir: Path):
    """Mean SNR as a small grid (array type x channel) — sequential single
    hue, light->dark = low->high, per the 'compare magnitude' color rule."""
    present = set(summary["array_type"])
    array_types = [a for a in ARRAY_TYPE_ORDER if a in present]
    all_channels = sorted(summary["channel"].unique())
    grid = np.full((len(array_types), len(all_channels)), np.nan)
    for i, atype in enumerate(array_types):
        for j, ch in enumerate(all_channels):
            row = summary[(summary["array_type"] == atype) & (summary["channel"] == ch)]
            if not row.empty:
                grid[i, j] = row["snr_db_mean"].iloc[0]

    cmap = mcolors.LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    fig, ax = plt.subplots(figsize=(1.6 * len(all_channels) + 2, 1.2 * len(array_types) + 1.5))
    im = ax.imshow(grid, cmap=cmap, aspect="auto")

    ax.set_xticks(range(len(all_channels)))
    ax.set_xticklabels([f"Ch{c}" for c in all_channels], color=INK_SECONDARY)
    ax.set_yticks(range(len(array_types)))
    ax.set_yticklabels(array_types, color=INK_SECONDARY)
    ax.set_xticks(np.arange(-0.5, len(all_channels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(array_types), 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=3)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    vmin, vmax = np.nanmin(grid), np.nanmax(grid)
    mid = (vmin + vmax) / 2 if np.isfinite(vmin) and np.isfinite(vmax) else 0
    for i in range(len(array_types)):
        for j in range(len(all_channels)):
            val = grid[i, j]
            if np.isnan(val):
                continue
            text_color = "#ffffff" if val > mid else INK_PRIMARY
            ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                    color=text_color, fontsize=10, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Mean SNR (dB)", color=INK_SECONDARY, fontsize=9)
    cbar.ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    cbar.outline.set_visible(False)

    ax.set_title("Mean SNR by array type and channel",
                 color=INK_PRIMARY, fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = figures_dir / "snr_heatmap.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out


def make_figures(df: pd.DataFrame, summary: pd.DataFrame, output_dir: Path) -> list[Path]:
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        make_snr_boxplot(df, figures_dir),
        make_metric_bars(summary, figures_dir),
        make_snr_heatmap(summary, figures_dir),
    ]
    return paths


def build_table3_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Pooled, per-array-type statistics matching the dataset-descriptor
    article's signal-quality table: SNR median [P10, P90], frequency-offset
    median/range/drift (Hz/s, linear fit vs. elapsed capture time within
    the array's session), RX DC offset per-channel median range (dBFS and
    dBc), TX carrier leakage median, TX image rejection median, and the
    inter-channel power spread (median across acquisitions, each acquisition
    grouped by array type + position + timestamp across its four channels).

    `df` should already reflect the QC exclusions applied in build_report
    (corrupted-sample filter + `exclude_positions`), so every row here is a
    released, valid file.
    """
    df = df.copy()
    df["acq_key"] = (df["array_type"].astype(str) + "|" + df["position"].astype(str)
                      + "|" + df["timestamp"].astype(str))

    rows = []
    for atype in ARRAY_TYPE_ORDER:
        sub = df[df["array_type"] == atype]
        if sub.empty:
            continue

        snr = sub["snr_db"].dropna()
        fo = sub["freq_offset_hz"].dropna()

        t0 = sub["timestamp"].min()
        elapsed = (sub["timestamp"] - t0).dt.total_seconds().values
        fo_vals = sub["freq_offset_hz"].values
        mask = np.isfinite(fo_vals) & np.isfinite(elapsed)
        drift_hz_per_s = (float(np.polyfit(elapsed[mask], fo_vals[mask], 1)[0])
                           if mask.sum() > 1 else np.nan)

        dc_dbfs_by_ch = sub.groupby("channel")["rx_dc_offset_dbfs"].median()
        dc_dbc_by_ch = sub.groupby("channel")["rx_dc_offset_dbc"].median()

        spreads = (sub.groupby("acq_key")["peak_dbfs"]
                    .agg(lambda s: s.max() - s.min() if len(s) > 1 else np.nan)
                    .dropna())

        rows.append(dict(
            array_type=atype,
            n_files=int(len(sub)),
            n_acquisitions=int(len(spreads)),
            snr_db_median=float(snr.median()) if len(snr) else np.nan,
            snr_db_p10=float(snr.quantile(0.10)) if len(snr) else np.nan,
            snr_db_p90=float(snr.quantile(0.90)) if len(snr) else np.nan,
            freq_offset_hz_median=float(fo.median()) if len(fo) else np.nan,
            freq_offset_hz_min=float(fo.min()) if len(fo) else np.nan,
            freq_offset_hz_max=float(fo.max()) if len(fo) else np.nan,
            drift_hz_per_s=drift_hz_per_s,
            rx_dc_offset_dbfs_min=float(dc_dbfs_by_ch.min()) if len(dc_dbfs_by_ch) else np.nan,
            rx_dc_offset_dbfs_max=float(dc_dbfs_by_ch.max()) if len(dc_dbfs_by_ch) else np.nan,
            rx_dc_offset_dbc_min=float(dc_dbc_by_ch.min()) if len(dc_dbc_by_ch) else np.nan,
            rx_dc_offset_dbc_max=float(dc_dbc_by_ch.max()) if len(dc_dbc_by_ch) else np.nan,
            tx_carrier_leakage_dbc_median=float(sub["tx_carrier_leakage_dbc"].median()),
            tx_image_rejection_db_median=float(sub["tx_image_rejection_db"].median()),
            inter_channel_spread_db_median=float(spreads.median()) if len(spreads) else np.nan,
        ))

    return pd.DataFrame(rows)


def build_report():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for cfg in ARRAY_CONFIGS:
        folder = cfg["folder"]
        files = sorted(folder.glob(GLOB_PATTERN))
        if not files:
            print(f"[WARN] No files found for array '{cfg['name']}' in {folder}")
            continue
        exclude_positions = set(cfg.get("exclude_positions", []))
        n_excluded_position = 0
        for f in files:
            meta = parse_filename(f)
            if meta is None:
                print(f"[WARN] Skipping unparseable filename: {f.name}")
                continue
            if meta["position"] in exclude_positions:
                n_excluded_position += 1
                continue
            try:
                iq = load_iq(f)
            except Exception as e:
                print(f"[WARN] Failed to load {f.name}: {e}")
                continue
            n_bad = int(np.count_nonzero(~np.isfinite(iq)))
            if n_bad:
                print(f"[WARN] Skipping {f.name}: {n_bad}/{len(iq)} "
                      f"non-finite (NaN/inf) samples")
                continue
            max_abs = float(np.max(np.abs(iq)))
            if max_abs > MAX_ABS_SAMPLE:
                print(f"[WARN] Skipping {f.name}: max|x|={max_abs:.3g} exceeds "
                      f"full scale ({MAX_ABS_SAMPLE}) — corrupted capture")
                continue
            metrics = rf_quality_metrics(iq, FS, TONE_FREQ, TONE_GUARD_BINS,
                                         DC_GUARD_BINS, TONE_SEARCH_HZ)
            rows.append(dict(
                array_type=cfg["name"],
                channel=meta["channel"],
                position=meta["position"],
                timestamp=meta["timestamp"],
                file=f.name,
                **metrics,
            ))
        if n_excluded_position:
            print(f"[QC] {cfg['name']}: excluded {n_excluded_position} files at "
                  f"position(s) {sorted(exclude_positions)} "
                  f"(documented low-SNR exclusion, see dataset QC section)")

    if not rows:
        raise RuntimeError(
            "No files were successfully processed across any array config. "
            "Check ARRAY_CONFIGS folder paths and GLOB_PATTERN."
        )

    df = pd.DataFrame(rows)

    per_file_csv = OUTPUT_DIR / "rf_quality_per_file.csv"
    df.to_csv(per_file_csv, index=False)

    metric_cols = ["snr_db", "freq_offset_hz", "rx_dc_offset_dbc",
                   "tx_carrier_leakage_dbc", "tx_image_rejection_db"]
    summary = (
        df.groupby(["array_type", "channel"])[metric_cols]
        .agg(["mean", "std", "min", "max", p10, p25, p75, p90])
    )
    summary.columns = ["_".join(col) for col in summary.columns]
    summary = summary.reset_index()

    summary_csv = OUTPUT_DIR / "rf_quality_summary_by_channel.csv"
    summary.to_csv(summary_csv, index=False)

    print("\n=== RF Signal Quality — per array type / channel ===")
    with pd.option_context("display.width", 160, "display.max_columns", None):
        print(summary.to_string(index=False))

    # ---------------- Table 3 reproduction ----------------
    table3 = build_table3_summary(df)
    table3_csv = OUTPUT_DIR / "table3_summary.csv"
    table3.to_csv(table3_csv, index=False)

    print("\n=== Table 3 reproduction (pooled per-array-type statistics) ===")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table3.to_string(index=False))

    # ---------------- Dataset descriptor ----------------
    descriptor = dict(
        generated_at=datetime.now().isoformat(timespec="seconds"),
        sampling_rate_hz=FS,
        nominal_tone_freq_hz=TONE_FREQ,
        iq_samples_per_snapshot=int(df["n_samples"].mode().iloc[0]),
        snapshot_length_consistent=bool(df["n_samples"].nunique() == 1),
        total_files=int(len(df)),
        capture_date_range=[
            df["timestamp"].min().isoformat(),
            df["timestamp"].max().isoformat(),
        ],
        array_configs=[],
    )

    for cfg in ARRAY_CONFIGS:
        sub = df[df["array_type"] == cfg["name"]]
        if sub.empty:
            continue
        descriptor["array_configs"].append(dict(
            name=cfg["name"],
            n_elements=cfg["n_elements"],
            element_spacing_m=cfg["element_spacing_m"],
            geometry_note=cfg["geometry_note"],
            folder=str(cfg["folder"]),
            exclude_positions=sorted(cfg.get("exclude_positions", [])),
            n_files=int(len(sub)),
            channels_present=sorted(sub["channel"].unique().tolist()),
            n_positions=int(sub["position"].nunique()),
            positions=sorted(sub["position"].unique().tolist()),
            snr_db_range=[float(sub["snr_db"].min()), float(sub["snr_db"].max())],
            snr_db_median=float(sub["snr_db"].median()),
        ))

    descriptor_path = OUTPUT_DIR / "dataset_descriptor.json"
    with open(descriptor_path, "w") as fh:
        json.dump(descriptor, fh, indent=2, default=str)

    print(f"\n=== Dataset descriptor ===")
    print(json.dumps(descriptor, indent=2, default=str))

    # ---------------- Figures ----------------
    figure_paths = make_figures(df, summary, OUTPUT_DIR)

    print(f"\nPer-file metrics:    {per_file_csv.resolve()}")
    print(f"Per-channel summary: {summary_csv.resolve()}")
    print(f"Table 3 reproduction:{table3_csv.resolve()}")
    print(f"Dataset descriptor:  {descriptor_path.resolve()}")
    print("Figures:")
    for p in figure_paths:
        print(f"  {p.resolve()}")

    return df, summary, table3, descriptor


if __name__ == "__main__":
    build_report()
