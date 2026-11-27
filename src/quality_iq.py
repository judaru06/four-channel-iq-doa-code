#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Metrología reproducible por IQ del release final MDPI Data.

SNR y frequency offset replican el algoritmo de
snr_original.py del repositorio proporcionado.
DC offset se define explícitamente como media compleja de las muestras IQ crudas.

No altera archivos de entrada y no realiza ninguna corrección de fase o DC.
Solo procesa archivos listados en el file_inventory.csv FINAL (3800 filas).
Requisitos: Python 3.9+ y NumPy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

FS_HZ = 1_024_000.0
N_EXPECTED = 256_000
TONE_NOMINAL_HZ = 150_000.0
SEARCH_HALF_WIDTH_HZ = 2_000.0
TONE_HALF_WIDTH_HZ = 1_000.0
NUMERIC_TINY = np.finfo(np.float64).tiny

GEOMETRIES = {
    "COPRIME": ("DOA_data_Coprime", 1456, 364),
    "NESTED": ("DOA_data_Nested", 1356, 339),
    "ULA": ("DOA_data_ULA", 988, 247),
}
FILE_RE = re.compile(
    r"^IQ_ch(?P<channel>[0-3])_(?P<date>\d{8})_"
    r"(?P<time>\d{6})_(?P<label>[A-D]\d)\.npy$", re.IGNORECASE
)

COLUMNS = [
    "geometry", "filename", "acquisition_id", "label", "channel", "relative_path",
    "n_samples", "dtype", "quality_status", "max_abs", "mean_power",
    "tone_freq_hz", "frequency_offset_hz", "tone_power", "noise_floor_per_bin",
    "noise_power_fullband", "snr_db_exact", "snr_db_rounded",
    "dc_i_mean", "dc_q_mean", "dc_amplitude", "dc_power",
    "dc_level_db_relative_to_unit_amplitude", "dc_to_tone_dbc",
    "dc_to_total_power_db", "low_snr_rounded_le_15",
]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parabolic_frequency(frequencies: np.ndarray, power: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= power.size - 1:
        return float(frequencies[idx])
    # Es exactamente la interpolación usada en el auditor SNR previo.
    y1, y2, y3 = np.log(power[idx-1:idx+2] + NUMERIC_TINY)
    denominator = y1 - 2.0*y2 + y3
    if abs(denominator) < 1e-30:
        return float(frequencies[idx])
    delta = 0.5 * (y1-y3) / denominator
    return float(frequencies[idx] + delta * (frequencies[1] - frequencies[0]))


def analyze_iq(path: Path, geometry: str, meta: dict, freq: np.ndarray) -> dict:
    x = np.load(path, allow_pickle=False)
    if x.ndim != 1 or x.size != N_EXPECTED:
        raise ValueError(f"dimensiones incorrectas: {x.shape} (esperado: (256000,))")
    if x.dtype != np.dtype("complex64"):
        raise ValueError(f"dtype inesperado: {x.dtype} (esperado: complex64)")
    if not np.isfinite(x).all():
        raise ValueError("NaN o Inf en IQ")
    x64 = x.astype(np.complex128, copy=False)
    max_abs = float(np.max(np.abs(x64)))
    total_power = float(np.mean(np.abs(x64)**2))
    dc = complex(np.mean(x64))  # I + j Q: sesgo DC del IQ ORIGINAL.
    dc_amp = float(abs(dc))
    dc_power = float(dc_amp**2)

    spectrum = np.fft.fftshift(np.fft.fft(x64, n=N_EXPECTED))
    power = (np.abs(spectrum)**2) / (N_EXPECTED**2)
    search = np.abs(freq - TONE_NOMINAL_HZ) <= SEARCH_HALF_WIDTH_HZ
    inds = np.flatnonzero(search)
    peak = int(inds[np.argmax(power[search])])
    tone_freq = parabolic_frequency(freq, power, peak)
    tone_mask = np.abs(freq - tone_freq) <= TONE_HALF_WIDTH_HZ
    tone_power = float(np.sum(power[tone_mask]))
    noise_floor = float(np.median(power[~tone_mask]))
    noise_power = float(noise_floor * len(power))
    snr = float(10.0 * np.log10(max(tone_power, NUMERIC_TINY) /
                                    max(noise_power, NUMERIC_TINY)))
    row = {
        "geometry": geometry,
        "filename": path.name,
        "acquisition_id": meta["acquisition_id"],
        "label": meta["label"],
        "channel": meta["channel"],
        "relative_path": (Path(GEOMETRIES[geometry][0]) / "IQ_samps" / path.name).as_posix(),
        "n_samples": int(x.size),
        "dtype": str(x.dtype),
        "quality_status": "OK" if max_abs <= 1.0 else "ABS_GT_1",
        "max_abs": max_abs,
        "mean_power": total_power,
        "tone_freq_hz": tone_freq,
        "frequency_offset_hz": float(tone_freq - TONE_NOMINAL_HZ),
        "tone_power": tone_power,
        "noise_floor_per_bin": noise_floor,
        "noise_power_fullband": noise_power,
        "snr_db_exact": snr,
        "snr_db_rounded": float(np.round(snr, decimals=0)),
        "dc_i_mean": float(dc.real),
        "dc_q_mean": float(dc.imag),
        "dc_amplitude": dc_amp,
        "dc_power": dc_power,
        # No se llama dBFS porque la escala de ADC/normalización no está documentada.
        "dc_level_db_relative_to_unit_amplitude": float(20*np.log10(max(dc_amp, NUMERIC_TINY))),
        "dc_to_tone_dbc": float(10*np.log10(max(dc_power, NUMERIC_TINY) /
                                           max(tone_power, NUMERIC_TINY))),
        "dc_to_total_power_db": float(10*np.log10(max(dc_power, NUMERIC_TINY) /
                                               max(total_power, NUMERIC_TINY))),
        "low_snr_rounded_le_15": bool(np.round(snr, decimals=0) <= 15),
    }
    return row


def read_final_inventory(root: Path, inventory: Path) -> list:
    if not inventory.is_file():
        raise FileNotFoundError(f"No se encontró el inventario final: {inventory}")
    pairs = set()
    acqs = defaultdict(set)
    counts = Counter()
    entries = []
    with inventory.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"geometry", "filename"}.issubset(set(reader.fieldnames or [])):
            raise ValueError("Se requieren columnas geometry y filename en el inventario")
        for line, rec in enumerate(reader, 2):
            geom = (rec["geometry"] or "").upper().strip()
            filename = (rec["filename"] or "").strip()
            if geom not in GEOMETRIES:
                raise ValueError(f"Fila {line}: geometría desconocida {geom!r}")
            m = FILE_RE.fullmatch(filename)
            if not m:
                raise ValueError(f"Fila {line}: nombre de IQ inesperado: {filename!r}")
            key = (geom, filename)
            if key in pairs:
                raise ValueError(f"Archivo repetido en inventario: {key}")
            pairs.add(key)
            meta = m.groupdict()
            meta["channel"] = int(meta["channel"])
            meta["label"] = meta["label"].upper()
            meta["acquisition_id"] = f"{meta['date']}_{meta['time']}_{meta['label']}"
            counts[geom] += 1
            acqs[(geom, meta["acquisition_id"])].add(meta["channel"])
            path = root / GEOMETRIES[geom][0] / "IQ_samps" / filename
            entries.append((geom, path, meta))
    if len(entries) != 3800 or len(acqs) != 950:
        raise ValueError(f"Inventario no final: {len(entries)} archivos / {len(acqs)} adquisiciones; "
                         "se requieren 3800 / 950. NO usar el inventario histórico de 3888 archivos.")
    for geom, (_, expected_files, expected_acqs) in GEOMETRIES.items():
        count_acqs = sum(g == geom for g, _ in acqs)
        if counts[geom] != expected_files or count_acqs != expected_acqs:
            raise ValueError(f"{geom}: inventario {counts[geom]} archivos/{count_acqs} adquisiciones; "
                             f"esperados {expected_files}/{expected_acqs}")
    for (geom, aid), channels in acqs.items():
        if channels != {0, 1, 2, 3}:
            raise ValueError(f"Adquisición incompleta: {geom}/{aid}: {channels}")
    if any(g == "NESTED" and m["label"] == "D7" for g, _, m in entries):
        raise ValueError("Inventario Nested incluye D7, que fue excluido del release final")
    absent = [str(p) for _, p, _ in entries if not p.is_file()]
    if absent:
        raise FileNotFoundError(f"Faltan {len(absent)} archivos del inventario, ejemplos: {absent[:5]}")
    return sorted(entries, key=lambda item: (item[0], item[1].name))


def qstat(values):
    a = np.asarray(values, dtype=float)
    return {"median": float(np.median(a)), "p10": float(np.percentile(a, 10)),
            "p90": float(np.percentile(a, 90)), "min": float(np.min(a)),
            "max": float(np.max(a))}


def make_summaries(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    by_geom = defaultdict(list)
    by_acq = defaultdict(list)
    for row in rows:
        by_geom[row["geometry"]].append(row)
        by_acq[(row["geometry"], row["acquisition_id"])].append(row)
    aggregate = []
    for geom in ("ULA", "NESTED", "COPRIME"):
        grp = by_geom[geom]
        s = {"geometry": geom, "n_iq": len(grp), "n_acquisitions": len(grp)//4}
        for key in ("snr_db_exact", "frequency_offset_hz", "dc_level_db_relative_to_unit_amplitude", "dc_to_tone_dbc"):
            for stat, val in qstat([r[key] for r in grp]).items():
                s[f"{key}_{stat}"] = val
        s["n_low_snr_rounded_le_15"] = sum(r["low_snr_rounded_le_15"] for r in grp)
        aggregate.append(s)
    acquisition = []
    for (geom, acq), gr in sorted(by_acq.items()):
        offsets = [r["frequency_offset_hz"] for r in gr]
        acquisition.append({
            "geometry": geom, "acquisition_id": acq, "label": gr[0]["label"],
            "n_channels": len(gr),
            "frequency_offset_median_hz": float(np.median(offsets)),
            "interchannel_offset_spread_hz": float(max(offsets) - min(offsets)),
            "snr_median_db": float(np.median([r["snr_db_exact"] for r in gr])),
            "dc_to_tone_dbc_median": float(np.median([r["dc_to_tone_dbc"] for r in gr])),
        })
    return aggregate, acquisition


def write_csv(path: Path, rows: list[dict], columns: list[str]):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    if args.one_file is not None:
        p = args.one_file.expanduser().resolve()
        m = FILE_RE.fullmatch(p.name)
        if not m:
            raise ValueError(f"Nombre no reconocido para muestra: {p.name}")
        meta = m.groupdict()
        meta["channel"] = int(meta["channel"])
        meta["label"] = meta["label"].upper()
        meta["acquisition_id"] = f"{meta['date']}_{meta['time']}_{meta['label']}"
        freq = np.fft.fftshift(np.fft.fftfreq(N_EXPECTED, d=1 / FS_HZ))
        print(json.dumps(analyze_iq(p, args.geometry, meta, freq), indent=2, ensure_ascii=False))
        return
    if not args.root or not args.inventory or not args.out:
        raise ValueError("Modo completo: se requieren --root, --inventory y --out")
    root = args.root.expanduser().resolve()
    inventory = args.inventory.expanduser().resolve()
    out = args.out.expanduser().resolve()
    entries = read_final_inventory(root, inventory)
    print(f"Inventario final verificado: {len(entries)} archivos, 950 adquisiciones")
    print("Distribución: COPRIME 1456, NESTED 1356, ULA 988 archivos")
    extras = {}
    for geom, (folder, n_expected, _) in GEOMETRIES.items():
        found = len(list((root/folder/"IQ_samps").glob("IQ_ch*_*.npy")))
        extras[geom] = found - n_expected
        if found > n_expected:
            print(f"AVISO {geom}: {found-n_expected} IQ adicionales en disco; SE EXCLUIRÁN por no figurar en inventario final")
    if args.check_only:
        print("Verificación completada, sin FFT ni cambios de archivos.")
        return
    paths = [out / name for name in (
        "metricas_iq_3800.csv", "resumen_por_geometria.csv",
        "resumen_por_adquisicion.csv", "protocolo_y_trazabilidad.json")]
    existing = [str(p) for p in paths if p.exists()]
    if existing:
        raise FileExistsError(f"Se evita sobrescribir resultados existentes: {existing}")
    out.mkdir(parents=True, exist_ok=True)
    freq = np.fft.fftshift(np.fft.fftfreq(N_EXPECTED, d=1 / FS_HZ))
    rows = []
    bad = []
    for i, (geom, path, meta) in enumerate(entries, 1):
        try:
            rows.append(analyze_iq(path, geom, meta, freq))
        except Exception as exc:
            bad.append(f"{geom}/{path.name}: {type(exc).__name__}: {exc}")
        if i % 100 == 0 or i == len(entries):
            print(f"Procesados: {i}/{len(entries)}", flush=True)
    if bad:
        # No se exporta una tabla incompleta que pueda confundirse con el release final.
        raise RuntimeError(f"Fallaron {len(bad)} IQ: {bad[:10]}")
    summary, acquisition = make_summaries(rows)
    write_csv(paths[0], rows, COLUMNS)
    write_csv(paths[1], summary, list(summary[0].keys()))
    write_csv(paths[2], acquisition, list(acquisition[0].keys()))
    provenance = {
        "description": "Métricas calculadas desde IQ crudos del inventario final local (NO es reconstrucción certificada de Tabla 3)",
        "root": str(root), "inventory": str(inventory),
        "inventory_sha256": file_sha256(inventory),
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "iq_files_processed": len(rows), "acquisitions": len(acquisition),
        "files_in_disk_exceeding_inventory_by_geometry": extras,
        "fs_hz": FS_HZ, "samples_per_iq": N_EXPECTED,
        "fft_bin_hz": FS_HZ/N_EXPECTED,
        "nominal_tone_hz": TONE_NOMINAL_HZ,
        "peak_search_half_width_hz": SEARCH_HALF_WIDTH_HZ,
        "tone_integration_half_width_hz": TONE_HALF_WIDTH_HZ,
        "snr_definition": "10log10(sum FFT power within +/-1kHz of fitted tone / (median outside-tone FFT-bin power * N_bins)); FFT power=|FFT|^2/N^2; no window; historical 1_audit_snr_all_geometries.py convention",
        "frequency_offset_definition": "parabolic-log power interpolation around spectral peak minus +150000 Hz",
        "dc_definition": "complex mean of raw IQ samples; dc_power=|mean(x)|^2; dBc relative to integrated tone power; unit amplitude dB is not asserted to be ADC dBFS",
        "limitations": [
            "SNR differs from published Table 3 by approx 1.6-1.75 dB under available audit methodology",
            "No calibration of ADC absolute full scale; DC relative to unit amplitude is not verified dBFS",
            "No inference of inter-channel relative phase calibration from DC or frequency offsets",
        ],
    }
    paths[3].write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nRESUMEN por geometría:")
    for s in summary:
        print(f"{s['geometry']:8s} N={s['n_iq']:4d} "
              f"SNR mediana={s['snr_db_exact_median']:.3f} dB "
              f"offset mediana={s['frequency_offset_hz_median']:.3f} Hz "
              f"DC mediana={s['dc_to_tone_dbc_median']:.3f} dBc")
    print(f"\nSalidas: {out}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, help="Raíz con DOA_data_*/IQ_samps (NO el repositorio LaTeX)")
    p.add_argument("--inventory", type=Path, help="file_inventory.csv generado por el auditor del release final")
    p.add_argument("--out", type=Path, help="Carpeta nueva solo para salidas")
    p.add_argument("--check-only", action="store_true", help="Verificar que los 3800 IQ finales existan; no leer FFT")
    p.add_argument("--one-file", type=Path, help="Prueba rápida sobre un único .npy, sin inventario ni archivos de salida")
    p.add_argument("--geometry", choices=list(GEOMETRIES), default="ULA", help="Geometría usada solo con --one-file")
    return p.parse_args()


if __name__ == "__main__":
    try:
        run(parse_args())
    except (OSError, ValueError, RuntimeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
