"""Read-only waveform audit; never filters acquisitions or changes raw files."""
import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def write_csv(path, rows, columns):
    with path.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--angles', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    mapping = {}
    with args.angles.open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            label, angle = row['label'], float(row['angle_deg'])
            if not np.isfinite(angle) or (label in mapping and mapping[label] != angle):
                raise ValueError(f'Invalid or conflicting metadata: {label}')
            mapping[label] = angle
    expected = {'COPRIME': (364, 1456, 17), 'NESTED': (339, 1356, 16), 'ULA': (247, 988, 27)}
    folders = {'COPRIME': 'DOA_data_Coprime', 'NESTED': 'DOA_data_Nested', 'ULA': 'DOA_data_ULA'}
    pattern = re.compile(r'^IQ_ch([0-3])_(\d{8})_(\d{6})_([A-Za-z]+\d+)\.npy$')
    inventory, manifest, summaries, errors = [], [], [], []
    for geometry, folder in folders.items():
        directory = args.data_root.resolve() / folder / 'IQ_samps'
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        groups = defaultdict(dict)
        paths = sorted(directory.rglob('*.npy'))
        for path in paths:
            match = pattern.fullmatch(path.name)
            if not match:
                errors.append(f'Unrecognized filename: {path}')
                continue
            channel, date, time, label = match.groups()
            acquisition_id = f'{geometry}_{date}_{time}_{label}'
            row = dict(geometry=geometry, acquisition_id=acquisition_id, channel=int(channel),
                       date=date, time=time, label=label, angle_deg=mapping.get(label),
                       filename=path.name, filepath=path.relative_to(args.data_root.resolve()).as_posix(), shape='', dtype='',
                       finite=False, valid=False, error='')
            try:
                x = np.load(path, mmap_mode='r', allow_pickle=False)
                row.update(shape=str(x.shape), dtype=str(x.dtype), finite=bool(np.isfinite(x).all()))
                row['valid'] = x.shape == (256000,) and x.dtype == np.dtype('complex64') and row['finite'] and label in mapping
                del x
                if not row['valid']:
                    row['error'] = 'Failed shape/dtype/finite/angle check'
            except Exception as exc:
                row['error'] = f'{type(exc).__name__}: {exc}'
            if not row['valid']:
                errors.append(f'{path}: {row["error"]}')
            inventory.append(row)
            if channel in groups[(date, time, label)]:
                errors.append(f'Duplicate channel: {acquisition_id}/ch{channel}')
            groups[(date, time, label)][channel] = path.name
        for (date, time, label), channels in sorted(groups.items()):
            aid = f'{geometry}_{date}_{time}_{label}'
            if set(channels) != {'0', '1', '2', '3'}:
                errors.append(f'Incomplete acquisition: {aid}: {sorted(channels)}')
            manifest.append(dict(geometry=geometry, acquisition_id=aid, date=date, time=time,
                                 label=label, angle_deg=mapping.get(label),
                                 **{f'ch{i}_filename': channels.get(str(i), '') for i in range(4)}))
        angles = {mapping[label] for _, _, label in groups if label in mapping}
        observed = (len(groups), len(paths), len(angles))
        if observed != expected[geometry]:
            errors.append(f'{geometry}: expected {expected[geometry]}, observed {observed}')
        summaries.append(dict(geometry=geometry, acquisitions=len(groups), iq_files=len(paths),
                              physical_angles=len(angles), expected_counts_match=observed == expected[geometry]))
        print(geometry, observed, flush=True)
    write_csv(out / 'file_inventory.csv', inventory, list(inventory[0]))
    write_csv(out / 'acquisition_manifest.csv', manifest, ['geometry', 'acquisition_id', 'date', 'time', 'label', 'angle_deg'] + [f'ch{i}_filename' for i in range(4)])
    write_csv(out / 'geometry_summary.csv', summaries, list(summaries[0]))
    report = dict(status='passed' if not errors else 'failed', data_root=str(args.data_root.resolve()),
                  angle_mapping=str(args.angles.resolve()), angle_mapping_sha256=hashlib.sha256(args.angles.read_bytes()).hexdigest(),
                  acquisitions=len(manifest), iq_files=len(inventory), unique_physical_angles=len({r['angle_deg'] for r in manifest}),
                  invalid_files=sum(not r['valid'] for r in inventory), automatic_exclusions=0,
                  errors=errors, numpy_version=np.__version__,
                  provenance='Release checked against documented counts; remote payload identity not certified.')
    with (out / 'audit_report.json').open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
