#!/usr/bin/env python3
"""Portable entry point for the unchanged operator-supplied quality algorithm."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


def load_original():
    source = Path(__file__).resolve().parents[1] / "provenance" / "dataset_quality_original.py"
    spec = importlib.util.spec_from_file_location("operator_dataset_quality", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure(module, data_root: Path, output_dir: Path):
    """Change filesystem locations only; retain every scientific configuration."""
    module.DATA_ROOT = data_root
    module.OUTPUT_DIR = output_dir
    module.ARRAY_CONFIGS = [
        dict(config, folder=data_root / config["folder"].parent.name / "IQ_samps")
        for config in module.ARRAY_CONFIGS
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path,
                        help="Final release root containing DOA_data_*/IQ_samps.")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="New output directory; an existing directory is refused.")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error("--output-dir already exists; choose a new directory.")
    module = load_original()
    configure(module, args.data_root, args.output_dir)
    for config in module.ARRAY_CONFIGS:
        if not config["folder"].is_dir():
            parser.error(f"Missing final-release directory: {config['folder']}")
    # Run the inventory auditor first (see examples/commands.md). This wrapper
    # introduces no alternative metric, FFT, filtering or aggregation procedure.
    module.build_report()


if __name__ == "__main__":
    main()
