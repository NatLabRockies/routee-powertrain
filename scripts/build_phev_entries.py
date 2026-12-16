#!/usr/bin/env python3
"""
Add a PHEV entry to a local model registry for every PHEV with both mode models.

The library holds one model for each operating mode of a PHEV. The entry names
the whole vehicle and points to the latest version of both models. Running the
script again writes nothing unless a model has a new version.

Usage
-----
::

    python scripts/build_phev_entries.py /path/to/local/model-library
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from routee.powertrain.core.metadata import SCHEMA_VERSION_STRING
from routee.powertrain.io.phev import save_all_phevs_to_registry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Add PHEV entries to a local model registry.",
    )
    parser.add_argument(
        "root", type=Path, help="Path to the local model registry root directory."
    )
    parser.add_argument(
        "--schema-version",
        default=SCHEMA_VERSION_STRING,
        help=f"Schema version subdirectory (default: {SCHEMA_VERSION_STRING}).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    entries = save_all_phevs_to_registry(args.root, args.schema_version)
    for model_id in entries:
        print(model_id)
    print(f"\n{len(entries)} PHEV entries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
