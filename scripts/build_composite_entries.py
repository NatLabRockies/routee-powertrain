#!/usr/bin/env python3
"""
Add the composite entries that the models in a local model registry allow.

Some vehicles have a separate model for each state they can be in, such as the
two operating modes of a PHEV. A composite entry names the whole vehicle and
points to the latest version of each model. Running the script again writes
nothing unless a model has a new version.

Usage
-----
::

    python scripts/build_composite_entries.py /path/to/local/model-library
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from routee.powertrain.core.metadata import SCHEMA_VERSION_STRING
from routee.powertrain.io.composite import save_all_composites_to_registry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Add composite entries to a local model registry.",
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

    entries = save_all_composites_to_registry(args.root, args.schema_version)
    for model_id in entries:
        print(model_id)
    print(f"\n{len(entries)} composite entries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
