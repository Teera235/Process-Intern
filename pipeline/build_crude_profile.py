#!/usr/bin/env python3
"""CLI stage for the authoritative observed crude-assay profile."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.features.crude_profile import produce_crude_profile


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    default_data = Path(os.environ.get("CPHT_DATA_DIR", REPO / "Data"))
    parser.add_argument(
        "--source",
        type=Path,
        default=default_data / "Curde Property.xlsx",
        help="authoritative crude workbook",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_data / "Crude_property_profiled.csv",
        help="validated observed profile CSV",
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--rejections", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    artifacts = produce_crude_profile(
        args.source,
        args.output,
        manifest_path=args.manifest,
        rejections_path=args.rejections,
        repo_root=REPO,
    )
    print(
        json.dumps(
            {
                "profile": str(artifacts.profile_path),
                "manifest": str(artifacts.manifest_path),
                "rejections": str(artifacts.rejections_path),
                "counts": artifacts.manifest["counts"],
                "output_sha256": artifacts.manifest["output"]["sha256"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
