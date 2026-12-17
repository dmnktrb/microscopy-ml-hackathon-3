#!/usr/bin/env python3
"""Download and checksum-verify the public SegQ challenge datasets from Zenodo.

Run from anywhere; paths are resolved relative to the current working directory,
so run from the repository root to populate data/fibsem/ and segq-t4/data/.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from segq.download import ROOT, VOLUME_ROOT, download, download_volumes

DATASETS = ("fibsem", "cryo", "placenta")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        choices=DATASETS,
        metavar="{fibsem,cryo,placenta}",
        help="datasets to download (default: all three)",
    )
    parser.add_argument(
        "--key",
        action="store_true",
        help="also download the FIB-SEM answer key (key.csv); requires fibsem",
    )
    parser.add_argument("--fibsem-dir", type=Path, default=ROOT,
                        help=f"FIB-SEM destination (default: {ROOT})")
    parser.add_argument("--volumes-dir", type=Path, default=VOLUME_ROOT,
                        help=f"cryoET/placenta destination (default: {VOLUME_ROOT})")
    args = parser.parse_args(argv)

    selected = list(args.datasets) or list(DATASETS)
    if args.key and "fibsem" not in selected:
        parser.error("--key requires the fibsem dataset")

    if "fibsem" in selected:
        download(args.fibsem_dir, key=args.key)

    volumes = [name for name in selected if name in ("cryo", "placenta")]
    if volumes:
        download_volumes(args.volumes_dir, volumes)

    print("Done. Datasets are ready under "
          f"{args.fibsem_dir}/ and {args.volumes_dir}/.")


if __name__ == "__main__":
    main()
