"""Download the public SegQ challenge datasets. Use --key only after blind scoring."""

import argparse
import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen

ROOT = Path("data/fibsem")
VOLUME_ROOT = Path("segq-t4/data")
RECORD = "https://zenodo.org/api/records/24786597"
# MD5 values published by Zenodo for this specific version.
FILES = {
    "data.csv": "b5a047874d112743a28eed50e93646f0",
    "labels.csv": "936d8c8cc932521792c962c4cc4bcdf6",
    "data.zip": "1b1dbe8318c8720e67a8a346e5349bfa",
    "data_preview.png": "7da072fb3d9977cee448144a6440296f",
    "key.csv": "4fb0e2f332576fbf2884d4e05449322f",
}
# Dataset: (Zenodo record, archive name, MD5 checksum).
VOLUMES = {
    "cryo": ("24830753", "CryoET_Synaptic_Vesicle.zip",
             "2ff6a8be6d3638fdb7cb2aba563d613b"),
    "placenta": ("24831145", "dataset.zip",
                 "77b75b0c1a09e8e373da3d3d954716d4"),
}


def verify(path, expected):
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path} does not match the Zenodo checksum")


def fetch(url, path, expected):
    """Download one file atomically unless a matching local copy already exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        verify(path, expected)
        print(f"Verified {path}")
        return
    print(f"Downloading {path.name} ...", flush=True)
    partial = path.with_name(path.name + ".part")
    try:
        with urlopen(url, timeout=180) as src:
            with partial.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
        verify(partial, expected)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Verified {path}")


def download(root=ROOT, *, key=False):
    root.mkdir(parents=True, exist_ok=True)
    for name, checksum in FILES.items():
        if (name == "key.csv") != key:
            continue
        url = f"{RECORD}/files/{name}/content"
        fetch(url, root / name, checksum)


def download_volumes(root=VOLUME_ROOT, datasets=None):
    chosen = tuple(VOLUMES) if datasets is None else tuple(datasets)
    unknown = sorted(set(chosen) - set(VOLUMES))
    if unknown:
        raise ValueError(f"Unknown dataset(s): {', '.join(unknown)}")
    for dataset in chosen:
        record, name, checksum = VOLUMES[dataset]
        url = f"https://zenodo.org/api/records/{record}/files/{name}/content"
        fetch(url, root / name, checksum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--key", action="store_true", help="Download only the evaluation key")
    args = parser.parse_args()
    download(args.data, key=args.key)
