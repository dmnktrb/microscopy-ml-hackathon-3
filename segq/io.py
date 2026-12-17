"""Shared CSV writing, hashing and provenance helpers."""

import csv
import hashlib
import platform
import subprocess
from pathlib import Path

import numpy as np
import PIL
import scipy
import sklearn


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def versions():
    return dict(python=platform.python_version(), numpy=np.__version__,
                pillow=PIL.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__)
