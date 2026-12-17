"""Fit the enhanced four-mask ranker and freeze out-of-sample predictions.

The public development split is frozen: batches 01-05 are training, batch 06 is
validation, and batch 07 is excluded. The saved inference model is fitted on
all 150 public development answers; the released rankings contain out-of-fold
held-batch predictions, batch-06 validation predictions and the similarity-
filtered validation predictions.
"""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, islice
from pathlib import Path

import cv2 as cv
import joblib
import numpy as np
from scipy.sparse.csgraph import connected_components

from . import four_enhanced as model
from .answers import answer_slots
from .download import FILES, ROOT, verify
from .fibsem import SLOTS, load_cases
from .io import digest, revision, versions, write_rows
from .split import SPLIT_FILE, SIZES, partitions

OUTPUT = Path("runs/four-enhanced")
TRAIN = SIZES["train"]
DEV = TRAIN + SIZES["validation"]
CORRELATION = 0.95
PAIRS = tuple(combinations(range(4), 2))


def design():
    return dict(
        classifier=dict(model=type(model.RandomForestClassifier()).__name__,
                        seeds=list(model.CLASSIFIER_SEEDS), **model.CLASSIFIER_PARAMS),
        quality_regressor=dict(model="ExtraTreesRegressor",
                               training_rows="three non-proofread candidates per image",
                               features="all 158", **model.REGRESSOR_PARAMS),
        calibration="proofread_score is the mean probability over five forests; "
                    "estimated_miou clipped to [0, 1]; classifier-first quality order",
        split_sha256=digest(SPLIT_FILE),
        features=list(model.INPUTS),
    )


def development_ids(groups):
    ids = [cid for cid, split in groups.items() if split in ("train", "validation")]
    if [groups[i] for i in ids] != ["train"] * TRAIN + ["validation"] * (DEV - TRAIN):
        raise ValueError("Unexpected development split")
    return ids


def similarity_filter(thumbnails, n_train):
    """Exclude training images connected to validation, including indirect links."""
    corr = np.corrcoef(thumbnails)
    if not np.isfinite(corr).all():
        raise ValueError("Cannot group constant thumbnails")
    _, labels = connected_components(corr >= CORRELATION, directed=False)
    return ~np.isin(labels[:n_train], labels[n_train:])


def batches():
    with SPLIT_FILE.open(newline="") as stream:
        return np.array([r["batch"] for r in islice(csv.DictReader(stream), TRAIN)])


def training_targets(path, ids):
    """Read only development answers and retain one-hot proofread flags."""
    answers = answer_slots(path, ids)
    return np.array([[answers[cid] == slot for slot in SLOTS] for cid in ids])


def _extract(case):
    x, overlap = model.features(case.image, case.masks)
    thumb = cv.resize(case.image.astype(np.float32), (48, 32), interpolation=cv.INTER_AREA)
    return case.image_id, x, overlap, thumb.ravel()


def extract(cases, ids, workers):
    """Keep only one chunk of full-resolution images in memory at a time."""
    data = []
    cases = iter(cases)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while chunk := list(islice(cases, workers)):
            data.extend(pool.map(_extract, chunk))
    if [row[0] for row in data] != ids:
        raise ValueError("Unexpected development image order")
    _, x, overlaps, thumbnails = zip(*data)
    return np.stack(x), np.stack(overlaps), similarity_filter(thumbnails, TRAIN)


def predictions(x, overlaps, flags, batch, filtered):
    """Fit without held-out answers, then fit the inference model on all 150."""
    if (len(x) != DEV or len(overlaps) != DEV or flags.shape != (DEV, 4)
            or batch.shape != (TRAIN,) or filtered.shape != (TRAIN,)
            or filtered.dtype != bool or not filtered.any()):
        raise ValueError("Unexpected development or training inputs")

    def fit(indices):
        return model.fit(x[indices], flags[indices], overlaps[indices])

    validation = fit(np.arange(TRAIN)).predict_features(x[TRAIN:])
    held = [None] * TRAIN
    for group in np.unique(batch):
        test = np.flatnonzero(batch == group)
        fitted = fit(np.flatnonzero(batch != group))
        for i, result in zip(test, fitted.predict_features(x[test]), strict=True):
            held[i] = result
    strict = fit(np.flatnonzero(filtered)).predict_features(x[TRAIN:])
    final = fit(np.arange(DEV))
    return final, dict(held_batch=held, validation=validation, filtered=strict)


def splits(ids):
    return {"held_batch": ids[:TRAIN], "validation": ids[TRAIN:], "filtered": ids[TRAIN:]}


def ranking_rows(ids, results):
    for split, cases in splits(ids).items():
        for cid, prediction in zip(cases, results[split], strict=True):
            for row in model.prediction_rows(cid, prediction):
                yield dict(split=split, **row)


def run(root, out, key_path, workers=2):
    if workers < 1:
        raise ValueError("Use at least one worker")
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    ids = development_ids(partitions(root))
    verify(root / "data.zip", FILES["data.zip"])
    cv.setNumThreads(1)
    x, overlaps, filtered = extract(load_cases(root, DEV), ids, workers)
    flags = training_targets(key_path, ids)
    spec = design()
    fitted, results = predictions(x, overlaps, flags, batches(), filtered)
    if spec != design():
        raise ValueError("Source changed during training")

    write_rows(out / "rankings.csv", list(ranking_rows(ids, results)))
    write_rows(out / "overlaps.csv", [
        dict(case_id=cid, **{SLOTS[i] + SLOTS[j]: matrix[i, j] for i, j in PAIRS})
        for cid, matrix in zip(ids, overlaps, strict=True)
    ])
    joblib.dump(fitted, out / "model.joblib", compress=3)
    source_names = ("four_enhanced.py", "four_features.py", "four_quality.py",
                    "fibsem.py", "scoring.py")
    manifest = dict(
        approach="five-seed Random Forest proofread classifier + ExtraTrees quality "
                 "regressor trained on non-proofread rows only",
        design=spec,
        training_images="all 150 public development images; frozen rankings use "
                        "out-of-fold 125/25 and filtered 80/25 fits",
        filtered_training_images=int(filtered.sum()),
        source_sha256={f"segq/{name}": digest(Path(__file__).with_name(name))
                       for name in source_names},
        artifact_sha256={name: digest(out / name)
                         for name in ("model.joblib", "rankings.csv", "overlaps.csv")},
        **versions(),
    )
    (out / "freeze.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def read_frozen(out, ids):
    """Audit frozen rankings without fitting or reading the answer key."""
    meta = json.loads((out / "freeze.json").read_text())
    hashes = meta.get("artifact_sha256", {})
    path = out / "rankings.csv"
    if "rankings.csv" not in hashes or digest(path) != hashes["rankings.csv"]:
        raise ValueError("Changed rankings.csv")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = [(s, cid, slot) for s, cases in splits(ids).items()
                for cid in cases for slot in SLOTS]
    if [(r["split"], r["case_id"], r["candidate_id"]) for r in rows] != expected:
        raise ValueError("Incomplete or reordered rankings")
    for start in range(0, len(rows), 4):
        p, q, rank = (np.array([float(r[k]) for r in rows[start:start + 4]])
                      for k in ("proofread_score", "estimated_miou", "rank"))
        if not np.array_equal(rank, model.combined_ranks(p, q)):
            raise ValueError("Ranks do not match combined scores")

    overlap_path = out / "overlaps.csv"
    if "overlaps.csv" in hashes and digest(overlap_path) != hashes["overlaps.csv"]:
        raise ValueError("Changed overlaps.csv")
    with overlap_path.open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    if [r["case_id"] for r in pairs] != ids:
        raise ValueError("Incomplete or reordered pairwise overlaps")
    overlaps = np.tile(np.eye(4), (len(ids), 1, 1))
    for i, j in PAIRS:
        values = [float(r[SLOTS[i] + SLOTS[j]]) for r in pairs]
        overlaps[:, i, j] = overlaps[:, j, i] = values
    if not np.all((0 <= overlaps) & (overlaps <= 1)):
        raise ValueError("Invalid pairwise mIoUs")
    return rows, overlaps, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--key", type=Path, required=True,
                        help="Public answer key; only the 150 development images are read")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    manifest = run(args.data, args.out, args.key, args.workers)
    print(f"Saved enhanced model and frozen development rankings to {args.out}")
    print("Model SHA-256", manifest["artifact_sha256"]["model.joblib"])
