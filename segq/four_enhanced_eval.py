"""Evaluate frozen enhanced four-mask rankings against proofread slot and mIoU."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .answers import answer_slots
from .download import FILES, ROOT, verify
from .fibsem import SLOTS
from .four_enhanced_run import OUTPUT, development_ids, read_frozen
from .io import digest, revision, write_rows
from .split import partitions

LEFT, RIGHT = np.triu_indices(4, 1)


def metrics(scores, truth, ref):
    """Higher scores rank first; only six decisive, correct pairs earn an exact order."""
    scores = np.asarray(scores, dtype=float)
    truth = np.asarray(truth, dtype=float)
    winners = np.isclose(scores, scores.max(), atol=1e-12, rtol=0)
    actual = truth[LEFT] - truth[RIGHT]
    predicted = scores[LEFT] - scores[RIGHT]
    valid = np.abs(actual) > 1e-10
    predicted = predicted.copy()
    predicted[np.abs(predicted) < 1e-12] = 0
    credit = (1 + np.sign(actual[valid]) * np.sign(predicted[valid])) / 2
    return dict(top1=float(winners[ref]) / int(winners.sum()), top_count=int(winners.sum()),
                exact=int(credit.sum() == 6), pairs=int(valid.sum()),
                pair_credit=float(credit.sum()),
                regret=float(truth.max() - truth[winners].mean()))


def comparisons(ids, rows, overlaps, answers):
    indices = {cid: i for i, cid in enumerate(ids)}
    for start in range(0, len(rows), 4):
        quartet = rows[start:start + 4]
        cid, split = quartet[0]["case_id"], quartet[0]["split"]
        i, ref = indices[cid], SLOTS.index(answers[cid])
        truth = overlaps[i, ref]
        quality = np.array([float(r["estimated_miou"]) for r in quartet])
        # Frozen ranks are authoritative; quality may not equal the combined order.
        combined = -np.array([float(r["rank"]) for r in quartet])
        yield dict(case_id=cid, split=split, **metrics(combined, truth, ref),
                   quality_mae=float(np.abs(quality - truth).mean()))


def summarize(rows):
    summary = {}
    for split in dict.fromkeys(r["split"] for r in rows):
        cases = [r for r in rows if r["split"] == split]
        pairs = sum(r["pairs"] for r in cases)
        summary[split] = dict(
            images=len(cases),
            top1=mean(r["top1"] for r in cases),
            exact_n=sum(r["exact"] for r in cases),
            exact=mean(r["exact"] for r in cases),
            pairwise=sum(r["pair_credit"] for r in cases) / pairs if pairs else None,
            regret=mean(r["regret"] for r in cases),
        )
    return summary


def evaluate(root, out, target):
    ids = development_ids(partitions(root))
    frozen, overlaps, meta = read_frozen(out, ids)
    verify(root / "key.csv", FILES["key.csv"])
    answers = answer_slots(root / "key.csv", ids)
    rows = list(comparisons(ids, frozen, overlaps, answers))
    summary = summarize(rows)
    report = dict(revision=revision(), freeze_sha256=digest(out / "freeze.json"), splits=summary)
    target.mkdir(parents=True, exist_ok=False)
    write_rows(target / "cases.csv", rows)
    (target / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()
    summary = evaluate(args.data, args.out, args.target)
    for split, row in summary.items():
        print(f"{split:12} top1 {row['top1']:.1%}  "
              f"exact {row['exact_n']}/{row['images']} ({row['exact']:.1%})  "
              f"pairs {row['pairwise']:.1%}  regret {row['regret']:.5f}")
