"""Read proofread slots from the public FIB-SEM answer key."""

import csv
from itertools import islice

from .fibsem import SLOTS


def answer_slots(path, case_ids):
    """Return the proofread slot per case, checking key order against frozen case IDs."""
    answers = {}
    with path.open(newline="", encoding="utf-8-sig") as src:
        for row in islice(csv.DictReader(src), len(case_ids)):
            slots = [s for s in SLOTS if row[s] == "proofread"]
            if len(slots) != 1:
                raise ValueError("Expected one proofread mask per case")
            answers[row["image_id"]] = slots[0]
    if list(answers) != list(case_ids):
        raise ValueError("Answer key does not match the frozen case order")
    return answers
