# Four-enhanced ranker

**Proofread-first / quality-order pipeline with a non-proofread quality regressor.**

Two changes distinguish it from the original four-combined ranker:

1. **Classifier:** five-seed `RandomForestClassifier` (500 trees each, `max_features="sqrt"`,
   `min_samples_leaf=2`) averaging the proofread probability.
2. **Quality regressor:** an 800-tree `ExtraTreesRegressor` trained **only on the three
   non-proofread candidates per training image**, using all 158 features and foreground mIoU
   against the proofread mask as the target. The proofread row (target 1.0) no longer dominates
   the regression, so the model specialises in ordering predictions.

Ranking keeps the classifier-first rule: the classifier chooses first place; the quality estimate
breaks ties and orders the remaining three candidates.

## Frozen development results

Out-of-fold results on the frozen split, with no validation labels leaked into fits:

| Split | Method | Proofread first | Exact 4-mask order | Pairwise accuracy |
|---|---|---:|---:|---:|
| Held batches 01–05 (125) | Original combined | 119/125 (95.2%) | 92/125 (73.6%) | 93.6% |
| | **Enhanced** | **122/125 (97.6%)** | **111/125 (88.8%)** | **97.1%** |
| Batch 06 (25) | Original combined | 24/25 (96.0%) | 20/25 (80.0%) | 96.0% |
| | **Enhanced** | **24/25 (96.0%)** | **21/25 (84.0%)** | **96.0%** |
| Filtered batch 06 (25, 80 training images) | Original combined | 23/25 (92.0%) | 20/25 (80.0%) | 94.7% |
| | **Enhanced** | **24/25 (96.0%)** | **21/25 (84.0%)** | **96.0%** |

Mean regret on held-out first choices: 0.0024 → 0.0016. Mean regret on filtered validation:
0.0015 → 0.0011.

## Files

- [`summary.json`](summary.json) — metrics for the three splits
- [`rankings.csv`](rankings.csv) — frozen held-batch, validation and filtered scores/ranks (700 rows)
- [`overlaps.csv`](overlaps.csv) — pairwise foreground mIoUs for the 150 development images
- [`model.joblib`](model.joblib) — fitted on all 150 development public images for inference
- [`freeze.json`](freeze.json) — parameters, source hashes and artifact hashes
- [`../../segq/four_enhanced.py`](../../segq/four_enhanced.py) — model implementation
- [`../comparison/`](../comparison/README.md) — frozen four-combined tables for the benchmark notebook

## Inference

```sh
python -m segq.four_enhanced_predict \
  --model research/four-enhanced/model.joblib \
  --data data/fibsem --limit 1 --out runs/enhanced-example
```

Omit `--limit` for new data directories containing `data.csv` and `data.zip`. The output
`rankings.csv` contains `proofread_score`, `estimated_miou` and `rank` per candidate; optional
`--maps` saves four-mask disagreement maps. No answer key is read.

## Reproduce

```sh
python -m segq.four_enhanced_run --data data/fibsem --key data/fibsem/key.csv \
  --out runs/four-enhanced --workers 2
python -m segq.four_enhanced_eval --data data/fibsem --out runs/four-enhanced \
  --target runs/four-enhanced-eval
```

The second command audits the committed artifacts without refitting:

```sh
python -m segq.four_enhanced_eval --data data/fibsem --out research/four-enhanced \
  --target runs/four-enhanced-audit
```

## Caveat

The final `model.joblib` was trained on all 150 development public images (including batch 06).
Held-batch and validation numbers above are out-of-fold and exclude the evaluated batch. Batch 07
and the organizers' held-back 169 images were not used. Confirm eligibility of training on the
released `key.csv` answers before submission.
