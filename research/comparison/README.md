# Frozen comparison inputs

These files are the fixed four-combined outputs and development ground truth used only by
[`notebooks/benchmark_four_enhanced.ipynb`](../../notebooks/benchmark_four_enhanced.ipynb):

- `rankings.csv` — original four-combined frozen rankings on the same 125/25/filtered splits
- `overlaps.csv` — pairwise foreground mIoUs for the 150 development images
- `proofread.csv` — proofread slot labels for the 150 development images (batches 01–06 only)

Batch 07 and organizer-reserved images are excluded. The benchmark notebook reads these tables
without refitting either model. The enhanced model and its rankings live in
[`../four-enhanced/`](../four-enhanced/README.md).
