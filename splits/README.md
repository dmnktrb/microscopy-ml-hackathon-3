# FIB-SEM frozen split

[`fibsem.csv`](fibsem.csv) follows the image order of
[Zenodo 24786597](https://zenodo.org/records/24786597) and is checked against `data.csv` by
`segq.split.partitions` (including the published `data.csv` MD5 checksum).

| Split | Batches | Image IDs | Images | Used by four-enhanced |
|---|---|---|---:|---|
| train | 01–05 | `img_0001`–`img_0125` | 125 | Training and held-batch out-of-fold evaluation |
| validation | 06 | `img_0126`–`img_0150` | 25 | Validation and filtered-validation evaluation |
| test | 07 | `img_0151`–`img_0169` | 19 | Excluded from all enhanced runs |

The enhanced pipeline follows this protocol:

- **Held batch (125):** for each batch 01–05, fit on the other four batches and predict the held
  batch. No held-out labels are used in the fit.
- **Validation (25):** fit on the 125 training images, then predict batch 06.
- **Filtered validation (25):** remove training thumbnails correlated at ≥ 0.95 with any batch-06
  thumbnail (including indirect links), refit on the retained 80 images, then predict batch 06.
- **Released model:** fit on all 150 development images (batches 01–06). The 19 batch-07 images
  and the organizer-held images are never used.

Run `python -m segq.split` after downloading `data/fibsem/` to verify the local manifest.
