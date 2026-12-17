# SegQ · Four-enhanced FIB-SEM mask ranker

Given a 2D FIB-SEM image and four anonymous candidate masks, rank the masks from best to worst.
The **four-enhanced** ranker combines:

- a **proofread classifier** — five seeded 500-tree Random Forests over all 158 anonymous features,
  averaging the predicted proofread probability; and
- a **quality regressor** — an 800-tree ExtraTrees model using all 158 features, trained only on
  the three non-proofread candidates per training image to predict foreground mIoU against the
  proofread mask.

Rank first place goes to the candidate with the highest classifier score (quality breaks ties).
The remaining places follow the quality estimate.

## Results

Frozen out-of-fold results from [`research/four-enhanced/summary.json`](research/four-enhanced/summary.json)
compared with the original four-combined ranker on identical splits and ground truth:

| Split | Images | Ranker | Proofread first | Exact order | Pairwise | Regret ↓ |
|---|---:|---|---:|---:|---:|---:|
| Held batches 01–05 | 125 | four-combined | 119/125 (95.2%) | 92/125 (73.6%) | 93.6% | .00237 |
| | | **four-enhanced** | **122/125 (97.6%)** | **111/125 (88.8%)** | **97.1%** | **.00162** |
| Batch 06 validation | 25 | four-combined | 24/25 (96.0%) | 20/25 (80.0%) | 96.0% | .00095 |
| | | **four-enhanced** | **24/25 (96.0%)** | **21/25 (84.0%)** | **96.0%** | .00114 |
| Filtered batch 06 | 25 | four-combined | 23/25 (92.0%) | 20/25 (80.0%) | 94.7% | .00153 |
| | | **four-enhanced** | **24/25 (96.0%)** | **21/25 (84.0%)** | **96.0%** | **.00114** |

The filtered split refits on the 80 training images left after removing images similar to batch 06.
Validation and filtered use the same 25 images under two fits, not independent samples.

## Repository layout

| Path | Purpose |
|---|---|
| [`segq/four_enhanced.py`](segq/four_enhanced.py) | Enhanced model, feature assembly, ranking rule |
| [`segq/four_features.py`](segq/four_features.py), [`segq/four_quality.py`](segq/four_quality.py) | 46 original + 112 quality features (158 total) |
| [`segq/four_enhanced_run.py`](segq/four_enhanced_run.py), [`segq/four_enhanced_eval.py`](segq/four_enhanced_eval.py) | Frozen training/OOF pipeline and evaluation |
| [`segq/four_enhanced_predict.py`](segq/four_enhanced_predict.py) | Key-free inference CLI |
| [`research/four-enhanced/`](research/four-enhanced/README.md) | Frozen `model.joblib`, rankings, metrics and checksums |
| [`research/comparison/`](research/comparison/README.md) | Frozen four-combined tables used only by the benchmark notebook |
| [`notebooks/benchmark_four_enhanced.ipynb`](notebooks/benchmark_four_enhanced.ipynb) | Read-only comparison of four-combined vs four-enhanced |
| [`notebooks/slices_2d.ipynb`](notebooks/slices_2d.ipynb) | Standalone 3D transfer experiment with the enhanced model embedded |
| [`splits/fibsem.csv`](splits/fibsem.csv) | Frozen batch manifest used by every split |

## Setup

Use Python 3.10+, from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the three public challenge datasets into the ignored data directories with one script:

```sh
python scripts/download_datasets.py            # all three datasets
python scripts/download_datasets.py fibsem     # FIB-SEM only  -> data/fibsem/
python scripts/download_datasets.py cryo placenta  # 3D volumes -> segq-t4/data/
python scripts/download_datasets.py fibsem --key   # also fetch FIB-SEM key.csv
```

| Dataset | Zenodo | Destination |
|---|---|---|
| FIB-SEM images and quartets | [24786597](https://zenodo.org/records/24786597) | `data/fibsem/` |
| cryoET synaptic vesicles | [24830753](https://zenodo.org/records/24830753) | `segq-t4/data/CryoET_Synaptic_Vesicle.zip` |
| Placenta sCT | [24831145](https://zenodo.org/records/24831145) | `segq-t4/data/dataset.zip` |

The script is idempotent and verifies Zenodo MD5 checksums, reusing already-downloaded files.
The FIB-SEM key is only needed for training and evaluation, not inference; it can also be fetched
separately with `python -m segq.download --key`.

## Predict without a key

The frozen model was fitted on all 150 public development images (batches 01–06). Batch 07 and the
organizer-held images were not used. Only load trusted `joblib` files, and confirm submission
eligibility for training on released answers.

```sh
python -m segq.four_enhanced_predict \
  --model research/four-enhanced/model.joblib \
  --data data/fibsem \
  --limit 1 \
  --out runs/quartet-example
```

Omit `--limit` to score all manifest images, and add `--maps` to save four-mask disagreement maps.
`rank` in `rankings.csv` is the final order (`1` is best). Use a new or empty output directory.

## Reproduce training and evaluation

The frozen split is batches 01–05 train (125), batch 06 validation (25), and batch 07 test (19,
excluded). The training command fits the final model on the 150 development images and freezes
out-of-fold held-batch predictions plus validation and filtered-validation predictions.

```sh
python -m segq.four_enhanced_run \
  --data data/fibsem --key data/fibsem/key.csv \
  --out runs/four-enhanced --workers 2

python -m segq.four_enhanced_eval \
  --data data/fibsem --out runs/four-enhanced \
  --target runs/four-enhanced-eval
```

The run verifies the Zenodo checksums, matches `data.csv` against the frozen split, and records
source and artifact hashes in `freeze.json`. To audit the committed frozen rankings without
retraining:

```sh
python -m segq.four_enhanced_eval \
  --data data/fibsem --out research/four-enhanced \
  --target runs/four-enhanced-audit
```

## Notebooks

Install Jupyter in the same environment, then run from the repository root:

```sh
python -m pip install jupyter
jupyter notebook notebooks/benchmark_four_enhanced.ipynb
```

- **`benchmark_four_enhanced.ipynb`** reads only committed CSV tables — no dataset download is
  required — and reproduces the comparison tables and plots above.
- **`slices_2d.ipynb`** is standalone (source and converted model embedded). Download the cryoET
  and placenta ZIPs with `python scripts/download_datasets.py cryo placenta` (they land in
  `segq-t4/data/`), upload the single notebook to a CPU kernel, and Run All. `SCOPE = "public"`
  scores the seven ROIs with public references; `SCOPE = "all"` scores all 67. This is a 3D
  transfer check; no fitting on 3D data takes place.

See [`notebooks/README.md`](notebooks/README.md) for details.

## Tests

```sh
python -m unittest discover -s tests -v
```

## Integrity notes

- Splits are frozen in [`splits/fibsem.csv`](splits/fibsem.csv); batch 07 and organizer-reserved
  images are excluded from all training and ranking comparisons.
- Held-batch metrics are out-of-fold; validation metrics use fits that exclude batch 06.
- Features use only anonymous images, masks, slot order and peer agreement — never slot identity
  or proofread labels. Inference requires no `key.csv`.
- The frozen artifacts in `research/four-enhanced/` are byte-checked by `freeze.json`; the
  benchmark comparison inputs are frozen copies used for auditing.
