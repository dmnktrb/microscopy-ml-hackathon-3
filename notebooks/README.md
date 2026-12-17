# Notebooks

Install the project requirements and Jupyter from the repository root:

```sh
python -m pip install -r requirements.txt jupyter
jupyter notebook
```

## Benchmark · four-combined vs four-enhanced

Open [`benchmark_four_enhanced.ipynb`](benchmark_four_enhanced.ipynb) and choose **Run All**.
It reads only the frozen CSV tables committed in:

- `research/four-enhanced/rankings.csv`
- `research/comparison/rankings.csv`
- `research/comparison/overlaps.csv`
- `research/comparison/proofread.csv`

No dataset download, model fitting or answer key is required. The notebook reproduces the
headline metrics, component diagnostics, per-image changes and plots on the frozen 125/25 and
filtered splits. Batch 07 and organizer-reserved images are not included.

## Standalone 3D transfer · `slices_2d.ipynb`

[`slices_2d.ipynb`](slices_2d.ipynb) embeds the enhanced model and its inference source, so it can
be uploaded alone to a CPU Jupyter kernel.

1. From the repository root, fetch and checksum-verify the two unchanged public archives into
   `segq-t4/data/` (or place them there manually):
   - `CryoET_Synaptic_Vesicle.zip` (cryoET synaptic vesicles, [Zenodo 24830753](https://zenodo.org/records/24830753))
   - `dataset.zip` (placenta sCT, [Zenodo 24831145](https://zenodo.org/records/24831145))

   ```sh
   python scripts/download_datasets.py cryo placenta
   ```
2. Keep `SCOPE = "public"` (seven ROIs with public references) or set `SCOPE = "all"` (67 ROIs).
   Each run writes to `segq-t4/<RUN_NAME>/`; use a fresh `RUN_NAME` for a separate experiment.
3. Choose **Run All**. The notebook verifies the archives and embedded model checksums, scores
   quartets across XY planes, freezes rankings, evaluates public references and packages a results
   ZIP.

The enhanced 2D FIB-SEM ranker is applied without fitting to the 3D modality. No legacy T4
training notebook or GPU is needed.
