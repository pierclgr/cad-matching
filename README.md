# Drawing to CAD retrieval

Takes a technical drawing (PNG) and returns up to ten parts of the CAD
gallery, best first, or `NO_MATCH` first when the part is probably not in the
gallery. A drawing encoder (DINOv3) and a part encoder (MM-CAD BRepFormer)
are trained to share one embedding space. See [REPORT.md](REPORT.md) for the
approach and the results.

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/).
- A [Modal](https://modal.com) account: all heavy steps run there.
- A Hugging Face token with access to the gated [DINOv3 weights][dinov3].
- The challenge data in `challenge/`, which is not in this repository:
  `gallery/`, `drawings/{train,test,heldout}/` and `labels/{train,test}.csv`.

## Setup

```bash
git clone --recurse-submodules <repository-url>
cd cad_matching_challenge
uv sync
uv run modal setup
uv run modal secret create huggingface HF_TOKEN=<your-token>
uv run modal volume create cad-data
```

The submodule `third_party/MMCAD` holds the MM-CAD model code. The MM-CAD
and DINOv3 weights are downloaded at the first run and cached in the
`hf-cache` volume.

## Run on Modal

In `configs/modal/`, paths are container paths: the `cad-data` volume is at
`/data`, and relative paths start from `/data`. Each command starts a
detached job, so the computer can be turned off. It prints the run page
URL and the app ID (`ap-…`): follow the job on that page or with
`uv run modal app logs <app ID>`, and a training run also in TensorBoard
(step 4).

1. Upload the data (once):

   ```bash
   uv run modal volume put cad-data challenge/labels /labels
   uv run modal volume put cad-data challenge/drawings /drawings
   uv run modal volume put cad-data challenge/gallery /gallery
   ```

2. Add negative parts (once): copies `labels/train.csv` to
   `labels/train_augmented.csv` and adds 20% of the gallery parts that are in
   neither `train.csv` nor `test.csv`, as rows with an empty `drawing_id`.
   Training uses them only as wrong parts for the drawings.

   ```bash
   uv run python -m entrypoints.modal.augmentation --config configs/modal/augment.yml
   ```

3. Train on `train_augmented.csv`. The job preprocesses the STEP files that
   have no `.npz` yet, trains, then fits the `NO_MATCH` threshold on the
   validation split and writes it into `best.pt`. Everything goes to
   `/data/runs/full_b64_neg20`. Batch 64 in bfloat16; each epoch is
   validated against the whole gallery.

   ```bash
   uv run python -m entrypoints.modal.training --config configs/modal/train.yml
   ```

4. Optional: TensorBoard on all the runs in `/data/runs` (prints a URL):

   ```bash
   uv run modal deploy src/entrypoints/modal/tensorboard_app.py
   ```

5. Test metrics on `labels/test.csv`, ranking the whole gallery (in the logs
   and in TensorBoard, run `full_b64_neg20/test/best_test_full_gallery`). Add
   `--full_gallery false` to rank only the test parts (run `best_test`).
   With `no_match_fraction: 0.2`, 20% of the drawings also lose their part
   from their own candidates (no file is deleted), and top-1 and MRR@10 are
   computed again with `NO_MATCH` as their right answer, using the cutoff in
   the checkpoint (`top1_no_match_20`, `mrr10_no_match_20`):

   ```bash
   uv run python -m entrypoints.modal.testing --config configs/modal/test.yml
   ```

6. Predictions on the full gallery, then download them:

   ```bash
   uv run python -m entrypoints.modal.inference --config configs/modal/infer.yml --input /data/drawings/test --output /data/runs/full_b64_neg20/predictions/predictions_test.csv
   uv run python -m entrypoints.modal.inference --config configs/modal/infer.yml --input /data/drawings/heldout --output /data/runs/full_b64_neg20/predictions/predictions_heldout.csv
   uv run modal volume get cad-data /runs/full_b64_neg20/predictions/predictions_test.csv .
   uv run modal volume get cad-data /runs/full_b64_neg20/predictions/predictions_heldout.csv .
   ```

Other jobs: `entrypoints.modal.preprocessing` (gallery preprocessing only)
and `entrypoints.modal.calibration` (fits the threshold of any checkpoint on
a labels CSV; use drawings the model did not train on).

## Configuration

Every entrypoint takes `--config <file>.yml`, and any field can be changed on
the command line, for example `--epochs 30 --model.lora_rank 8`. Use `null`
for None, and `--print_config` to see the final config. A checkpoint stores
its model settings, so testing, calibration and inference need only its path.

## Run locally

The same entrypoints run without `.modal`, with the configs in `configs/`
(paths relative to the repository root), for example:

```bash
uv run python -m entrypoints.training --config configs/train.yml
```

Training needs a CUDA GPU to finish in reasonable time. Local preprocessing
uses all CPU cores (`--preprocessing.workers` to change it).
`configs/train.yml` trains on `train.csv`, with no negative parts; to add
them, run `entrypoints.augmentation --config configs/augment.yml`, then train
with `--data.labels challenge/labels/train_augmented.csv`.

## Hardware and time

| Step | Hardware | Time |
|---|---|---|
| Upload the data (9.2 GB) | home network | 3.4 min |
| Preprocess 13,988 STEP files | Modal CPU, up to 100 × 1 vCPU | 3.6 min |
| Copy the data to the GPU job | Modal A100 job | 22 s |
| Train 20 epochs, `full_b32` (batch 32, float32) | Modal A100-80GB, 8 vCPU, 32 GB RAM | ~1 h 50 min |
| Train 20 epochs, `full_b64_neg20` (batch 64, bfloat16) | same | ~1 h 7 min |
| `NO_MATCH` calibration (597 drawings) | same | TODO |
| Test (1,104 drawings) | same | TODO |
| Inference, test (1,104) and held-out (1,748) | same | TODO |

In `full_b32`, one epoch took about 5.5 min: 105 steps of 2.8 s, then 28 s
of validation on its own parts. In `full_b64_neg20`, an epoch has about 80
steps of about 0.94 s, then 120 s of validation on the whole gallery.
Starting the containers adds about 2 min before the preprocessing.
Development and small checks ran on a MacBook Pro (Apple M3 Pro, 18 GB).

## Code layout

- `src/preprocessing/`: STEP to canonical pose candidates and BRepFormer
  inputs (one `.npz` per part).
- `src/model/`: the two encoders with LoRA, and the retrieval scoring.
- `src/training/`: dataset, split, loss, training loop, validation,
  checkpoints.
- `src/calibration/`: the `NO_MATCH` threshold.
- `src/config/` and `configs/`: config classes and YAML files.
- `src/entrypoints/`: local commands; `src/entrypoints/modal/`: Modal jobs.

[dinov3]: https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m
