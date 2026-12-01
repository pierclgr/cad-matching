# Drawing to CAD retrieval

See [REPORT.md](REPORT.md) for the approach and the results.

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/).
- A [Modal](https://modal.com) account: all heavy steps run there (you can also run locally eventually)
- A Hugging Face token with access to the gated
  [DINOv3 weights](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m).

## Setup

```bash
git clone <repository-url>
cd cad_matching_challenge
git submodule update --init --recursive
uv sync
uv run modal setup
uv run modal secret create huggingface HF_TOKEN=<your-token>
uv run modal volume create cad-data
```

## Run on Modal

In `configs/modal/`, paths are container paths: the `cad-data` volume is at
`/data`. Each command starts a detached job and prints its app ID (`ap-…`):
follow it with `uv run modal app logs <app ID>`.

1. Upload the data (once):

   ```bash
   uv run modal volume put cad-data path/to/labels /labels
   uv run modal volume put cad-data path/to/drawings /drawings
   uv run modal volume put cad-data path/to/gallery /gallery
   ```

2. Preprocess the gallery and train (output in
   `/data/runs/full_b64_threshold_e40`):

   ```bash
   uv run python -m entrypoints.modal.training --config configs/modal/train.yml
   ```

3. Optional: TensorBoard on all the runs in `/data/runs` (prints a URL):

   ```bash
   uv run modal deploy src/entrypoints/modal/tensorboard_app.py
   ```

4. Test on `labels/test.csv`:

   ```bash
   uv run python -m entrypoints.modal.testing --config configs/modal/test.yml
   ```

5. Predict on the test and held-out drawings, then download the predictions:

   ```bash
   uv run python -m entrypoints.modal.inference --config configs/modal/infer.yml --input /data/drawings/test --output /data/runs/full_b64_threshold_e40/predictions/predictions_test.csv
   uv run python -m entrypoints.modal.inference --config configs/modal/infer.yml --input /data/drawings/heldout --output /data/runs/full_b64_threshold_e40/predictions/predictions_heldout.csv
   uv run modal volume get cad-data /runs/full_b64_threshold_e40/predictions/predictions_test.csv .
   uv run modal volume get cad-data /runs/full_b64_threshold_e40/predictions/predictions_heldout.csv .
   ```

To only preprocess the gallery:

```bash
uv run python -m entrypoints.modal.preprocessing --config configs/modal/preprocess.yml
```

## Run locally

The same entrypoints run without `.modal`, with the configs in `configs/`
(paths relative to the repository root). Training needs a CUDA GPU.

```bash
uv run python -m entrypoints.training --config configs/train.yml
uv run python -m entrypoints.testing --config configs/test.yml
uv run python -m entrypoints.inference --config configs/infer.yml
```

## Configuration

Every entrypoint takes `--config <file>.yml`, and any field can be changed on
the command line, for example `--epochs 30 --model.lora_rank 8`. Use `null`
for None, and `--print_config` to see the final config.

## Hardware and time

| Step | Hardware | Time |
|---|---|---|
| Upload the data (9.2 GB) | home network | 3.4 min |
| Preprocess 13,988 STEP files | Modal CPU, up to 100 × 1 vCPU | 3.6 min |
| Copy the data to the GPU job | Modal A100 job | 22 s |
| Train 20 epochs, with augmentation | Modal A100-80GB, 8 vCPU, 32 GB RAM | ~1 h 9 min |
| Train 20 epochs, without augmentation | same | ~1 h 17 min |
| Train 40 epochs | same | TODO |
| Test (1,104 drawings) | same | TODO |
| Inference, test (1,104) and held-out (1,748) | same | TODO |
