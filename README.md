# ObsMend

**Source-Conditioned Diffusion with Reliable Detail Repair for Multi-Focus Image Fusion**

ObsMend reconstructs an all-in-focus RGB image from two registered, differently focused observations. Its name reflects the two parts of the method: source **observations** guide diffusion reconstruction, and a dedicated recovery module **mends** details that remain unresolved after sampling.

![ObsMend architecture](assets/architecture.png)

## Method

ObsMend connects source evidence to reconstruction at three complementary locations:

- **Adaptive Content Aggregation (ACA)** combines multi-scale spatial scores and channel preferences to allocate complementary source features at the denoiser entrance. Shared encoders and directional scoring provide consistent behavior when the two sources are exchanged.
- **Appearance/Structure Control (ASC)** retains both sources separately throughout condition extraction. State-conditioned channel cross-attention reads appearance information, while local window cross-attention reads structural evidence from both sources. Control is injected at five U-Net locations: E2, E4, M8, D4, and D2.
- **Reliability-Weighted Discrepancy Repair (RWDR)** operates once after sampling. It distinguishes source-only reliability from source–sample matching, reads reliable source features, and converts their discrepancy with sampled features into a bounded RGB correction. A shared three-scale encoder and repair decoder recover local detail without repeating the diffusion process.

The final output receives one source-based low-frequency calibration. The complete model has **112.92 M learnable parameters**, including a **2.86 M** repair head. The fixed sinusoidal timestep table is excluded from these counts.

## Installation

Use Python 3.10 with an NVIDIA GPU. The reference environment uses PyTorch 2.2.2 and CUDA 11.8 wheels. Model weights are distributed as ordinary binary parts of at most 7 MiB. The evaluation images and all source files are also stored as ordinary Git files.

Download this source tree or clone its `review` branch into an `ObsMend` directory, then run all commands below from that directory:

```bash
cd ObsMend
python3.10 scripts/assemble_checkpoints.py

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/bootstrap.py
```

The bootstrap script downloads the pinned Mask-DiFuser dependency into `third_party/Mask-DiFuser`. Run it once in a new checkout. For evaluation, install the additional packages:

```bash
python -m pip install -r requirements-evaluation.txt
```

LPIPS/VGG weights used for training, and perceptual-metric weights used for evaluation, are downloaded by their respective libraries on first use. Ordinary ObsMend inference only needs the supplied fusion checkpoint and the bootstrapped source dependency.

## Models and data

### Checkpoints

| File | Purpose | Selected update | Weights |
|---|---|---:|---|
| `checkpoints/backbone.pt` | Frozen denoiser for second-stage training | 83,000 | Online |
| `checkpoints/obsmend.pt` | Complete model for inference | 15,500 in stage two | Online |

The final checkpoint contains both the denoiser and RWDR. It does not require loading `backbone.pt` separately. Both checkpoints contain model tensors and portable architecture metadata; optimizer and training history are omitted.

`python3.10 scripts/assemble_checkpoints.py` reconstructs both files using only the Python standard library. It checks every binary part and the complete checkpoint against the SHA-256 manifest before installing the result. Reconstruction preserves the original checkpoint bytes exactly. Use `--checkpoint obsmend` to reconstruct only the inference model. Valid existing files are verified and kept. Allow about 0.91 GB of additional disk space for both reconstructed checkpoints.

```bash
cd checkpoints
sha256sum -c SHA256SUMS
cd ..
```

Parameter counts and checkpoint identities are listed in [`checkpoints/model_metadata.json`](checkpoints/model_metadata.json).

### Evaluation data

The four evaluation sets are organized under `data/test`:

| Dataset | Pairs | Ground truth |
|---|---:|---|
| Lytro | 20 | No |
| MFFW | 13 | No |
| MFI-WHU | 120 | Yes |
| RealMFF | 710 | Yes |

MFFW uses the fixed two-source subset recorded in its manifest. Each dataset contains `A/`, `B/`, an optional `GT/`, and `manifest.jsonl`. Images retain their original decoded RGB pixels and spatial dimensions. Dataset sources, attribution, and applicable notices are documented in [`data/DATASETS.md`](data/DATASETS.md).

```text
data/test/
├── Lytro/
├── MFFW/
├── MFI-WHU/
└── RealMFF/
    ├── A/
    ├── B/
    ├── GT/
    └── manifest.jsonl
```

A manifest row uses relative paths within its dataset directory:

```json
{"id":"001","source_a":"A/001.png","source_b":"B/001.png","target":"GT/001.png"}
```

Omit `target` when no reference image is available. The equivalent `sample_id` and `files.A/B/GT.path` schema is also supported by the training and inference loaders.

### Training data

**Google Drive download: coming soon.** The synthetic COME-based training set will be distributed separately. The training and validation splits contain 110,096 and 1,496 RGB triplets, respectively, at 256 × 256 resolution.

Place the extracted data in the following structure:

```text
data/
├── train/MFIF/
│   ├── manifest.jsonl
│   └── ... source pairs and ground-truth images
└── val/MFIF/
    ├── manifest.jsonl
    └── ... source pairs and ground-truth images
```

Alternatively, set `OBSMEND_DATA_ROOT` to a directory containing `train/MFIF` and `val/MFIF`:

```bash
export OBSMEND_DATA_ROOT=/path/to/data
```

Training targets are used only for supervision. Inference requires the two source images only.

## Inference

### One source pair

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py \
  --checkpoint checkpoints/obsmend.pt \
  --source-a data/test/Lytro/A/lytro-01.png \
  --source-b data/test/Lytro/B/lytro-01.png \
  --output outputs/example.png
```

The output is a native-resolution RGB PNG, accompanied by a JSON record of the input and checkpoint hashes, sampling settings, and execution time. `--sample-id` optionally changes the recorded identifier for a single pair; it does not affect the random seed. Existing output files are preserved unless `--overwrite` is supplied.

### All four datasets

```bash
for dataset in Lytro MFFW MFI-WHU RealMFF; do
  CUDA_VISIBLE_DEVICES=0 python infer.py \
    --checkpoint checkpoints/obsmend.pt \
    --dataset-root "data/test/$dataset" \
    --output "outputs/$dataset"
done
```

Each prediction is saved as `outputs/<dataset>/<id>.png`. To distribute one dataset across four GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 infer.py \
  --checkpoint checkpoints/obsmend.pt \
  --dataset-root data/test/RealMFF \
  --output outputs/RealMFF
```

The reference inference settings are five DDIM steps, `eta=1`, and seed 3407 reset for every source pair. Inputs are converted to FP32, transferred to the selected device, and divided by 255 there. The denoiser uses BF16; repair and RGB postprocessing use FP32. Images are reflect-padded to a multiple of 16, sampled, and cropped before joint RGB normalization, one repair pass, and one low-frequency calibration. No resizing, tiling, or test-time augmentation is applied.

`--disable-detail` produces the calibrated denoiser output without RWDR. Loading `backbone.pt` also skips the untrained repair head automatically. These inference switches do not replace retraining for architectural ablations.

## Evaluation

### Paper protocol

The default evaluation computes six measures per dataset, giving **24 dataset–metric results**:

| Datasets | Measures |
|---|---|
| Lytro, MFFW | MI ↑, Qcb ↑, Qabf ↑, Qy ↑, VIF ↑, PI ↓ |
| MFI-WHU, RealMFF | MI ↑, Qcb ↑, Qabf ↑, RGB PSNR ↑, RGB SSIM ↑, RGB LPIPS-AlexNet ↓ |

```bash
python evaluate.py \
  --data-root data/test \
  --predictions outputs \
  --output results/paper \
  --metrics paper \
  --device cpu
```

The evaluation reads saved predictions at their original resolution. Source-based measures use Pillow luminance; ground-truth measures in the paper use RGB. PSNR is computed per image before averaging. PI uses the pinned PyIQA implementation with YCbCr conversion and a four-pixel border crop. The source metrics and ground-truth measures otherwise use their documented native-image protocols. Details are recorded in [`configs/evaluation.json`](configs/evaluation.json).

The evaluator downloads four checksum-verified IVIF_ZOO reference files into a local dependency cache on first use. `--offline` disables that source download after the files and perceptual weights have been cached. `--reference-dir` can point to an already prepared directory containing the four files. Statistical metrics and PI run on CPU; `--device` controls LPIPS. Use CPU for the paper protocol.

Results include:

- `per_image.csv`: individual image scores.
- `summary.csv` and `summary.json`: dataset means, standard deviations, and completeness counts.
- `protocol.json`: metric definitions, dependency versions, and manifest hashes.
- `errors.json`: failed metric computations, if any. An incomplete metric is not reported as a complete dataset mean.

### Extended evaluation

```bash
python evaluate.py \
  --data-root data/test \
  --predictions outputs \
  --output results/all \
  --metrics all \
  --device cpu
```

This exposes **34 measures**: 21 source-based IVIF_ZOO measures, PI, and 12 ground-truth measures covering MSE, PSNR, SSIM, MS-SSIM, LPIPS-AlexNet, and LPIPS-VGG in luminance and RGB. The two datasets without ground truth receive the 22 applicable measures. Names ending in `_SRC` compare with the source observations, while `_GT_Y` and `_GT_RGB` compare with ground truth.

For a short functional check, add `--datasets Lytro --limit 1`. `--skip-perceptual` omits PI and LPIPS and therefore does not produce a complete paper evaluation.

## Training from scratch

Training has two stages. Stage one learns the complete denoising network from random initialization. Stage two freezes a validation-selected denoiser and learns RWDR from its actual online samples. No persistent sample cache is required.

| Setting | Stage one | Stage two |
|---|---:|---:|
| Updates | 87,500 | 20,000 |
| GPUs | 4 | 4 |
| Batch per GPU | 2 | 2 |
| Gradient accumulation | 4 | 4 |
| Effective batch | 32 | 32 |
| Optimizer | AdamW | AdamW |
| Learning rate: start / peak / end | 5e-5 / 1e-4 / 1e-6 | 5e-5 / 1e-4 / 1e-6 |
| Warmup updates | 25,000 | 1,000 |
| EMA decay | 0.999 | 0.999 |

The first-stage objective combines noise prediction with reconstructed-image, color, SSIM, and LPIPS supervision after the first 5,000 updates. SSIM operates on the fixed [0, 1] image range. Stage two optimizes the calibrated output using pixel, MSE, gradient, Laplacian, and reliability losses. Frozen VGG features are used only for the perceptual training loss; no pretrained fusion or diffusion checkpoint initializes stage one.

### 1. Train the denoiser

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 train.py \
  --config configs/stage1.json
```

The run is written to `runs/stage1`. Online and EMA candidates are retained using the fixed validation monitor subset. Select the checkpoint on the complete validation split:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 select_checkpoint.py \
  --run runs/stage1 \
  --output runs/stage1_selection \
  --seeds 3407
```

Selection uses mean RGB uint8 PSNR on the validation split, without consulting the real test sets.

### 2. Train detail repair

Generate a second-stage configuration that points to the newly selected denoiser:

```bash
python scripts/prepare_stage2.py \
  --selection runs/stage1_selection/selection.json \
  --output configs/stage2_new.json

CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 train.py \
  --config configs/stage2_new.json
```

The configuration records the selected checkpoint path, weight variant, and SHA-256. Online source pairs are sampled with the frozen denoiser, using five DDIM steps and seed 3407, before RWDR supervision. Select the final model in the same way:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 select_checkpoint.py \
  --run runs/stage2 \
  --output runs/stage2_selection \
  --seeds 3407
```

To train only stage two from the supplied, already selected denoiser, use `configs/stage2.json` instead. Do not use that configuration when intending to continue from a new first-stage run.

### Resume and export

Resume an interrupted run using its complete training checkpoint and the same training configuration and world size:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 train.py \
  --config configs/stage1.json \
  --resume runs/stage1/checkpoints/last.pt
```

The released weights-only checkpoints cannot resume optimizer or random-number-generator state. Use a new output directory for a new run. If changing GPU count, update `expected_world_size`, `batch_per_gpu`, and `accumulation` in a copied configuration; their product determines the effective batch.

For a newly selected final candidate, the `selected` record in `selection.json` gives its `path` and `weights` type. Export it with:

```bash
python scripts/export_checkpoint.py \
  --input /path/to/selected/checkpoint.pt \
  --weights online \
  --output checkpoints/obsmend_new.pt
```

Use `--weights ema` if the selected candidate is EMA. Model loading and a small CPU forward/backward check are available through:

```bash
python scripts/check_model.py --forward
```

## Code organization

```text
obsmend/
  models/content.py       # ACA
  models/control.py       # Controlled U-Net
  models/dual_source.py   # Separate-source attention
  models/control_layers.py
  models/repair.py        # RWDR
  models/model.py         # Complete network
  losses.py              # Objectives, EMA, and learning-rate schedule
  sampling.py            # DDIM sampling
  postprocess.py         # RGB normalization and low-frequency calibration
  inference.py           # Native-resolution inference
obsmend_metrics/          # Evaluation implementation and reference loading
configs/                 # Training and evaluation settings
```

`from obsmend.models import ObsMend` exposes the final network class. Internal checkpoint identifiers and compatibility classes preserve the saved parameter names.

## Third-party components

This implementation uses pinned components from Mask-DiFuser and metric references from IVIF_ZOO, together with separately installed perceptual-metric libraries. Source attribution and licensing boundaries are described in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Dataset-specific notices remain separate from code and model files.
