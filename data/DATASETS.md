# Evaluation datasets

The release contains the four evaluation sets used for ObsMend. Each sample has two registered RGB inputs, `A` and `B`. Reference images are included only for MFI-WHU and RealMFF.

| Directory | Image pairs | Reference images | Evaluation set |
|---|---:|---:|---|
| `test/Lytro` | 20 | No | Two-image Lytro benchmark |
| `test/MFFW` | 13 | No | Two-source subset of MFFW |
| `test/MFI-WHU` | 120 | Yes | Full MFI-WHU benchmark |
| `test/RealMFF` | 710 | Yes | Full Real-MFF benchmark |

Images are stored as lossless RGB PNG files at their original dimensions. Every output pixel is identical to the original image decoded with Pillow and converted to RGB. No resizing, geometric transformation, sharpening, or color adjustment is applied. EXIF, PNG text, embedded profiles, and other non-pixel metadata are omitted. The PNG byte hashes differ from the original JPEG/PNG files; the decoded RGB values do not.

## Directory layout

```text
data/test/
  Lytro/
    A/lytro-01.png
    B/lytro-01.png
    manifest.jsonl
  MFFW/
    A/mffw_01.png
    B/mffw_01.png
    manifest.jsonl
  MFI-WHU/
    A/1.png
    B/1.png
    GT/1.png
    manifest.jsonl
  RealMFF/
    A/001.png
    B/001.png
    GT/001.png
    manifest.jsonl
```

Each manifest row contains `id`, `sample_id`, `source_a`, `source_b`, image dimensions, and per-file SHA-256 checksums. The `target` field is present only when a ground-truth image exists. All image paths are relative to the dataset directory. The equivalent `files.A.path`, `files.B.path`, and optional `files.GT.path` fields support tools that consume a structured file record. Sample IDs and manifest order are fixed across evaluation runs.

MFFW is evaluated with source-based metrics in this protocol. Its manually edited reference images and focus annotations are not treated as ground truth. The original MFFW collection also includes six groups with more than two source images, which are outside this two-input evaluation.

## Sources and attribution

### Lytro

[Original dataset repository](https://github.com/mnnejati/LytroDataset).

M. Nejati, S. Samavi, and S. Shirani, “Multi-focus image fusion using dictionary-based sparse representation,” *Information Fusion*, vol. 25, pp. 72–84, 2015. [DOI](https://doi.org/10.1016/j.inffus.2014.10.004).

The original repository requests citation and does not supply an explicit dataset license. This distribution grants no additional rights to these images.

### MFFW

[Dataset paper](https://arxiv.org/abs/2002.04780) · [Author's dataset page](https://www.researchgate.net/publication/350965471_MFFW) · [Author's related repository linking the dataset](https://github.com/shuangxu96/MFF-SSIM).

S. Xu, X. Wei, C. Zhang, J. Liu, and J. Zhang, “MFFW: A new dataset for multi-focus image fusion,” arXiv:2002.04780, 2020.

The dataset contains registered images collected from the Internet. The linked author materials do not specify a dataset redistribution license. Image rights remain with their respective owners; this distribution grants no additional rights to them.

### MFI-WHU

[Original dataset repository](https://github.com/HaoZhang1018/MFI-WHU).

H. Zhang, Z. Le, Z. Shao, H. Xu, and J. Ma, “MFF-GAN: An unsupervised generative adversarial network with adaptive and gradient joint constraints for multi-focus image fusion,” *Information Fusion*, 2021.

The upstream MIT notice is preserved in [`test/MFI-WHU/LICENSE`](test/MFI-WHU/LICENSE). The upstream repository states that its all-in-focus images originate from public datasets; underlying image rights remain with their owners.

### RealMFF

[Original Real-MFF dataset repository](https://github.com/Zancelot/Real-MFF).

J. Zhang, Q. Liao, S. Liu, H. Ma, W. Yang, and J.-H. Xue, “Real-MFF: A large realistic multi-focus image dataset with ground truth,” *Pattern Recognition Letters*, vol. 138, pp. 370–377, 2020.

The upstream MIT notice is preserved in [`test/RealMFF/LICENSE`](test/RealMFF/LICENSE).

## Training data

Training and validation triplets are distributed separately. They use the same `A`, `B`, and `GT` convention with all-in-focus training targets. A training-data download link will be added when available.

## Repacking an existing evaluation set

`scripts/prepare_test_data.py` exports a JSON manifest containing a `jobs` list with `dataset`, `name`, `A`, `B`, and optional `GT` fields. Optional `files` records supply source SHA-256 checksums and byte counts. It checks original files, writes metadata-free PNGs, verifies every decoded RGB value, and emits the per-dataset manifests.

```bash
python scripts/prepare_test_data.py \
  --manifest evaluation_sources.json \
  --source-root /path/to/original/data \
  --output data/test \
  --report data_validation.json
```

The preparation utility requires Pillow. It retains the identifiers supplied by the manifest and maps the legacy dataset label `WHU-MFI` to `MFI-WHU`.
