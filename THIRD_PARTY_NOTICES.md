# Third-party notices

This repository contains ObsMend implementation code and uses the dependencies listed below. Their original authors retain their rights. A dependency being publicly accessible does not itself grant a redistribution license. No repository-wide MIT, Apache, or other license is assigned here to third-party or derived material.

## Mask-DiFuser

- Source: <https://github.com/Linfeng-Tang/Mask-DiFuser>
- Pinned revision: `9574766fe0ed96c2b8be3b1a63e6998c0a08b768`
- Used components: timestep embedding, convolutional/resampling and attention building blocks, diffusion schedule and sampler utilities, and color-loss functions.
- Local installation: `python scripts/bootstrap.py`.

The pinned upstream checkout does not provide a `LICENSE` or `COPYING` file. The upstream source is fetched directly from its publisher into an ignored local dependency directory; its complete source is not redistributed in this repository. Attribution for adapted network and sampling components is preserved in `obsmend/models/unet.py` and `obsmend/sampling.py`. Those adaptations do not establish new permission to relicense the underlying upstream material. Users should consult the upstream authors regarding uses that require an explicit license.

## IVIF_ZOO evaluation reference

- Source: <https://github.com/RollingPlain/IVIF_ZOO>
- Pinned revision: `042225a8f93a10581fbfb20528f60d7b3e02e5f0`
- Reference files: `Metric_torch.py`, `Qabf.py`, `Nabf.py`, and `ssim.py` from the `Metric` directory.

The pinned repository does not declare a license. `obsmend_metrics/reference.py` downloads these files directly from the publisher into a local cache and verifies their SHA-256 checksums. They are not bundled with this source release. The independent Qy implementation is documented in `obsmend_metrics/qy.py`; its numerical convention is recorded in the evaluation protocol.

## Perceptual metrics and installed libraries

- **LPIPS:** <https://github.com/richzhang/PerceptualSimilarity>. Used for the frozen VGG perceptual training loss and calibrated AlexNet/VGG evaluation metrics. Library and downloaded model weights retain their upstream terms.
- **PyIQA:** <https://github.com/chaofengc/IQA-PyTorch>. Version 0.1.13 supplies the PIRM perceptual index. The ObsMend evaluation wrapper checks the relevant package files and preserves the pinned metric equations and preprocessing. No installed package files are modified.
- **PyTorch and Torchvision:** <https://pytorch.org/>. Provide tensor computation and pretrained perceptual-network components.
- **Kornia, NumPy, SciPy, Pillow, OpenCV, scikit-image, Numba, and other packages:** installed through the requirements files. Their respective upstream licenses and notices apply; their source distributions are not vendored here.

Perceptual-network weights are obtained through the corresponding libraries and are not included in the ObsMend fusion checkpoints.

## Architectural references

Source comments identify relevant technical references, including Restormer for channel attention and gated feed-forward operations, SPD-MEF for local source statistics, and TTSR, MASA-SR, and MPRNet for aspects of reference-based matching and image restoration. These references describe design context; they do not replace the source attribution or licensing requirements of any reused implementation.

## Datasets

Evaluation images originate from Lytro, MFFW, MFI-WHU, and Real-MFF. Dataset publications, original download locations, and retained license notices are listed in [`data/DATASETS.md`](data/DATASETS.md). Dataset rights are separate from software and checkpoint rights. Re-encoding an image as a lossless PNG does not change its ownership or license.
