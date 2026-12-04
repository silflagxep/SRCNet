<div align="center">

# SRCNet

**Self-Referenced Response Cooperation for Cross-Generator Face Forgery Detection**

![Python](https://img.shields.io/badge/Python-3.11--3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c)

</div>

## Overview

[![SRCNet architecture](figures/Figure2.png)](figures/Figure2.pdf)

SRCNet detects locally manipulated and fully synthesized faces from
FaceForensics++ training data. The **Shared Authenticity Representation** adapts
the visual LayerNorms and a linear authenticity head on CLIP ViT-L/14. The
**Self-Referenced Operation Response** probes compare an image with its VAE
reconstruction and JPEG-compressed view in the shared CLIP feature space.
**Cross-Depth Response Cooperation** models the 24 response states and their 23
adjacent transitions, guided by a query from the original image's final-layer
regional features, to produce a scalar update to the static fake-class logit.

Training proceeds in two stages: first optimizing the static detector, then
training the cross-depth readout with the static detector and VAE frozen.

## Repository layout

| Path | Purpose |
|---|---|
| `models/` | Static encoder, dual probes, cross-depth readout and complete detector |
| `configs/srcnet_default.yaml` | Model and optimization settings |
| `utils/` | Manifest loaders, metrics and checkpoint utilities |
| `train.py` | Stage 1 training, reconstruction pool generation and Stage 2 training |
| `test.py` | Test manifest inference and metric reporting |

## Installation

Use Python 3.11–3.12 with a PyTorch installation compatible with your CUDA
driver. By default, CLIP encoding runs in BF16 on CUDA while the VAE, regional
projection and cross-depth readout run in FP32.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Pretrained CLIP and VAE weights are loaded via Transformers and Diffusers. For
offline environments, set `clip_model` and `vae_model` in
`configs/srcnet_default.yaml` to local model directories and set
`local_files_only: true`.

## Dataset preparation

Obtain [FaceForensics++](https://github.com/ondyari/FaceForensics),
[Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics) and
[DF40](https://github.com/YZY-stack/DF40) from their official sources and
prepare RGB face crops before running SRCNet. Manifest paths are resolved
relative to `--data_root`, for example:

```text
data/
  FF++/c23/real/<video_id>/<frame>.png
  FF++/c23/<manipulation>/<video_id>/<frame>.png
  Celeb-DF-v2/<real_or_fake>/<video_id>/<frame>.png
  DF40/<generator>/<reference_domain>/<image>.png
manifests/
  ffpp_train.csv
  ffpp_val.csv
  cross_generator_test.csv
```

**Manifest CSV columns:**

- **Training CSV:** `path`, `sample_id`, `label` (`0` = authentic, `1` = forgery), `video_id`, and `mechanism` (`Deepfakes`, `Face2Face`, `FaceSwap`, or `NeuralTextures`). Keep original videos and their corresponding manipulations in the same train/validation/test split.
- **Validation and evaluation CSV:** Add `group`, `unit_id`, and `unit_type`. Use `FFPP_source_validation` for source video validation.
- **Video groups:** Assign a shared `unit_id` to frames from the same video, use up to 32 uniformly sampled frames per video, and set `unit_type` to `video`.
- **Image groups:** Assign one `unit_id` per image and set `unit_type` to `image`.
- **Group names:** Use `FFPP_test_<mechanism>`, `CDFv2_core`, and `<generator>_<FF|CDF>` for built-in aggregate metrics. The generator is one of `StyleGAN2`, `StyleGAN3`, `StyleGANXL`, `sd2.1`, `PixArt`, `DiT`, and `SiT`.

## Training and evaluation

### 1. Train the static detector

```bash
python train.py --stage sar --config configs/srcnet_default.yaml --data_root data \
  --train-manifest manifests/ffpp_train.csv --val-manifest manifests/ffpp_val.csv \
  --output-dir outputs/sar
```

Stage 1 trains with cross-entropy for 30 epochs (batch size 128, AdamW, linear
warmup and cosine warm restarts) and saves the best checkpoint (`sar.pt`) by
mean class-wise AP on the FF++ validation videos.

### 2. Build the offline reconstruction pool

```bash
python train.py --stage pool --config configs/srcnet_default.yaml --data_root data \
  --train-manifest manifests/ffpp_train.csv --output-dir outputs/reconstruction_pool
```

This step selects 2,048 authentic FF++ training frames via round-robin sampling
across videos (up to four frames per video), reconstructs each frame with the
VAE posterior mode, and writes the RGB PNGs and `pool.csv` with auxiliary fake
labels for Stage 2 readout training.

### 3. Train the cross-depth readout

```bash
python train.py --stage cdrc --config configs/srcnet_default.yaml --data_root data \
  --train-manifest manifests/ffpp_train.csv --val-manifest manifests/ffpp_val.csv \
  --sar-checkpoint outputs/sar/sar.pt \
  --pool-manifest outputs/reconstruction_pool/pool.csv \
  --output-dir outputs/srcnet
```

Stage 2 trains the readout for 896 updates using 64 authentic frames, 48
manipulated frames (12 per FF++ manipulation) and 16 offline reconstructions
per update, with group loss weights of 0.5, 0.4 and 0.1. Each update averages
losses from the clean view and a processed view (JPEG-85, Gaussian blur with
radius 0.5, or bicubic down/upscaling through 168 pixels).

`srcnet_readout_endpoint.pt` stores the trained readout endpoint, and
`srcnet.pt` stores the source-selected detector (selecting the endpoint if
validation video macro AP improves over the static detector).

### 4. Evaluate

```bash
python test.py --config configs/srcnet_default.yaml --data_root data \
  --checkpoint outputs/srcnet/srcnet.pt \
  --manifest manifests/cross_generator_test.csv --output-dir outputs/eval
```

Evaluation writes `unit_scores.csv` and `metrics.csv`, reporting AUC, fake-class
AP, interpolated EER and interpolated TPR@5%FPR along with unweighted group
averages (`FFPP_4_equal`, `FF_domain`, `CDF_domain`, `GAN6`, `Diffusion8`,
`generation14`, `DiT_SiT4` and `three_task`). Video scores are the FP32 mean
of frame probabilities.

## Citation

```bibtex
@unpublished{fu2026srcnet,
  title  = {SRCNet: Self-Referenced Response Cooperation for Cross-Generator Face Forgery Detection},
  author = {Fu, Xiangpeng and Yang, Wenzhong and Wei, Fuyuan and Liu, Danyang and Yin, Yabo and Xu, Shuying and Han, Ziyu and Zhang, Teng},
  year   = {2026},
  note   = {Manuscript}
}
```

## Acknowledgments

Our static branch and source training protocol build on
[GenD](https://github.com/yermandy/GenD). We use
[OpenAI CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14)
and [Stability AI's sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse)
as pretrained assets. See [third-party notices](THIRD_PARTY_NOTICES.md).
