# Lightweight Face Morph Attack Detection

Detects whether a face photo is a **morph** (a blend of two people's faces) or a **bona fide** (genuine) photo,
using a small network (MobileNetV3-Large, 4.2M parameters, about 0.22 GMACs at 224x224).

## Quick use

```powershell
.venv\Scripts\activate
python predict.py photo.jpg                      # one image
python predict.py folder\ --csv results.csv      # a folder
python predict.py photo.jpg --threshold 0.1      # stricter: flags more images as morph
```

Each image is processed as: largest face found (YuNet) -> FFHQ-style alignment -> 256x256 -> 224x224 crop -> network.
The score is the network's morph probability; it is **not calibrated**, only compare it with the threshold
(default 0.278, chosen on validation data and stored in the checkpoint).

## Setup

1. Python 3.13 virtual environment: `python -m venv .venv` then `.venv\Scripts\activate`
2. PyTorch with CUDA (used here: `torch 2.14.1+cu130`):
   `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130`
3. `pip install pillow numpy pandas scikit-learn opencv-python huggingface_hub`
4. Download `face_detection_yunet_2023mar.onnx` (233 KB, from `github.com/opencv/opencv_zoo`, folder
   `models/face_detection_yunet`) into `tools/`.
5. Trained weights: `runs/mobilenetv3_large_5attacks/best.pt` (not in git; re-create with the steps below).

`pip freeze > requirements.txt` inside the working environment records the exact versions.

## Reproduce from scratch

| Step | Command | What it does |
|---|---|---|
| 1 | `python get_data.py --all` | downloads FFHQ-Morphs (5 morphing algorithms, 25,000 morphs, about 13 GB) |
| 2 | `python fetch_bonafide.py` | fetches the 10,000 bona fide FFHQ faces listed in `bonafide_only.csv`, resized to 256 px |
| 3 | `python prep_stylegan.py` | resizes the two StyleGAN morph sets (1024 px) to 256 px |
| 4 | `python build_manifests.py` | writes train/val/holdout CSVs (dataset folds 0-7 / 8 / 9) |
| 5 | `python train.py --name mobilenetv3_large_5attacks` | trains (about 15 epochs, about 4 min each on an RTX 4050 Laptop) |
| 6 | `python prepare_mad22.py "<MAD22 Data folder>"` | aligns the MAD22 test images (needs the YuNet file) |
| 7 | `python eval_mad22.py --ckpt runs/mobilenetv3_large_5attacks/best.pt` | tests on MAD22 |

`python status.py` shows which steps are done. Other files: `dataset.py` (loading + augmentation), `model.py`
(backbones), `metrics.py` (APCER / BPCER / D-EER), `check_env.py`, `check_sizes.py`.

## Method summary

* **Training data:** FFHQ-Morphs (landmark-combined, landmark-complete, DiffAE, StyleGAN-W, StyleGAN-W+),
  8,000 bona fide FFHQ faces + 20,000 morphs in the training folds. Splits follow the dataset's own folds, so no
  source identity appears in more than one split.
* **Model:** ImageNet-pretrained MobileNetV3-Large, single-logit head, BCE loss, AdamW, one-cycle LR, mixed precision,
  class-balanced sampling. Best checkpoint chosen by validation D-EER (epoch 14).
* **Augmentation:** identical for both classes (flip, re-scaling with random filters, blur, JPEG), so the network
  cannot rely on how an image was resized.
* **Test set:** MAD22 (FRLL-based, five morphing methods), never used for training or tuning.
  The copy used here is a **subset: 185 bona fide and 1,950 morphs**, so its counts differ from the published dataset.
  All images are aligned with the same pipeline and the same resize as the training faces.

## Results

Validation D-EER 0.11%, held-out fold 0.13% (same-source data; these are easy and say little about real-world use).

**MAD22 (cross-dataset, crop rows 0-224, threshold fixed from validation = 0.278):**

| Attack | D-EER (best threshold) | Morphs missed at fixed threshold (APCER) |
|---|---|---|
| FaceMorpher | 0.84% | 4.9% |
| MIPGAN I | 0.00% | 0.0% |
| MIPGAN II | 0.00% | 0.0% |
| OpenCV | 11.80% | 53.4% |
| Webmorph | 14.63% | 76.2% |
| **Overall** | **8.61%** | **28.1%** (bona fide wrongly flagged: 0.0%) |

Comparison with a first baseline trained on three attack types only (no StyleGAN morphs): overall MAD22 D-EER 10.26%,
APCER 83% at its validation threshold; MIPGAN about 12.9%, OpenCV 5.97%, Webmorph 11.95%.
Adding StyleGAN morphs fixed the GAN-based attacks but made the classic landmark-based ones worse.

## Limitations (please read)

* **Classic photo-blend morphs (OpenCV / Webmorph style) are the weak spot**: at the default threshold about half to three
  quarters of them are missed. A "bona fide" verdict on such an image is not reliable.
* **The GAN result may partly be "synthetic image" detection.** MAD22's bona fide images are all real photos, so the
  benchmark cannot separate "morph" from "generated image".
* **Single training run, small test set** (185 bona fide images): differences of 1-3 points are within noise; no
  confidence intervals have been computed.
* **Threshold:** picked on validation data (FFHQ), it happened to transfer to MAD22 with 0% false alarms but
  28% missed morphs. Calibration across datasets is not guaranteed. `--threshold` trades one error for the other.
* Built for frontal, single-face, passport-style photos. The tool uses the largest detected face and skips images
  where no face is found.
* Face alignment and the 224 crop (rows 0-224) were fixed before looking at results, partly to keep the
  "Powered by Luxand.com" watermark in MAD22's FaceMorpher images out of view; other crops changed results by a few
  points (sensitivity checks were run, not used for selection).

## Data and licenses

* FFHQ-Morphs (Idiap): check `LICENSE.txt` in the dataset; cite Colbois and Marcel, *Evaluating the Effectiveness of
  Attack-Agnostic Features for Morphing Attack Detection*, IJCB 2024. The dataset is intended for training only.
* FFHQ (Karras et al., CVPR 2019): individual images carry their own Creative Commons licenses (see its
  `metadata.csv`).
* MAD22 / SYN-MAD-2022 and the FRLL images it is built on: obtained by request, research use only; follow their terms.
* Trained weights are derived from non-commercial research data; check the licenses above before any other use.

## Efficiency

Measured with `python benchmark.py` (fp32, 224x224 input, RTX 4050 Laptop GPU, 8 CPU threads, laptop on mains power).
Two runs agreed within about 15%; the table shows the second.

| Item | Value |
|---|---|
| Parameters | 4.20 M |
| Compute | ~0.22 GMACs per image |
| GPU, one image (network only) | median 5.21 ms, p95 9.30 ms |
| GPU, batch of 64 | ~1203 images/s |
| CPU, one image (network only) | median 10.61 ms, p95 12.54 ms |
| CPU, batch of 16 | ~99 images/s |
| Face detection (YuNet, 1350x1350 photo) | 13.4 ms |
| Alignment + crop + network (GPU) | 20.7 ms |
| **Full pipeline per image (GPU)** | **34.1 ms** |

Network-only times exclude image loading and face detection. The full-pipeline figure is for one 1350x1350 photo
and does not include reading the file from disk. Laptop timings vary with power mode and temperature.

## Accuracy (on MAD22, an unseen dataset):

* Overall: D-EER 8.61%, so with the best threshold about 9 in 100 images are misjudged.
* At the default threshold: 0% of real photos are wrongly flagged, but 28% of morphs are missed, so it catches about 72%.
* By attack type:
* GAN-based (MIPGAN): essentially perfect (0% D-EER).
* FaceMorpher: very good (0.8%).
* Classic photo-blend morphs: weak (OpenCV 11.8%, Webmorph 14.6%, with 53–76% missed at the default threshold).
* Caveat: the test set is small (185 real images) and I ran one training seed, so differences of a couple of points aren’t reliable.