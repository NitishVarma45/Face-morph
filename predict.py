"""
Classify face images as BONA FIDE or MORPH.

    python predict.py photo.jpg
    python predict.py folder_of_photos/
    python predict.py folder_of_photos/ --csv results.csv
    python predict.py photo.jpg --threshold 0.1        # stricter: flags more images as morph

Pipeline (identical to the MAD22 test pipeline):
    largest face found by YuNet -> FFHQ-style alignment -> 256x256 -> 224x224 crop (rows 0-224) -> network
The score is the network's morph probability. It is NOT a calibrated probability: only compare it with
the threshold. Default threshold = the one stored in the checkpoint (picked on validation data).
Known weakness: classic landmark/photo-blend morphs (OpenCV/Webmorph style) are detected less reliably
than GAN-based ones. Treat a "bona fide" verdict on such images with caution.
"""
import argparse
import csv
from pathlib import Path

import torch

from dataset import to_tensor
from model import build_model, count_params
from prepare_mad22 import EXTS, YuNet, align, read_bgr

CROP_X, CROP_Y, CROP = 16, 0, 224      # same crop as eval_mad22.py (crop_y=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="image file or folder of images")
    ap.add_argument("--ckpt", default="runs/mobilenetv3_large_5attacks/best.pt")
    ap.add_argument("--threshold", type=float, default=None, help="default: threshold stored in the checkpoint")
    ap.add_argument("--yunet", default="tools/face_detection_yunet_2023mar.onnx")
    ap.add_argument("--csv", default=None, help="also write results to this CSV file")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    net = build_model(ck["model"], pretrained=False).to(device)
    net.load_state_dict(ck["state"])
    net.eval()
    thr = ck["val_thr"] if args.threshold is None else args.threshold
    print(f"model {ck['model']} ({count_params(net):.2f}M params) on {device} | threshold {thr:.3f}\n")

    p = Path(args.path)
    if not p.exists():
        raise SystemExit(f"not found: {p}")
    files = [p] if p.is_file() else sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"no images (jpg/png/bmp) in {p}")

    detect = YuNet(args.yunet)
    rows = []
    for f in files:
        bgr = read_bgr(f, 0)
        lm = None if bgr is None else detect(bgr)
        if lm is None:
            print(f"{f.name:40s} NO FACE FOUND" if bgr is not None else f"{f.name:40s} COULD NOT READ IMAGE")
            rows.append((f.name, "", "no_face"))
            continue
        img = align(bgr, lm).crop((CROP_X, CROP_Y, CROP_X + CROP, CROP_Y + CROP))
        with torch.no_grad():
            score = torch.sigmoid(net(to_tensor(img).unsqueeze(0).to(device)).float()).item()
        verdict = "MORPH" if score >= thr else "bona fide"
        print(f"{f.name:40s} score {score:.4f}  ->  {verdict}")
        rows.append((f.name, f"{score:.6f}", verdict))

    n_m = sum(r[2] == "MORPH" for r in rows)
    n_b = sum(r[2] == "bona fide" for r in rows)
    n_x = sum(r[2] == "no_face" for r in rows)
    print(f"\n{len(rows)} images: {n_m} morph, {n_b} bona fide, {n_x} unusable")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "score", "verdict"])
            w.writerows(rows)
        print(f"saved {args.csv}")


if __name__ == "__main__":
    main()