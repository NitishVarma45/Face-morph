"""
Align the MAD22 test images to FFHQ-style framing and write a test manifest.

Why: MAD22 folders have very different face scales/framing (FRLL portraits ~1350 px, MIPGAN
1024 px tight crops, FaceMorpher 256 px). Training faces are FFHQ-aligned, so every test image is
passed through the SAME alignment (FFHQ's own quad formula on 5 landmarks) and the SAME final
resize function as our bona fide training images (Lanczos from a 1024 px aligned crop).

Setup (once):
    pip install opencv-python
    download  face_detection_yunet_2023mar.onnx  (233 KB) from
    https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
    and save it as  tools/face_detection_yunet_2023mar.onnx

Run (from FMDLW):
    python prepare_mad22.py "C:\\Users\\nitish\\OneDrive\\Desktop\\Morph Detection\\Main\\Data"
    # protocol B (equalise resolution: shrink every source to 256 px first):
    python prepare_mad22.py "<same path>" --pre-shrink 256

Outputs: data/mad22_256[_preN]/<Folder>/<name>.png , data/manifests/mad22[_preN].csv ,
         <out>/_preview.jpg (look at it!), <out>/failed.txt (images where no face was found)
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from fetch_bonafide import to_size   # the SAME resize used for our bona fide training images

WARP = 1024          # aligned crop size before the final resize (matches FFHQ's 1024 px images)
OUT = 256
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
BONAFIDE_DIR = "bonafide"


class YuNet:
    def __init__(self, model_path, score=0.6):
        if not Path(model_path).exists():
            raise SystemExit(f"YuNet model not found: {model_path}\n"
                             "Download face_detection_yunet_2023mar.onnx from "
                             "github.com/opencv/opencv_zoo (models/face_detection_yunet) into tools/")
        self.det = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), score, 0.3, 5000)

    def __call__(self, bgr):
        """Return 5x2 landmarks (eyes, nose, mouth corners) of the largest face, or None."""
        h, w = bgr.shape[:2]
        s = 640 / max(h, w) if max(h, w) > 640 else 1.0
        small = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else bgr
        self.det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.det.detect(small)
        if faces is None or len(faces) == 0:
            return None
        f = faces[int(np.argmax(faces[:, 2] * faces[:, 3]))]
        return f[4:14].reshape(5, 2) / s


def ffhq_quad(lm):
    """FFHQ alignment quad from 5 landmarks [eye, eye, nose, mouth, mouth] (any left/right order)."""
    lm = np.asarray(lm, float)
    eye_l, eye_r = lm[:2][np.argsort(lm[:2, 0])]
    mouth_avg = lm[3:5].mean(0)
    eye_avg = (eye_l + eye_r) / 2
    eye_to_eye = eye_r - eye_l
    eye_to_mouth = mouth_avg - eye_avg
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    return np.stack([c - x - y, c - x + y, c + x + y, c + x - y])


def align(bgr, lm) -> Image.Image:
    q = ffhq_quad(lm).astype(np.float32)
    dst = np.float32([[0, 0], [0, WARP], [WARP, 0]])
    M = cv2.getAffineTransform(q[[0, 1, 3]], dst)
    crop = cv2.warpAffine(bgr, M, (WARP, WARP), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return to_size(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), OUT)


def read_bgr(path, pre_shrink):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)  # unicode-path safe on Windows
    if img is None:
        return None
    if pre_shrink:
        h, w = img.shape[:2]
        s = pre_shrink / min(h, w)
        if s < 1:
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def make_preview(out_dir, per_folder=3, thumb=128):
    folders = [d for d in sorted(out_dir.iterdir()) if d.is_dir()]
    sheet = Image.new("RGB", (thumb * per_folder + 150, thumb * len(folders)), "white")
    dr = ImageDraw.Draw(sheet)
    for r, d in enumerate(folders):
        dr.text((6, r * thumb + thumb // 2), d.name, fill="black")
        for c, p in enumerate(sorted(d.glob("*.png"))[:per_folder]):
            sheet.paste(Image.open(p).resize((thumb, thumb)), (150 + c * thumb, r * thumb))
    sheet.save(out_dir / "_preview.jpg", quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="MAD22 'Data' folder containing BonaFide, FaceMorpher, ...")
    ap.add_argument("--model", default="tools/face_detection_yunet_2023mar.onnx")
    ap.add_argument("--pre-shrink", type=int, default=0, help="shrink short side to N px before detection (protocol B)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tag = f"_pre{args.pre_shrink}" if args.pre_shrink else ""
    out_dir = Path(args.out or f"data/mad22_256{tag}")
    man_path = Path(f"data/manifests/mad22{tag}.csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path.parent.mkdir(parents=True, exist_ok=True)

    detect = YuNet(args.model)
    rows, failed = [], []
    for folder in sorted(p for p in Path(args.src).iterdir() if p.is_dir()):
        label = 0 if folder.name.lower() == BONAFIDE_DIR else 1
        attack = "bonafide" if label == 0 else folder.name
        (out_dir / folder.name).mkdir(exist_ok=True)
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)
        ok = 0
        for p in files:
            dest = out_dir / folder.name / f"{p.stem}.png"
            if not dest.exists():
                bgr = read_bgr(p, args.pre_shrink)
                lm = None if bgr is None else detect(bgr)
                if lm is None:
                    failed.append(str(p))
                    continue
                align(bgr, lm).save(dest)
            rows.append((dest.as_posix(), label, attack, p.stem))
            ok += 1
        print(f"{folder.name:12s} {ok}/{len(files)} aligned")

    with open(man_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "attack", "key", "fold", "split"])
        for path, label, attack, key in rows:
            w.writerow([path, label, attack, key, -1, "mad22"])
    (out_dir / "failed.txt").write_text("\n".join(failed), encoding="utf-8")
    make_preview(out_dir)
    print(f"\n{len(rows)} images in manifest {man_path} | {len(failed)} failed (listed in {out_dir / 'failed.txt'})")
    print(f"LOOK AT {out_dir / '_preview.jpg'} before trusting any result.")


if __name__ == "__main__":
    main()
