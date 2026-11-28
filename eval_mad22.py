"""
Evaluate a trained checkpoint on MAD22 (test only; nothing here is used for tuning).

    python eval_mad22.py                                   # runs/mobilenetv3_large/best.pt, protocol A
    python eval_mad22.py --manifest data/manifests/mad22_pre256.csv      # protocol B
    python eval_mad22.py --crop-y 16                       # centre crop (watermark visible in FaceMorpher!)

* Threshold = the D-EER threshold found on the VALIDATION set during training (stored in the checkpoint).
  APCER/BPCER are reported at that fixed threshold. 'D-EER' here uses the test set's own best
  threshold, so it is an oracle summary: report both.
* Crop: 224x224 taken at rows [crop_y, crop_y+224). Default crop_y=0 keeps the strip at the bottom of
  the 256 px frame OUT of the image (FaceMorpher images carry a 'Powered by Luxand.com' watermark there).
  The same crop is applied to every folder.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from dataset import to_tensor
from metrics import evaluate, fmt
from model import build_model


class MadTest(Dataset):
    def __init__(self, manifest, size=224, crop_y=0):
        self.df = pd.read_csv(manifest, dtype={"key": str})
        self.size, self.crop_y = size, crop_y
        self.labels = self.df["label"].to_numpy()
        self.attacks = self.df["attack"].to_numpy()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = Image.open(self.df.iloc[i]["path"]).convert("RGB")
        w, h = img.size
        x, y = (w - self.size) // 2, min(self.crop_y, h - self.size)
        return to_tensor(img.crop((x, y, x + self.size, y + self.size))), int(self.labels[i])


@torch.no_grad()
def predict(net, loader, device):
    net.eval()
    out = []
    for x, _ in loader:
        x = x.to(device).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(torch.sigmoid(net(x).float()).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/mobilenetv3_large/best.pt")
    ap.add_argument("--manifest", default="data/manifests/mad22.csv")
    ap.add_argument("--crop-y", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    net = build_model(ck["model"], pretrained=False).to(device).to(memory_format=torch.channels_last)
    net.load_state_dict(ck["state"])
    thr = ck["val_thr"]
    print(f"checkpoint: {args.ckpt} | epoch {ck['epoch']} | val D-EER {ck['val_deer']*100:.2f}% | val threshold {thr:.3f}")

    ds = MadTest(args.manifest, crop_y=args.crop_y)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    scores = predict(net, dl, device)

    res = evaluate(scores, ds.labels, ds.attacks, thr=thr)
    print(f"\nMAD22 | manifest {args.manifest} | crop_y={args.crop_y} | "
          f"{res['n_bonafide']} bona fide, {res['n_morph']} morphs")
    print(fmt(res))
    print(f"\nmean score  bona fide {scores[ds.labels == 0].mean():.3f} | morph {scores[ds.labels == 1].mean():.3f}"
          f"   (saturated near 0/1 = overconfident)")

    tag = Path(args.manifest).stem
    out = Path(args.ckpt).parent / f"{tag}_cropy{args.crop_y}_scores.csv"
    pd.DataFrame({"path": ds.df["path"], "label": ds.labels, "attack": ds.attacks, "score": scores}).to_csv(out, index=False)
    print(f"per-image scores saved to {out}")


if __name__ == "__main__":
    main()
