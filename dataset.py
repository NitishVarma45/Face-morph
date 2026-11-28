"""
Dataset + DataLoaders for morph attack detection (MAD).

Reads the manifests written by build_manifests.py
(columns: path,label,attack,key,fold,split ; label 0 = bona fide, 1 = morph).

Design notes
------------
* Images are 256x256 on disk. Training uses a RANDOM 224 crop, eval a CENTER 224 crop.
  Cropping (instead of resizing) leaves the pixel statistics untouched.
* Augmentation is IDENTICAL for both classes (same probabilities, same strengths).
  Bona fide images went through our own Lanczos resize while morphs came out of
  another pipeline; blur / re-scale / JPEG jitter applied to BOTH classes stops the
  network from using "how was this image resized" as a shortcut.
* Train uses a class-balanced sampler (bona fide 8000 vs morph 12000 -> 50/50 batches).
* Eval transforms are deterministic: no augmentation at all.
"""
import io
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RESAMPLERS = [Image.BILINEAR, Image.BICUBIC, Image.LANCZOS, Image.BOX]


class TrainAug:
    """Class-agnostic augmentation. Same recipe for bona fide and morph."""

    def __init__(self, p_flip=0.5, p_rescale=0.5, p_blur=0.3, p_jpeg=0.4):
        self.p_flip, self.p_rescale, self.p_blur, self.p_jpeg = p_flip, p_rescale, p_blur, p_jpeg

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p_flip:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() < self.p_rescale:          # down-up scaling, random filters
            w, h = img.size
            s = random.uniform(0.5, 0.95)
            small = img.resize((max(8, int(w * s)), max(8, int(h * s))), random.choice(RESAMPLERS))
            img = small.resize((w, h), random.choice(RESAMPLERS))
        if random.random() < self.p_blur:
            img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 1.0)))
        if random.random() < self.p_jpeg:
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=random.randint(60, 95))
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        return img


def crop(img: Image.Image, size: int, train: bool) -> Image.Image:
    w, h = img.size
    if train:
        x, y = random.randint(0, w - size), random.randint(0, h - size)
    else:
        x, y = (w - size) // 2, (h - size) // 2
    return img.crop((x, y, x + size, y + size))


def to_tensor(img: Image.Image) -> torch.Tensor:
    a = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


class MADDataset(Dataset):
    def __init__(self, manifest: str | Path, train: bool, size: int = 224):
        self.df = pd.read_csv(manifest, dtype={"key": str})
        self.train, self.size = train, size
        self.aug = TrainAug() if train else None
        self.labels = self.df["label"].to_numpy()
        self.attacks = self.df["attack"].to_numpy()   # for per-attack metrics (eval order is fixed)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(r["path"]).convert("RGB")
        if self.train:
            img = self.aug(img)
        img = crop(img, self.size, self.train)
        return to_tensor(img), int(r["label"])


def make_loader(manifest, train, batch_size=64, num_workers=4, size=224):
    ds = MADDataset(manifest, train=train, size=size)
    kw = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available(),
              persistent_workers=num_workers > 0)
    if train:
        counts = np.bincount(ds.labels, minlength=2)
        w = (1.0 / counts)[ds.labels]                  # equal total weight per class
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                        num_samples=len(ds), replacement=True)
        return DataLoader(ds, batch_size=batch_size, sampler=sampler, drop_last=True, **kw)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, **kw)


def get_loaders(manifest_dir="data/manifests", batch_size=64, num_workers=4, size=224):
    d = Path(manifest_dir)
    return (make_loader(d / "train.csv", True, batch_size, num_workers, size),
            make_loader(d / "val.csv", False, batch_size, num_workers, size),
            make_loader(d / "holdout.csv", False, batch_size, num_workers, size))


if __name__ == "__main__":      # quick sanity check: python dataset.py
    import time
    tr, va, ho = get_loaders(batch_size=32, num_workers=4)
    x, y = next(iter(tr))
    print("train batch:", tuple(x.shape), x.dtype, "| bona fide fraction:", round(float((y == 0).float().mean()), 2))
    print("val sizes   :", len(va.dataset), "| holdout:", len(ho.dataset))
    t = time.time()
    for i, _ in enumerate(tr):
        if i == 19:
            break
    print(f"20 train batches in {time.time() - t:.1f}s")
