"""
Resize the StyleGAN morph folders (1024x1024) to 256x256 PNGs, using the SAME resize function
(Lanczos, from fetch_bonafide.to_size) as the bona fide training images.

    python prep_stylegan.py

Reads  : data/ffhq_morphs/**/stylegan-interp-W and stylegan-interp-WPlus  (whichever are extracted)
Writes : data/stylegan_256/<algorithm>/<key>.png      (resumable: existing files are skipped)
Then run:  python build_manifests.py
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from fetch_bonafide import to_size

# output name -> folder names it may have on disk (the README spells the second one "W+")
ALGOS = {
    "stylegan-interp-W": ["stylegan-interp-W"],
    "stylegan-interp-WPlus": ["stylegan-interp-WPlus", "stylegan-interp-W+"],
}


def convert(job):
    src, dst = job
    if Path(dst).exists():
        return 0
    to_size(Image.open(src), 256).save(dst)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--morphs-root", default="data/ffhq_morphs")
    ap.add_argument("--out", default="data/stylegan_256")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    for algo, names in ALGOS.items():
        srcs = [p for n in names for p in Path(args.morphs_root).rglob(n) if p.is_dir()]
        if not srcs:
            print(f"[skip] {algo}: not extracted yet")
            continue
        files = sorted(srcs[0].glob("*.png"))
        if len(files) < 5000:
            print(f"[warn] {algo}: only {len(files)} images (expected 5000)")
        out = Path(args.out) / algo
        out.mkdir(parents=True, exist_ok=True)
        jobs = [(str(p), str(out / p.name)) for p in files]
        with ProcessPoolExecutor(args.workers) as ex:
            done = sum(ex.map(convert, jobs, chunksize=32))
        n = len(list(out.glob("*.png")))
        print(f"[ok  ] {algo}: {done} newly converted, {n} total in {out}")


if __name__ == "__main__":
    main()