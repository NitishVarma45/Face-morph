"""
Fetch the bona fide FFHQ images listed in bonafide_only.csv (FFHQ-Morphs) from the
Hugging Face mirror  gaunernst/ffhq-1024-wds  (lossless WebP re-encode of FFHQ 1024),
resize to 256x256 and save as PNG.

Per shard: download -> keep only wanted keys -> resize -> save -> delete shard.
Resumable: images already saved are skipped, finished shards are remembered.

Setup:   pip install huggingface_hub pillow
Test:    python fetch_bonafide.py --max-shards 1      # time ONE shard first
Full:    python fetch_bonafide.py
"""
import argparse
import csv
import io
import os
import tarfile
from pathlib import Path

from PIL import Image

REPO = "gaunernst/ffhq-1024-wds"
SIZE = 256


def to_size(img: Image.Image, size: int = SIZE) -> Image.Image:
    """THE one resize function for bona fide images. Reuse it everywhere later."""
    return img.convert("RGB").resize((size, size), Image.LANCZOS)


def find_csv(root: Path) -> Path:
    hits = list(root.rglob("bonafide_only.csv"))
    if not hits:
        raise SystemExit(f"bonafide_only.csv not found under {root}")
    return hits[0]


def read_keys(csv_path: Path) -> list[str]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return [r["key"].strip().zfill(5) for r in csv.DictReader(f)]


def process_shard(tar_path: Path, wanted: set[str], out_dir: Path, size: int = SIZE) -> int:
    """Extract wanted keys from one tar shard. Returns number of images saved."""
    saved = 0
    with tarfile.open(tar_path) as tf:
        for m in tf:
            if not m.isfile():
                continue
            stem = Path(m.name).stem
            if stem not in wanted:
                continue
            dest = out_dir / f"{stem}.png"
            if dest.exists():
                continue
            data = tf.extractfile(m).read()
            to_size(Image.open(io.BytesIO(data)), size).save(dest)
            saved += 1
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--morphs-root", default="data/ffhq_morphs")
    ap.add_argument("--out", default="data/bonafide_256")
    ap.add_argument("--tmp", default="data/_shards_tmp")
    ap.add_argument("--max-shards", type=int, default=None, help="only process N shards (for a timing test)")
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    out_dir, tmp_dir = Path(args.out), Path(args.tmp)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    keys = read_keys(find_csv(Path(args.morphs_root)))
    print(f"{len(keys)} bona fide keys wanted")

    # shard i == original FFHQ folder i (ids i*1000 .. i*1000+999); sorted order = folder order
    shards = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.endswith(".tar"))
    print(f"{len(shards)} shards found in mirror")

    by_shard: dict[int, set[str]] = {}
    for k in keys:
        by_shard.setdefault(int(k) // 1000, set()).add(k)

    done = 0
    for idx in sorted(by_shard):
        if args.max_shards is not None and done >= args.max_shards:
            break
        wanted = by_shard[idx]
        missing = [k for k in wanted if not (out_dir / f"{k}.png").exists()]
        if not missing:
            continue
        name = shards[idx]
        print(f"[shard {idx:2d}] {name}: need {len(missing)} images ... downloading", flush=True)
        p = Path(hf_hub_download(REPO, name, repo_type="dataset", local_dir=tmp_dir))
        n = process_shard(p, set(missing), out_dir)
        p.unlink(missing_ok=True)
        print(f"            saved {n}")
        done += 1

    have = len(list(out_dir.glob("*.png")))
    print(f"\nDone this run. {have}/{len(keys)} bona fide images in {out_dir}")


if __name__ == "__main__":
    main()