"""
Build manifests for training. Run from the FMDLW folder:
    python build_manifests.py

Reads  : pairs.csv, bonafide_only.csv (inside data/ffhq_morphs), morph PNG folders,
         data/bonafide_256/<key>.png
Writes : data/manifests/{train,val,holdout}.csv with columns
         path,label,attack,key,fold,split        (label: 0 = bona fide, 1 = morph)

Split is by the dataset's own 10 folds (identity-safe: no source identity appears
in more than one pair, and bona fide identities never appear in any pair):
    folds 0-7 -> train   |   fold 8 -> val   |   fold 9 -> holdout (in-domain sanity check only)
MAD22 stays the real, untouched test set.
"""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from PIL import Image

KEY_RE = re.compile(r"^\d{5}_\d{5}$")
SPLIT_OF_FOLD = {**{f: "train" for f in range(8)}, 8: "val", 9: "holdout"}


def find_one(root: Path, name: str) -> Path:
    hits = list(root.rglob(name))
    if not hits:
        raise SystemExit(f"{name} not found under {root}")
    return hits[0]


def read_csv_str(path: Path) -> list[dict]:
    # everything as str: keys like '09660' must keep their leading zero
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_morph_dirs(*roots: Path) -> dict[str, Path]:
    """Folders directly containing 256x256 PNGs named <id>_<id>.png -> {algorithm name: folder}.
    Folders of any other size (e.g. the raw 1024 px StyleGAN sets) are ignored on purpose:
    run prep_stylegan.py first, it writes the 256 px versions to data/stylegan_256."""
    dirs = {}
    for root in roots:
        if not root.exists():
            continue
        for d in sorted(p for p in root.rglob("*") if p.is_dir()):
            first = next(d.glob("*.png"), None)
            if first is not None and KEY_RE.match(first.stem) and Image.open(first).size == (256, 256):
                dirs[d.name] = d
    return dirs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--morphs-root", default="data/ffhq_morphs")
    ap.add_argument("--extra-root", default="data/stylegan_256", help="resized StyleGAN morphs (prep_stylegan.py)")
    ap.add_argument("--bonafide-dir", default="data/bonafide_256")
    ap.add_argument("--out", default="data/manifests")
    args = ap.parse_args()

    root, bf_dir, out = Path(args.morphs_root), Path(args.bonafide_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pairs = read_csv_str(find_one(root, "pairs.csv"))
    bona = read_csv_str(find_one(root, "bonafide_only.csv"))
    morph_dirs = find_morph_dirs(root, Path(args.extra_root))
    print("morph algorithms found:", ", ".join(morph_dirs) or "NONE")
    if not morph_dirs:
        raise SystemExit("no morph folders found")

    rows, missing = [], 0

    for r in pairs:
        key, fold = r["key"].strip(), int(r["fold"])
        for algo, d in morph_dirs.items():
            p = d / f"{key}.png"
            if not p.exists():
                missing += 1
                continue
            rows.append((p.as_posix(), 1, algo, key, fold))

    for r in bona:
        key, fold = r["key"].strip().zfill(5), int(r["fold"])
        p = bf_dir / f"{key}.png"
        if not p.exists():
            missing += 1
            continue
        rows.append((p.as_posix(), 0, "bonafide", key, fold))

    writers, files = {}, {}
    for s in ("train", "val", "holdout"):
        files[s] = open(out / f"{s}.csv", "w", newline="", encoding="utf-8")
        writers[s] = csv.writer(files[s])
        writers[s].writerow(["path", "label", "attack", "key", "fold", "split"])
    for path, label, attack, key, fold in rows:
        s = SPLIT_OF_FOLD[fold]
        writers[s].writerow([path, label, attack, key, fold, s])
    for f in files.values():
        f.close()

    print(f"\nmissing files: {missing}")
    for s in ("train", "val", "holdout"):
        c = Counter((lab, att) for _, lab, att, _, fo in rows if SPLIT_OF_FOLD[fo] == s)
        n_b = sum(v for (lab, _), v in c.items() if lab == 0)
        n_m = sum(v for (lab, _), v in c.items() if lab == 1)
        print(f"{s:8s} bona fide={n_b:5d}  morphs={n_m:5d}  per-attack: "
              + ", ".join(f"{a}={v}" for (lab, a), v in sorted(c.items()) if lab == 1))
    print(f"\nWrote manifests to {out}/")


if __name__ == "__main__":
    main()