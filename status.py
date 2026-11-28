"""
Print the state of the FMDLW project.   Run from the FMDLW folder:   python status.py
Read-only: it only looks at files, never changes anything.
"""
import csv
from pathlib import Path

ROOT = Path(".")
CODE = ["get_data.py", "fetch_bonafide.py", "build_manifests.py", "dataset.py", "model.py", "metrics.py",
        "train.py", "prepare_mad22.py", "eval_mad22.py", "check_env.py", "check_sizes.py"]
ALGOS = {"landmark-combined": ["landmark-combined"], "landmark-complete": ["landmark-complete"], "diffae": ["diffae"],
         "stylegan-interp-W": ["stylegan-interp-W"], "stylegan-interp-WPlus": ["stylegan-interp-WPlus", "stylegan-interp-W+"]}


def ok(b):
    return "[x]" if b else "[ ]"


def count_pngs(d: Path) -> int:
    return sum(1 for _ in d.glob("*.png")) if d.exists() else 0


def csv_rows(p: Path) -> int:
    with open(p, newline="", encoding="utf-8") as f:
        return max(0, sum(1 for _ in f) - 1)


def main():
    print("== code files ==")
    for c in CODE:
        print(f" {ok((ROOT / c).exists())} {c}")

    print("\n== FFHQ-Morphs (training attacks, expect 5000 each) ==")
    morph_counts = {}
    base = ROOT / "data" / "ffhq_morphs"
    for a, names in ALGOS.items():
        hits = [p for n in names for p in base.rglob(n) if p.is_dir()] if base.exists() else []
        n = count_pngs(hits[0]) if hits else 0
        morph_counts[a] = n
        print(f" {ok(n >= 5000)} {a:24s} {n} images")

    nb = count_pngs(ROOT / "data" / "bonafide_256")
    print(f"\n== bona fide FFHQ 256 (expect 10000) ==\n {ok(nb >= 10000)} {nb} images")

    print("\n== manifests ==")
    mdir = ROOT / "data" / "manifests"
    for name in ["train.csv", "val.csv", "holdout.csv", "mad22.csv", "mad22_pre256.csv"]:
        p = mdir / name
        print(f" {ok(p.exists())} {name:18s} {csv_rows(p) if p.exists() else '-'} rows")

    print("\n== MAD22 ==")
    for d in ["mad22_256", "mad22_256_pre256"]:
        p = ROOT / "data" / d
        n = sum(1 for _ in p.rglob("*.png")) if p.exists() else 0
        print(f" {ok(n >= 2135)} data/{d}: {n} aligned images (expect 2135)")
    print(f" {ok((ROOT / 'tools' / 'face_detection_yunet_2023mar.onnx').exists())} tools/face_detection_yunet_2023mar.onnx")

    print("\n== training runs ==")
    runs = ROOT / "runs"
    found = False
    for r in sorted(p for p in runs.iterdir() if p.is_dir()) if runs.exists() else []:
        found = True
        best = (r / "best.pt").exists()
        info = ""
        lp = r / "log.csv"
        if lp.exists():
            with open(lp, newline="") as f:
                rows = list(csv.DictReader(f))
            if rows:
                b = min(rows, key=lambda x: float(x["val_deer"]))
                info = f"| {len(rows)} epochs, best val D-EER {float(b['val_deer'])*100:.2f}% (epoch {b['epoch']})"
        res = sorted(x.name for x in r.glob("*_scores.csv"))
        print(f" {ok(best)} {r.name} {info}")
        for x in res:
            print(f"       MAD22 scores: {x}")
    if not found:
        print(" (no runs yet)")

    print("\n== suggested next step ==")
    have_gan = morph_counts["stylegan-interp-W"] >= 5000 and morph_counts["stylegan-interp-WPlus"] >= 5000
    if not have_gan:
        print(" StyleGAN morphs not found -> python get_data.py --all  (then python check_sizes.py)")
    elif not (mdir / "train.csv").exists():
        print(" -> python build_manifests.py")
    else:
        print(" StyleGAN data present: send me the output of check_sizes.py, then we add them to training.")


if __name__ == "__main__":
    main()