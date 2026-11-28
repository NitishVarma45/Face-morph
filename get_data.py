"""
Download FFHQ-Morphs (Idiap, Zenodo record 14752744) into ./data/ffhq_morphs
- resumable (re-run the script if your connection drops)
- verifies md5 against the checksums listed on the Zenodo record
- extracts each archive after a successful check

Usage (run from inside the FMDLW folder):
    python get_data.py            # documentation + landmark + diffae (~1.5 GB)
    python get_data.py --all      # also both StyleGAN sets (+~11 GB)
"""
import argparse
import hashlib
import os
import sys
import tarfile
import urllib.request
from urllib.error import HTTPError

BASE = "https://zenodo.org/records/14752744/files"
FILES = {  # name: (md5, size_label, in_default_set)
    "FFHQ-Morphs_documentation.tar.gz":      ("909ac4236216722e72a52116c99bc428", "1.2 MB", True),
    "FFHQ-Morphs_landmark-combined.tar.gz":  ("f34affed1611ac7519a9c4615b61e507", "497 MB", True),
    "FFHQ-Morphs_landmark-complete.tar.gz":  ("c7a1067a815f6c99f95311dc87ca537c", "491 MB", True),
    "FFHQ-Morphs_diffae.tar.gz":             ("fd5409c4343354b40505fab290dfc3e9", "533 MB", True),
    "FFHQ-Morphs_stylegan-interp-W.tar.gz":     ("e5edaf805c73cb24c65cfeaa44ce4a10", "5.6 GB", False),
    "FFHQ-Morphs_stylegan-interp-WPlus.tar.gz": ("93c729368846cebc925b7e131be951d3", "5.7 GB", False),
}
OUT = os.path.join("data", "ffhq_morphs")


def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download(name, dest):
    url = f"{BASE}/{name}?download=1"
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except HTTPError as e:
        if e.code == 416:  # already fully downloaded
            return
        raise
    mode = "ab" if (have and resp.status == 206) else "wb"
    done = have if mode == "ab" else 0
    with open(dest, mode) as f:
        while True:
            b = resp.read(1 << 20)
            if not b:
                break
            f.write(b)
            done += len(b)
            print(f"\r  {done / 1e6:9.1f} MB", end="", flush=True)
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="include StyleGAN sets (~11 GB)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    for name, (md5, size, default) in FILES.items():
        if not default and not args.all:
            continue
        dest = os.path.join(OUT, name)
        marker = dest + ".extracted"
        if os.path.exists(marker):
            print(f"[skip] {name} (already extracted)")
            continue
        print(f"[get ] {name} ({size})")
        download(name, dest)
        if md5sum(dest) != md5:
            sys.exit(f"[FAIL] md5 mismatch for {name}. Delete it and re-run.")
        print("  md5 OK, extracting...")
        with tarfile.open(dest) as t:
            t.extractall(OUT)
        open(marker, "w").close()

    print("\nDone. Archives + extracted data are in", OUT)


if __name__ == "__main__":
    main()
