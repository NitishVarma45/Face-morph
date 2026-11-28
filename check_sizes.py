from pathlib import Path
from PIL import Image
from collections import defaultdict

root = Path("data/ffhq_morphs")
folders = defaultdict(list)
for p in root.rglob("*.png"):
    folders[p.parent].append(p)

if not folders:
    print("No PNGs found. Top-level contents:")
    for p in sorted(root.iterdir()):
        print(" ", p.name)
for d, fs in sorted(folders.items()):
    print(d.relative_to(root), Image.open(sorted(fs)[0]).size, len(fs), "files")