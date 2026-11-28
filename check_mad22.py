import sys
from collections import Counter
from pathlib import Path
from PIL import Image

root = Path(sys.argv[1])
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    fs = sorted(p for p in d.rglob("*") if p.is_file())
    ext = Counter(p.suffix.lower() for p in fs)
    sizes = Counter(Image.open(p).size for p in fs[:30] if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
    print(f"{d.name}: {len(fs)} files {dict(ext)} sizes(first 30)={sizes.most_common(3)}")
    print("   e.g.", [p.name for p in fs[:3]])
print("\nother items in Data:", [p.name for p in root.iterdir() if p.is_file()])
print("items in parent folder:", [p.name for p in root.parent.iterdir()])