import os, random
from pathlib import Path
import numpy as np
from PIL import Image

FOLDERS = [r"C:\Windows\System32", r"C:\Program Files", r"C:\Program Files (x86)"]
MIN, MAX, W = 20 * 1024, 5 * 1024 * 1024, 1024
OUT = Path("data/Benign")
OUT.mkdir(parents=True, exist_ok=True)

files = []
for folder in FOLDERS:
    print("scanning", folder)
    for dirpath, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in ("WindowsApps", "WinSxS")]
        for n in names:
            if n.lower().endswith(".exe"):
                p = Path(dirpath) / n
                try:
                    if MIN <= p.stat().st_size <= MAX:
                        files.append(p)
                except OSError:
                    pass

print("found", len(files), "exe files")
random.seed(42)
random.shuffle(files)

saved = 0
for p in files:
    try:
        data = open(p, "rb").read()
        u = (len(data) // W) * W
        if u == 0:
            continue
        a = np.frombuffer(data[:u], np.uint8).reshape(-1, W)
        img = Image.fromarray(a, "L").resize((224, 224), Image.LANCZOS)
        img.save(OUT / ("sys_%05d.png" % saved))
        saved += 1
    except Exception:
        pass

print("saved", saved, "images to", OUT)