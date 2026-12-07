import sys
from pathlib import Path
import numpy as np
from PIL import Image

MIN, MAX, W, SIZE = 20*1024, 5*1024*1024, 1024, (224, 224)
src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("benign_downloads")
out = Path("data/Benign")
out.mkdir(parents=True, exist_ok=True)

saved = skipped = 0
for p in src.rglob("*.exe"):
    try:
        if not (MIN <= p.stat().st_size <= MAX):
            skipped += 1; continue
        data = open(p, "rb").read()
        u = (len(data) // W) * W
        if u == 0:
            skipped += 1; continue
        a = np.frombuffer(data[:u], np.uint8).reshape(-1, W)
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in p.stem)[:30]
        Image.fromarray(a, "L").resize(SIZE, Image.LANCZOS).save(out / f"web_{saved:04d}_{safe}.png")
        saved += 1
    except Exception:
        skipped += 1
print(f"saved {saved}, skipped {skipped}")
print("data/Benign now:", len(list(out.glob("*.png"))))
