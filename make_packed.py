import os, random, shutil, subprocess, tempfile
from pathlib import Path
import numpy as np
from PIL import Image

UPX = r"C:\Projects\mycelscan\upx.exe"
FOLDERS = [r"C:\Windows\System32", r"C:\Program Files", r"C:\Program Files (x86)"]
EXTRA = [os.path.expandvars(r"%USERPROFILE%\Downloads")]
MIN, MAX, W, LIMIT = 20 * 1024, 5 * 1024 * 1024, 1024, 1200
OUT = Path("data/Benign")
OUT.mkdir(parents=True, exist_ok=True)

# 1. real installers and anything else sitting in Downloads
saved = 0
for folder in EXTRA:
    for dirpath, dirs, names in os.walk(folder):
        for n in names:
            if not n.lower().endswith(".exe"):
                continue
            p = Path(dirpath) / n
            try:
                data = open(p, "rb").read()
            except OSError:
                continue
            u = (len(data) // W) * W
            if u == 0:
                continue
            a = np.frombuffer(data[:u], np.uint8).reshape(-1, W)
            Image.fromarray(a, "L").resize((224, 224), Image.LANCZOS).save(
                OUT / ("dl_%05d.png" % saved))
            saved += 1
print("downloads:", saved, "images")

# 2. packed copies of clean programs
files = []
for folder in FOLDERS:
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
random.seed(7)
random.shuffle(files)
print("candidates:", len(files))

tmp = Path(tempfile.mkdtemp())
packed = failed = 0
for p in files:
    if packed >= LIMIT:
        break
    work = tmp / p.name
    try:
        shutil.copy2(p, work)
        r = subprocess.run([UPX, "--best", "-qq", str(work)],
                           capture_output=True, timeout=60)
        if r.returncode != 0:
            failed += 1
            work.unlink(missing_ok=True)
            continue
        data = work.read_bytes()
        work.unlink(missing_ok=True)
        u = (len(data) // W) * W
        if u == 0:
            continue
        a = np.frombuffer(data[:u], np.uint8).reshape(-1, W)
        Image.fromarray(a, "L").resize((224, 224), Image.LANCZOS).save(
            OUT / ("packed_%05d.png" % packed))
        packed += 1
        if packed % 100 == 0:
            print("  packed", packed)
    except Exception:
        failed += 1

shutil.rmtree(tmp, ignore_errors=True)
print("packed:", packed, " upx refused:", failed)
print("data/Benign now:", len(list(OUT.glob("*.png"))), "images")