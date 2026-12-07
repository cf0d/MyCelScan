"""
MycelScan - Build the malware folders straight out of the Kaggle zip.

Why not just extract it
-----------------------
The zip holds 125,001 images and expands to about 58 GB, which takes
hours and needs that much free space on top of the zip itself. We only
need a few thousand images to balance against the benign images that
make_benign.py will generate, so this script reads just those out of
the zip and leaves the archive alone.

What it does
------------
  1. Opens the zip and works out which folders are malware families
  2. Takes PER_FAMILY images at random from each family
  3. Decompresses only those, resizes each to 224x224
  4. Writes them to data/<Family>/ and creates an empty data/Benign/

Run it from C:\\Projects\\mycelscan with:
    python sample_from_zip.py

or, if the zip is somewhere else or named unusually:
    python sample_from_zip.py "D:\\malware-images.zip"
"""

import io
import random
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image

# ---------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------

OUTPUT_DIR = Path("data")
BENIGN_FOLDER = "Benign"
IMAGE_SIZE = (224, 224)

# How many images to take from each malware family.
# 400 x 17 = 6,800, comfortably more than the benign images the laptop
# will generate. A family holding fewer simply contributes all of them.
PER_FAMILY = 400

# The dataset's own benign images are huge (some over 100 MB) and turn
# into a blur at 224x224 while malware stays sharp, which lets the model
# cheat. make_benign.py replaces them with properly sized ones, so they
# are skipped here.
TAKE_DATASET_BENIGN = False

SEED = 42

# ---------------------------------------------------------------


def locate_zip():
    """The zip given on the command line, or the biggest one sitting here."""
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        if not path.is_file():
            sys.exit(f"No such file: {path}")
        return path

    zips = sorted(Path(".").glob("*.zip"), key=lambda p: p.stat().st_size,
                  reverse=True)
    if not zips:
        sys.exit("No .zip file here. Pass its path:\n"
                 '    python sample_from_zip.py "D:\\\\malware-images.zip"')
    return zips[0]


def group_by_family(names):
    """Group image entries by the folder they sit in.

    Paths inside the zip look like  <maybe a top folder>/<Family>/<file>.png
    so the family is the folder directly above the image.
    """
    families = defaultdict(list)
    for name in names:
        if not name.lower().endswith(".png") or name.endswith("/"):
            continue
        parts = name.split("/")
        if len(parts) < 2:
            continue
        families[parts[-2]].append(name)
    return families


def main():
    random.seed(SEED)

    zip_path = locate_zip()
    size_gb = zip_path.stat().st_size / (1024 ** 3)
    print(f"Reading {zip_path.name}  ({size_gb:.1f} GB)")
    print("Listing contents - this takes a minute for a zip this big...\n")

    with zipfile.ZipFile(zip_path) as archive:
        families = group_by_family(archive.namelist())

        if not families:
            sys.exit("No .png images found inside that zip.")

        print(f"Found {len(families)} folders:\n")
        for name in sorted(families):
            print(f"  {name:<28} {len(families[name]):7,} images")

        malware = {k: v for k, v in families.items() if k != BENIGN_FOLDER}
        if not malware:
            sys.exit(f"Only a '{BENIGN_FOLDER}' folder found - "
                     "nothing to sample.")

        print(f"\nTaking up to {PER_FAMILY} from each of "
              f"{len(malware)} malware families...\n")

        total = 0
        for family in sorted(malware):
            entries = malware[family]
            chosen = random.sample(entries, min(PER_FAMILY, len(entries)))

            dest = OUTPUT_DIR / family
            dest.mkdir(parents=True, exist_ok=True)

            saved = 0
            for entry in chosen:
                try:
                    raw = archive.read(entry)
                    with Image.open(io.BytesIO(raw)) as img:
                        img = img.convert("L").resize(IMAGE_SIZE, Image.LANCZOS)
                        img.save(dest / Path(entry).name)
                    saved += 1
                except (OSError, ValueError, zipfile.BadZipFile):
                    continue

            total += saved
            print(f"  {family:<28} {saved:5d} saved")

        if TAKE_DATASET_BENIGN and BENIGN_FOLDER in families:
            dest = OUTPUT_DIR / BENIGN_FOLDER
            dest.mkdir(parents=True, exist_ok=True)
            for entry in families[BENIGN_FOLDER]:
                try:
                    with Image.open(io.BytesIO(archive.read(entry))) as img:
                        img = img.convert("L").resize(IMAGE_SIZE, Image.LANCZOS)
                        img.save(dest / Path(entry).name)
                except (OSError, ValueError):
                    continue

    # Empty, ready for make_benign.py to fill.
    (OUTPUT_DIR / BENIGN_FOLDER).mkdir(parents=True, exist_ok=True)

    used = sum(f.stat().st_size for f in OUTPUT_DIR.rglob("*.png"))
    print("\n" + "=" * 58)
    print("FINISHED")
    print(f"  {total:,} malware images written to {OUTPUT_DIR}/")
    print(f"  Disk used: {used / (1024 ** 2):.0f} MB")
    print(f"  {OUTPUT_DIR}/{BENIGN_FOLDER}/ is empty, ready for make_benign.py")
    print("=" * 58)
    print("\nNext:")
    print("  python make_benign.py      (fills data\\Benign from this PC)")
    print("  python build_dataset.py    (rebuilds the balanced set)")
    print("  python Train.py            (retrains)")


if __name__ == "__main__":
    main()