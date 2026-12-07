"""
MycelScan - Step 1: Build a small, balanced dataset.

What this does:
  1. Takes all the Benign images from data/Benign
  2. Takes an equal number of Malware images, sampled evenly across all 17 families
  3. Resizes everything to 224x224 (the size ResNet18 expects)
  4. Saves the result into data_small/Malware and data_small/Benign

Run it with:
    python build_dataset.py
"""

import os
import random
from pathlib import Path
from PIL import Image

# ---------------------------------------------------------------
# SETTINGS - change these if you want a bigger or smaller dataset
# ---------------------------------------------------------------

SOURCE_DIR = Path("data")          # where the extracted dataset lives
OUTPUT_DIR = Path("data_small")    # where the balanced subset will be written
IMAGE_SIZE = (224, 224)            # ResNet18 input size
SEED = 42                          # keeps the random sampling reproducible

# The one folder that is NOT malware. Everything else is a malware family.
BENIGN_FOLDER = "Benign"

# How many images per class.
#   None  = use all the benign images available, and match that count with malware
#   a number = use exactly that many per class (useful later when you add more benign)
IMAGES_PER_CLASS = None

# ---------------------------------------------------------------


def list_images(folder: Path):
    """Return all .png files inside a folder."""
    return [f for f in folder.iterdir() if f.suffix.lower() == ".png"]


def resize_and_save(source_file: Path, dest_file: Path):
    """Open an image, convert to grayscale, resize, and save it."""
    with Image.open(source_file) as img:
        img = img.convert("L")                      # make sure it's grayscale
        img = img.resize(IMAGE_SIZE, Image.LANCZOS)  # LANCZOS = good quality downscale
        img.save(dest_file)


def main():
    random.seed(SEED)

    if not SOURCE_DIR.exists():
        print(f"ERROR: Could not find the '{SOURCE_DIR}' folder.")
        print("Make sure you are running this from the folder that contains data/")
        return

    # --- Find the benign folder and all the malware family folders ---
    all_folders = [f for f in SOURCE_DIR.iterdir() if f.is_dir()]
    benign_folder = SOURCE_DIR / BENIGN_FOLDER
    malware_folders = [f for f in all_folders if f.name != BENIGN_FOLDER]

    if not benign_folder.exists():
        print(f"ERROR: Could not find '{benign_folder}'")
        return

    print(f"Found {len(malware_folders)} malware families and 1 benign folder.\n")

    # --- Decide how many images we want per class ---
    benign_images = list_images(benign_folder)
    print(f"Benign images available: {len(benign_images)}")

    if IMAGES_PER_CLASS is None:
        target_count = len(benign_images)
    else:
        target_count = min(IMAGES_PER_CLASS, len(benign_images))

    print(f"Using {target_count} images per class (balanced).\n")

    # --- Create the output folders ---
    out_benign = OUTPUT_DIR / "Benign"
    out_malware = OUTPUT_DIR / "Malware"
    out_benign.mkdir(parents=True, exist_ok=True)
    out_malware.mkdir(parents=True, exist_ok=True)

    # --- Copy + resize the benign images ---
    chosen_benign = random.sample(benign_images, target_count)
    print("Processing benign images...")
    for i, src in enumerate(chosen_benign, start=1):
        resize_and_save(src, out_benign / src.name)
        if i % 100 == 0:
            print(f"  {i}/{target_count}")
    print(f"  Done: {target_count} benign images\n")

    # --- Sample malware evenly across the families ---
    # We ask each family for roughly the same number of images. If a small family
    # (like CoinMinerXMRig with 156) doesn't have enough, we take what it has and
    # make up the difference from the larger families afterwards.
    per_family = target_count // len(malware_folders)
    chosen_malware = []
    leftovers = []

    for family in malware_folders:
        images = list_images(family)
        take = min(per_family, len(images))
        picked = random.sample(images, take)
        chosen_malware.extend(picked)
        # anything we didn't take from this family stays available as backup
        remaining = [img for img in images if img not in picked]
        leftovers.extend(remaining)

    # Top up to the exact target if rounding or small families left us short
    shortfall = target_count - len(chosen_malware)
    if shortfall > 0:
        chosen_malware.extend(random.sample(leftovers, min(shortfall, len(leftovers))))

    print("Processing malware images...")
    for i, src in enumerate(chosen_malware, start=1):
        # prefix the family name so filenames stay unique and traceable
        dest_name = f"{src.parent.name}_{src.name}"
        resize_and_save(src, out_malware / dest_name)
        if i % 100 == 0:
            print(f"  {i}/{len(chosen_malware)}")
    print(f"  Done: {len(chosen_malware)} malware images\n")

    # --- Summary ---
    print("=" * 50)
    print("FINISHED")
    print(f"  {OUTPUT_DIR}/Benign  : {len(chosen_benign)} images")
    print(f"  {OUTPUT_DIR}/Malware : {len(chosen_malware)} images")
    print(f"  All images resized to {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}")
    print("=" * 50)


if __name__ == "__main__":
    main()