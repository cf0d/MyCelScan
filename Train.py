"""
MycelScan - Step 2: Train ResNet18 to classify Malware vs Benign.

What this does:
  1. Loads the balanced images from data_small/
  2. Splits them into training (80%) and validation (20%) sets
  3. Loads ResNet18 pretrained on ImageNet
  4. Replaces the final layer so it outputs 2 classes instead of 1000
  5. Freezes the early layers, trains only layer4 and the new final layer
  6. After every epoch, keeps the BEST epoch so far (highest validation
     accuracy) - not just whatever the last epoch happened to be
  7. Prints accuracy, precision, recall and a confusion matrix for that
     best epoch
  8. Saves it as a NEW version, e.g. models/mycelscan_resnet18_v1.1.pth,
     plus a .json report card. Your original mycelscan_resnet18.pth is
     never overwritten.

Run it from PowerShell with:
    python Train.py

Or change settings for one run:
    python Train.py --epochs 15 --lr 0.0005

The website's Train model page runs this same file in the background.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets

import ml
import training

# ---------------------------------------------------------------
# SETTINGS  (the website reads these as its default values)
# ---------------------------------------------------------------

DATA_DIR = training.DATA_DIR       # data_small
MODEL_DIR = training.MODEL_DIR     # models

BATCH_SIZE = 32        # how many images the GPU processes at once
EPOCHS = 10            # how many times we go through the whole dataset
LEARNING_RATE = 0.001
TRAIN_SPLIT = 0.8      # 80% training, 20% validation
SEED = 42

# ---------------------------------------------------------------


class Progress:
    """Writes one JSON line per event so the website can follow along.

    When you run Train.py by hand there is no progress file, and this
    does nothing - you just see the normal printed output.
    """

    def __init__(self, path):
        self.path = Path(path) if path else None
        self._last_batch = 0.0

    def emit(self, kind, **data):
        if not self.path:
            return
        data["type"] = kind
        data["time"] = time.time()
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(data) + "\n")

    def batch(self, epoch, batch, batches):
        # At most ~3 updates a second, plus always the last batch.
        now = time.time()
        if batch == batches or now - self._last_batch > 0.3:
            self._last_batch = now
            self.emit("batch", epoch=epoch, batch=batch, batches=batches)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the MycelScan ResNet18.")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--lr", type=float, default=LEARNING_RATE)
    p.add_argument("--split", type=float, default=TRAIN_SPLIT,
                   help="fraction used for training, e.g. 0.8")
    p.add_argument("--version", default=None,
                   help="version to save as, e.g. 1.1 (default: next free number)")
    p.add_argument("--progress-file", default=None, help=argparse.SUPPRESS)
    p.add_argument("--stop-file", default=None, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def save_atomically(obj, path: Path, as_json=False):
    """Write to a temporary file first, then swap it into place.

    If the run is stopped or crashes in the middle of saving, the old
    file is still whole - you never end up with half a checkpoint.
    """
    tmp = path.with_name(path.name + ".tmp")
    if as_json:
        tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    else:
        torch.save(obj, tmp)
    os.replace(tmp, path)


class TrainingError(Exception):
    """A problem we can explain in plain words (missing folder, etc.)."""


def main(argv=None):
    args = parse_args(argv)
    progress = Progress(args.progress_file)
    try:
        return run(args, progress)
    except TrainingError as exc:
        print(f"ERROR: {exc}")
        progress.emit("error", message=str(exc))
        return training.EXIT_FAILED
    except Exception as exc:
        progress.emit("error", message=f"{type(exc).__name__}: {exc}")
        raise


def run(args, progress):
    # Imported here (not at the top) so app.py can read this file's
    # settings without needing scikit-learn just to start the website.
    from sklearn.metrics import classification_report, confusion_matrix

    torch.manual_seed(SEED)

    def stop_requested():
        return bool(args.stop_file) and Path(args.stop_file).exists()

    # --- Which version are we creating? ---
    version = args.version or training.next_version(training.discover_versions())
    if version == training.ORIGINAL_VERSION:
        raise TrainingError("Version 1.0 is your original model and can't be overwritten.")
    save_path = training.checkpoint_path(version)
    report_path = training.report_path(version)
    if save_path.exists():
        raise TrainingError(f"{save_path} already exists - choose another --version.")

    # --- Pick GPU if available, otherwise CPU ---
    device = ml.pick_device()
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}\n")

    # --- How to prepare each image before it goes into the model ---
    # (defined in ml.py so the website uses exactly the same steps)
    # Grayscale(3) duplicates the single gray channel into 3 channels, because
    # ResNet18 was trained on colour photos and expects 3 channels.
    # Normalize uses the standard ImageNet mean/std values that the pretrained
    # model was originally trained with.
    transform = ml.build_transform()

    # --- Load the dataset ---
    # ImageFolder automatically uses the folder names as class labels.
    # data_small/Benign -> label 0, data_small/Malware -> label 1 (alphabetical)
    if not DATA_DIR.exists():
        raise TrainingError(f"Could not find '{DATA_DIR}'. Run build_dataset.py first.")

    full_dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
    class_names = full_dataset.classes
    if full_dataset.class_to_idx != {"Benign": 0, "Malware": 1}:
        raise TrainingError(
            f"expected exactly the folders Benign and Malware in {DATA_DIR}, "
            f"found {class_names}.")
    print(f"Classes found: {class_names}")
    print(f"Total images: {len(full_dataset)}\n")

    # --- Split into training and validation ---
    train_size = int(args.split * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )
    print(f"Training images:   {train_size}")
    print(f"Validation images: {val_size}\n")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    progress.emit("start", version=version, total=len(full_dataset),
                  train=train_size, val=val_size,
                  device=ml.describe_device(device))

    # --- Load pretrained ResNet18 ---
    # ml.build_resnet18 loads ImageNet weights and swaps the final layer
    # (originally 1000 ImageNet classes) for a new one with our 2 classes.
    print("Loading pretrained ResNet18...")
    model = ml.build_resnet18(pretrained=True)

    # Freeze every layer so they don't get updated during training.
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze the last convolutional block so it can adapt to malware images,
    # and the new final layer, which is what learns Malware vs Benign.
    for param in model.layer4.parameters():
        param.requires_grad = True
    for param in model.fc.parameters():
        param.requires_grad = True

    model = model.to(device)
    progress.emit("model_ready")

    # --- Loss function and optimizer ---
    criterion = nn.CrossEntropyLoss()
    # Only pass the trainable parameters to the optimizer.
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=args.lr)

    # --- Training loop ---
    MODEL_DIR.mkdir(exist_ok=True)
    history = []
    best = None          # the epoch with the highest validation accuracy
    stopped = False

    print("\nStarting training...\n")
    for epoch in range(1, args.epochs + 1):
        # ---- training phase ----
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        batches = len(train_loader)

        for batch_no, (images, labels) in enumerate(train_loader, start=1):
            if stop_requested():
                stopped = True
                break
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()          # clear gradients from the last step
            outputs = model(images)        # forward pass
            loss = criterion(outputs, labels)
            loss.backward()                # calculate gradients
            optimizer.step()               # update the weights

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            progress.batch(epoch, batch_no, batches)

        if stopped:
            print(f"\nStop requested during epoch {epoch}; that epoch is discarded.")
            break

        train_loss = running_loss / total
        train_acc = 100 * correct / total

        # ---- validation phase ----
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0

        with torch.no_grad():   # no gradient tracking needed when just evaluating
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_correct += (predicted == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_loss / val_total
        val_acc = 100 * val_correct / val_total

        row = {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
               "val_loss": val_loss, "val_acc": val_acc}
        history.append(row)

        # ---- keep the best epoch ----
        # "Best" = highest validation accuracy; if two epochs tie, the one
        # with the lower validation loss wins.
        improved = (best is None or val_acc > best["val_acc"] or
                    (val_acc == best["val_acc"] and val_loss < best["val_loss"]))
        marker = ""
        if improved:
            best = dict(row)
            save_atomically(model.state_dict(), save_path)
            marker = "  <- best so far, saved"

        print(f"Epoch {epoch:2d}/{args.epochs}  |  "
              f"train loss {train_loss:.4f}  acc {train_acc:5.2f}%  |  "
              f"val loss {val_loss:.4f}  acc {val_acc:5.2f}%{marker}")
        progress.emit("epoch", **row)
        if improved:
            progress.emit("checkpoint", **best, path=str(save_path))

        if stop_requested():
            stopped = True
            print("\nStop requested; finishing with the best epoch so far.")
            break

    if best is None:
        print("\nStopped before any epoch finished - nothing was saved.")
        progress.emit("stopped", saved=False)
        return training.EXIT_STOPPED

    # --- Final evaluation of the BEST epoch, with detailed metrics ---
    progress.emit("evaluating", epoch=best["epoch"])
    print("\n" + "=" * 55)
    print(f"FINAL EVALUATION ON VALIDATION SET  (best epoch: {best['epoch']})")
    print("=" * 55)

    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_predictions.extend(predicted.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())

    print("\nConfusion matrix:")
    print("(rows = actual, columns = predicted)")
    print(f"          {class_names[0]:>10} {class_names[1]:>10}")
    cm = confusion_matrix(all_labels, all_predictions, labels=[0, 1])
    for i, row in enumerate(cm):
        print(f"{class_names[i]:>9} {row[0]:>10} {row[1]:>10}")

    print("\nDetailed metrics:")
    print(classification_report(
        all_labels, all_predictions,
        labels=[0, 1],
        target_names=class_names,
        digits=4,
        zero_division=0,
    ))

    # Malware (1) is the "positive" class: catching it is the goal.
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    metrics = ml.metrics_from_counts(tp, tn, fp, fn)

    # --- The report card the website reads ---
    validation_files = [
        (Path(full_dataset.samples[i][0]).as_posix(), int(full_dataset.samples[i][1]))
        for i in val_dataset.indices
    ]
    report = {
        "version": version,
        "architecture": "ResNet18",
        "created": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": save_path.as_posix(),
        "device": ml.describe_device(device),
        "settings": {"epochs": args.epochs, "batch_size": args.batch_size,
                     "learning_rate": args.lr, "train_split": args.split,
                     "seed": SEED, "image_size": list(ml.IMAGE_SIZE)},
        "class_to_idx": full_dataset.class_to_idx,
        "samples": {"total": len(full_dataset), "train": train_size, "val": val_size},
        "stopped_early": stopped,
        "epochs_completed": len(history),
        "best_epoch": best["epoch"],
        "history": history,
        "validation_metrics": metrics,
        "validation_files": validation_files,
    }
    save_atomically(report, report_path, as_json=True)

    print(f"Best epoch {best['epoch']} saved to: {save_path}")
    print(f"Report card saved to:  {report_path}")
    progress.emit("final", best_epoch=best["epoch"], metrics=metrics,
                  path=str(save_path), stopped=stopped)
    return training.EXIT_STOPPED if stopped else training.EXIT_DONE


if __name__ == "__main__":
    sys.exit(main())
