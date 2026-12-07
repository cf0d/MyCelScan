"""
MycelScan - the ResNet18 model, shared by app.py and Train.py.

Why a shared file?  The single most common way an image classifier
"breaks" after training is that the website prepares images slightly
differently from how training did. By building the model and the image
transforms in ONE place, app.py and Train.py cannot drift apart.

Nothing in here changes how your existing model was trained:
  * same ResNet18 with a 2-output final layer (fc)
  * same transforms: grayscale copied to 3 channels, ToTensor,
    ImageNet mean/std normalisation
  * same class order: Benign = 0, Malware = 1
"""

import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import random_split
from torchvision import datasets, models, transforms

import training

# ImageFolder sorts the class folders alphabetically, so this order must
# stay exactly as it is: Benign = 0, Malware = 1. Never reverse it.
CLASS_NAMES = ["Benign", "Malware"]
IMAGE_SIZE = (224, 224)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"GPU · {torch.cuda.get_device_name(device)}"
    return "CPU"


def build_transform():
    """The exact transforms Train.py has always used."""
    return transforms.Compose([
        # ResNet18 was trained on colour photos, so it expects 3 channels.
        # Grayscale(3) copies the single gray channel three times.
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),                       # pixels 0-255 -> 0.0-1.0
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_resnet18(pretrained: bool = False) -> nn.Module:
    """ResNet18 with its last layer swapped for our 2 classes."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model


def load_checkpoint(path, device: torch.device) -> nn.Module:
    """Rebuild the architecture, load trained weights, and prove it works.

    Raises FileNotFoundError or RuntimeError with a readable message if
    the file is missing or doesn't fit the ResNet18 shape.
    """
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint {path} not found.")

    model = build_resnet18(pretrained=False)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # A quick test run with a blank image: must give exactly 2 outputs.
    with torch.no_grad():
        out = model(torch.zeros(1, 3, *IMAGE_SIZE, device=device))
    if tuple(out.shape) != (1, len(CLASS_NAMES)):
        raise RuntimeError(f"{path} produced {tuple(out.shape)} outputs, expected (1, 2).")
    return model


# ---------------------------------------------------------------
# Scanning one uploaded file
# ---------------------------------------------------------------

_TRANSFORM = build_transform()


def classify(model, img: Image.Image, device: torch.device) -> dict:
    """Run one byte-image through the model and return the verdict.

    The resize step matches build_dataset.py (grayscale, LANCZOS, 224x224);
    the rest matches Train.py through build_transform().
    """
    t0 = time.perf_counter()
    square = img.convert("L").resize(IMAGE_SIZE, Image.LANCZOS)
    tensor = _TRANSFORM(square).unsqueeze(0).to(device)
    t1 = time.perf_counter()

    with torch.no_grad():
        # The model outputs two raw scores ("logits"). Softmax turns them
        # into two probabilities that add up to 100%.
        probabilities = F.softmax(model(tensor), dim=1)[0].cpu()
    t2 = time.perf_counter()

    index = int(torch.argmax(probabilities))
    return {
        "verdict": CLASS_NAMES[index],
        "confidence": float(probabilities[index]) * 100,
        "scores": {name: float(probabilities[i]) * 100
                   for i, name in enumerate(CLASS_NAMES)},
        "model_input": square,
        "preprocess_ms": (t1 - t0) * 1000,
        "infer_ms": (t2 - t1) * 1000,
    }


# ---------------------------------------------------------------
# Evaluation on dataset images
# ---------------------------------------------------------------

def _image_folder(data_dir):
    dataset = datasets.ImageFolder(data_dir)
    if dataset.class_to_idx != {"Benign": 0, "Malware": 1}:
        raise RuntimeError(
            f"{data_dir} has classes {dataset.class_to_idx}; expected exactly "
            "Benign (0) and Malware (1).")
    return dataset


def all_items(data_dir=training.DATA_DIR):
    """Every image in the dataset as (path, label) pairs."""
    return list(_image_folder(data_dir).samples)


def validation_items(version: str, data_dir=training.DATA_DIR,
                     default_split=0.8, default_seed=42):
    """The images this model version did NOT train on.

    New versions: Train.py wrote the list into the .json report card.
    The original v1.0 has no report card, so we repeat Train.py's split
    exactly - same folder, same 80/20, same seed (42), same random_split -
    which picks the same 198 images, as long as data_small hasn't changed.
    """
    report = training.read_report(version)
    if report and report.get("validation_files"):
        # Stored as paths relative to the project folder, e.g.
        # "data_small/Benign/abc.png" - forward slashes work on Windows too.
        items = [(str(rel), int(label)) for rel, label in report["validation_files"]]
        return items, "report"

    dataset = _image_folder(data_dir)
    train_size = int(default_split * len(dataset))
    val_size = len(dataset) - train_size
    _, val_subset = random_split(
        range(len(dataset)), [train_size, val_size],
        generator=torch.Generator().manual_seed(default_seed))
    return [dataset.samples[i] for i in val_subset.indices], "reproduced"


def evaluate_items(model, items, device, batch_size=32) -> dict:
    """Score a model on (path, label) pairs. Malware (1) is the positive class.

    Images are loaded the same way ImageFolder loads them during training
    (opened, converted to RGB, then build_transform()).
    """
    tp = tn = fp = fn = 0
    unreadable = 0

    for start in range(0, len(items), batch_size):
        tensors, labels = [], []
        for path, label in items[start:start + batch_size]:
            try:
                with Image.open(path) as img:
                    tensors.append(_TRANSFORM(img.convert("RGB")))
                labels.append(int(label))
            except (OSError, ValueError):
                unreadable += 1
        if not tensors:
            continue

        with torch.no_grad():
            predicted = model(torch.stack(tensors).to(device)).argmax(dim=1).cpu().tolist()

        for actual, guess in zip(labels, predicted):
            if actual == 1 and guess == 1:   tp += 1   # malware caught
            elif actual == 1:                fn += 1   # malware missed
            elif guess == 1:                 fp += 1   # false alarm
            else:                            tn += 1   # benign cleared

    return metrics_from_counts(tp, tn, fp, fn, unreadable)


def metrics_from_counts(tp, tn, fp, fn, unreadable=0) -> dict:
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall,
            "f1": f1, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "total": total, "unreadable": unreadable}
