"""
MycelScan - web application.

A local web interface that reads an executable as raw bytes, renders it
as a grayscale image, and classifies it as Malware or Benign with a
fine-tuned ResNet18.

The server never executes an uploaded file, and never writes its
contents to disk. The bytes are read into memory, turned into pixel
values, and discarded when the response is sent. Only the file's
metadata, a small thumbnail of the byte image, and the verdict are
recorded (FR-09).

Run it with:
    python app.py

Then open http://127.0.0.1:5000
"""

import base64
import hashlib
import io
import os
import time
from functools import wraps
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import (Flask, jsonify, redirect, render_template, request,
                   session, url_for)
from PIL import Image
from torchvision import models, transforms

import database as db

# ---------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------

MODEL_PATH = Path("models") / "mycelscan_resnet18.pth"

MODEL_VERSION = "1.0"
MODEL_ACCURACY = 0.9192
MODEL_ARCHITECTURE = "ResNet18"

IMAGE_WIDTH = 1024              # bytes per row, matches how the dataset was made
IMAGE_SIZE = (224, 224)         # what the model expects

# ImageFolder sorted the class folders alphabetically during training,
# so this order must stay exactly as it was: Benign = 0, Malware = 1.
CLASS_NAMES = ["Benign", "Malware"]

# Files with these extensions are treated as already-converted images.
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff"}

MAX_UPLOAD_BYTES = 50 * 1024 * 1024   # 50 MB, as stated on the upload screen

# ---------------------------------------------------------------

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.secret_key = os.environ.get("MYCELSCAN_SECRET", "mycelscan-dev-key")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

preprocess = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def load_model():
    """Rebuild the ResNet18 architecture and load the trained weights."""
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {MODEL_PATH}. Run Train.py first to create it."
        )

    state = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


print(f"Loading model on {device}...")
MODEL = load_model()
print("Model ready.")

db.init_db(model_version=MODEL_VERSION,
           model_accuracy=MODEL_ACCURACY,
           architecture=MODEL_ARCHITECTURE)
print(f"Database ready at {db.DB_PATH}.\n")


# ---------------------------------------------------------------
# File inspection
# ---------------------------------------------------------------

def describe_file_type(data: bytes, filename: str) -> tuple:
    """Identify the file from its header.

    Returns (description, is_executable). A Windows executable starts
    with the two bytes "MZ"; the PE header that follows says whether it
    is 32-bit (PE32) or 64-bit (PE32+).
    """
    suffix = Path(filename).suffix.lower()

    if suffix in IMAGE_EXTENSIONS:
        return (f"{suffix.lstrip('.').upper()} image", True)

    if len(data) < 64 or data[:2] != b"MZ":
        return ("Not a Windows executable", False)

    # The PE header offset lives at 0x3C in the DOS header.
    try:
        pe_offset = int.from_bytes(data[0x3C:0x40], "little")
        if data[pe_offset:pe_offset + 4] != b"PE\x00\x00":
            return ("MS-DOS executable", True)
        magic = int.from_bytes(data[pe_offset + 24:pe_offset + 26], "little")
        if magic == 0x20B:
            return ("PE32+ Windows executable", True)
        return ("PE32 Windows executable", True)
    except (IndexError, ValueError):
        return ("Windows executable", True)


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------
# Image handling
# ---------------------------------------------------------------

def choose_width(byte_count: int) -> int:
    """Pick a row width from the file size, as malware-image work does."""
    if byte_count < 10 * 1024:        return 32
    if byte_count < 30 * 1024:        return 64
    if byte_count < 60 * 1024:        return 128
    if byte_count < 100 * 1024:       return 256
    if byte_count < 200 * 1024:       return 384
    if byte_count < 500 * 1024:       return 512
    if byte_count < 1000 * 1024:      return 768
    return IMAGE_WIDTH


def bytes_to_image(data: bytes, width: int = None) -> Image.Image:
    """Lay raw file bytes out as a grayscale image.

    Each byte becomes one pixel from 0 (black) to 255 (white), written in
    rows `width` pixels across. Leftover bytes that do not fill a row are
    discarded.
    """
    width = width or choose_width(len(data))
    usable = (len(data) // width) * width
    if usable == 0:
        raise ValueError("File is too small to render as an image.")

    array = np.frombuffer(data[:usable], dtype=np.uint8).reshape(-1, width)
    return Image.fromarray(array, mode="L")


def image_to_data_uri(img: Image.Image, max_side: int = 700) -> str:
    """Encode an image as a base64 data URI so it can be sent as JSON."""
    preview = img
    if max(preview.width, preview.height) > max_side:
        ratio = max_side / max(preview.width, preview.height)
        preview = preview.resize(
            (max(1, int(preview.width * ratio)),
             max(1, int(preview.height * ratio))),
            Image.LANCZOS,
        )
    buffer = io.BytesIO()
    preview.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def classify(img: Image.Image):
    """Run one image through the model and return the verdict."""
    square = img.convert("L").resize(IMAGE_SIZE, Image.LANCZOS)
    tensor = preprocess(square).unsqueeze(0).to(device)

    with torch.no_grad():
        probabilities = F.softmax(MODEL(tensor), dim=1)[0]

    index = int(torch.argmax(probabilities))
    return {
        "verdict": CLASS_NAMES[index],
        "confidence": float(probabilities[index]) * 100,
        "scores": {
            name: float(probabilities[i]) * 100
            for i, name in enumerate(CLASS_NAMES)
        },
        "model_input": square,
    }


def interpret(verdict: str, img: Image.Image) -> str:
    """One sentence about what the texture suggests.

    This reads the image's own statistics; it is a description of the
    picture, not a second opinion from the model.
    """
    arr = np.asarray(img.resize((128, 128), Image.LANCZOS), dtype=np.float32)
    spread = float(arr.std())

    if verdict == "Malware":
        if spread > 70:
            return ("The large uniform noise band is typical of packed or "
                    "encrypted code, which malware often uses to hide.")
        return ("The texture lacks the clear code and data bands of an "
                "ordinary compiled program.")
    if spread > 70:
        return ("The texture is varied but matches patterns the model "
                "learned from legitimate software.")
    return ("Clear bands for code, data and resources are typical of "
            "ordinary compiled programs.")


# ---------------------------------------------------------------
# Identity
# ---------------------------------------------------------------

def current_user_id():
    return session.get("user_id")


def analyst_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if not session.get("analyst_id"):
            return redirect(url_for("signin"))
        return view(*args, **kwargs)
    return wrapper


@app.context_processor
def inject_globals():
    """Values every page needs: the sidebar model pill and the account block."""
    return {
        "active_model": db.get_active_model(),
        "user_name": session.get("user_name"),
        "analyst_name": session.get("analyst_name"),
    }


@app.route("/identify", methods=["POST"])
def identify():
    name = (request.form.get("name") or "").strip()
    if name:
        session["user_id"] = db.get_or_create_user(name)
        session["user_name"] = name
    return redirect(request.referrer or url_for("index"))


@app.route("/signin", methods=["GET", "POST"])
def signin():
    error = None
    if request.method == "POST":
        email = (request.form.get("email") or "").strip()
        password = request.form.get("password") or ""
        analyst = db.authenticate_analyst(email, password)
        if analyst:
            session["analyst_id"] = analyst["analystID"]
            session["analyst_name"] = analyst["name"]
            return redirect(url_for("train"))
        error = "That email and password don't match an analyst account."
    return render_template("signin.html", error=error)


@app.route("/signout")
def signout():
    session.clear()
    return redirect(url_for("index"))


# ---------------------------------------------------------------
# Pages
# ---------------------------------------------------------------

@app.route("/")
def index():
    return render_template(
        "scan.html",
        recent=db.list_scan_history(limit=3),
        max_mb=MAX_UPLOAD_BYTES // (1024 * 1024),
    )


@app.route("/history")
def history():
    verdict = (request.args.get("verdict") or "").upper()
    search = (request.args.get("q") or "").strip()
    return render_template(
        "history.html",
        scans=db.list_scan_history(verdict=verdict, search=search),
        stats=db.scan_statistics(),
        verdict=verdict,
        search=search,
        max_mb=MAX_UPLOAD_BYTES // (1024 * 1024),
    )


@app.route("/train")
@analyst_required
def train():
    return render_template("train.html", datasets=db.list_datasets())


@app.route("/evaluate")
@analyst_required
def evaluate():
    return render_template("evaluate.html", models=db.list_models())


# ---------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------

@app.route("/scan", methods=["POST"])
def scan():
    started = time.perf_counter()

    if "file" not in request.files:
        return jsonify({"error": "No file was sent."}), 400

    upload = request.files["file"]
    if not upload.filename:
        return jsonify({"error": "No file was selected."}), 400

    data = upload.read()
    user_id = current_user_id()
    filename = upload.filename

    digest = sha256_of(data) if data else None
    file_type, is_supported = describe_file_type(data, filename)

    # FR-01: record the upload. The contents are not stored.
    file_id = db.create_file_record(filename, len(data), user_id,
                                    sha256=digest, file_type=file_type)

    # FR-02: validate it.
    if not data:
        db.set_file_status(file_id, db.STATUS_REJECTED)
        return jsonify({"error": "That file is empty."}), 400

    if not is_supported:
        db.set_file_status(file_id, db.STATUS_REJECTED)
        return jsonify({
            "error": "invalid_format",
            "filename": filename,
            "message": (f"{filename} can't be scanned. MycelScan only accepts "
                        "Windows executable files (.exe). Choose an .exe file "
                        "and try again."),
        }), 400

    read_at = time.perf_counter()
    suffix = Path(filename).suffix.lower()

    try:
        if suffix in IMAGE_EXTENSIONS:
            source = "image"
            img = Image.open(io.BytesIO(data)).convert("L")
        else:
            source = "binary"
            img = bytes_to_image(data)       # FR-03, FR-04
    except ValueError as exc:
        db.set_file_status(file_id, db.STATUS_REJECTED)
        return jsonify({"error": str(exc)}), 400
    except Exception:
        db.set_file_status(file_id, db.STATUS_REJECTED)
        return jsonify({"error": "Couldn't read that file as an image."}), 400

    db.set_file_status(file_id, db.STATUS_VALIDATED)
    db.set_file_status(file_id, db.STATUS_SCANNING)
    rendered_at = time.perf_counter()

    result = classify(img)                   # FR-05, FR-06
    finished = time.perf_counter()
    duration_ms = int((finished - started) * 1000)

    # FR-09: record the classification.
    active_model = db.get_active_model()
    db.create_scan_result(
        classification=result["verdict"],
        file_id=file_id,
        model_id=active_model["modelID"] if active_model else None,
        confidence=result["confidence"],
        duration_ms=duration_ms,
        image_width=img.width,
        image_height=img.height,
    )
    db.set_file_thumbnail(file_id, image_to_data_uri(img, max_side=96))
    db.set_file_status(file_id, db.STATUS_SCANNED)

    return jsonify({                         # FR-07
        "verdict": result["verdict"],
        "confidence": result["confidence"],
        "scores": result["scores"],
        "interpretation": interpret(result["verdict"], img),
        "filename": filename,
        "filesize": len(data),
        "filetype": file_type,
        "sha256": digest,
        "source": source,
        "width": img.width,
        "height": img.height,
        "preview": image_to_data_uri(img),
        "model_input": image_to_data_uri(result["model_input"], max_side=120),
        "input_size": f"{IMAGE_SIZE[0]} × {IMAGE_SIZE[1]}",
        "model_version": active_model["version"] if active_model else "—",
        "model_arch": active_model["architecture"] if active_model else "",
        "recorded": user_id is not None,
        "timings": {
            "validate_ms": int((read_at - started) * 1000),
            "render_ms": int((rendered_at - read_at) * 1000),
            "classify_ms": int((finished - rendered_at) * 1000),
            "total_ms": duration_ms,
        },
    })


@app.route("/api/dataset")
@analyst_required
def api_dataset():
    """Count what is actually on disk for each dataset folder."""
    counts = {}
    missing = []
    total = 0

    for ds in db.list_datasets():
        path = ds["path"]
        if not path:
            continue
        folder = Path(path)
        if folder.is_dir():
            n = sum(1 for p in folder.iterdir()
                    if p.suffix.lower() in IMAGE_EXTENSIONS)
            counts[path] = n
            total += n
            db.update_dataset_count(ds["datasetID"], n)
        else:
            counts[path] = 0
            missing.append(path)

    return jsonify({"counts": counts, "missing": missing, "total": total})


@app.route("/api/evaluate", methods=["POST"])
@analyst_required
def api_evaluate():
    """Run the active model over the balanced set and score it.

    This is the same measurement Train.py prints at the end, run on
    demand so the Evaluate screen shows real numbers rather than
    remembered ones.
    """
    folder = Path("data_small")
    if not folder.is_dir():
        return jsonify({
            "error": "Couldn't find the data_small folder next to app.py. "
                     "Run build_dataset.py first."
        }), 400

    tp = tn = fp = fn = 0

    for label in ("Malware", "Benign"):
        class_dir = folder / label
        if not class_dir.is_dir():
            return jsonify({"error": f"Missing folder: {class_dir}"}), 400

        for image_path in class_dir.iterdir():
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(image_path) as img:
                    predicted = classify(img.convert("L"))["verdict"]
            except Exception:
                continue

            if label == "Malware":
                if predicted == "Malware": tp += 1
                else:                      fn += 1
            else:
                if predicted == "Malware": fp += 1
                else:                      tn += 1

    total = tp + tn + fp + fn
    if total == 0:
        return jsonify({"error": "No images found in data_small."}), 400

    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)

    model_id = request.json.get("modelID") if request.is_json else None
    if model_id:
        db.set_model_metrics(int(model_id), accuracy, precision, recall, f1)

    return jsonify({
        "accuracy": accuracy, "precision": precision,
        "recall": recall, "f1": f1,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn, "total": total,
    })


@app.route("/api/recent")
def api_recent():
    """Used to refresh the Recent scans panel after a scan."""
    rows = db.list_scan_history(limit=3)
    return jsonify([
        {"fileName": r["fileName"], "classification": r["classification"]}
        for r in rows
    ])


@app.errorhandler(413)
def too_large(_):
    limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
    return jsonify({"error": f"That file is over the {limit_mb} MB limit."}), 413


if __name__ == "__main__":
    print("MycelScan is running at http://127.0.0.1:5000")
    print("Analyst sign in:  analyst@mycelscan.local  /  mycelscan")
    print("Press Ctrl+C to stop.\n")
    app.run(debug=False, port=5000)
