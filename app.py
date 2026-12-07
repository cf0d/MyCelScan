"""
MycelScan - web application.

Reads an executable as raw bytes, renders it as a grayscale image, and
classifies it as Malware or Benign with a fine-tuned ResNet18. The
server never executes an uploaded file and never writes its contents to
disk. Only the file's metadata, a small thumbnail of the byte image, and
the verdict are recorded (FR-09).

Anyone can scan a file. Creating an account and signing in lets a person
keep a private history of their own scans.

Run it with:  python app.py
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

MODEL_PATH = Path("models") / "mycelscan_resnet18_v1.7.pth"

MODEL_VERSION = "1.7"
MODEL_ACCURACY = 0.9692
MODEL_ARCHITECTURE = "ResNet18"
MODEL_SAMPLES = 3575

IMAGE_WIDTH = 1024
IMAGE_SIZE = (224, 224)

CLASS_NAMES = ["Benign", "Malware"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff"}
MAX_UPLOAD_BYTES = 1024 * 1024 * 1024   # 1 GB

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
# Without MYCELSCAN_SECRET a random key is used, so sessions reset on restart.
app.secret_key = os.environ.get("MYCELSCAN_SECRET") or os.urandom(32).hex()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

preprocess = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def load_model():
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

db.init_db(model_version=MODEL_VERSION, model_accuracy=MODEL_ACCURACY,
           architecture=MODEL_ARCHITECTURE, sample_count=MODEL_SAMPLES)
print(f"Database ready at {db.DB_PATH}.\n")


def describe_file_type(data, filename):
    suffix = Path(filename).suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return (f"{suffix.lstrip('.').upper()} image", True)
    if len(data) < 64 or data[:2] != b"MZ":
        return ("Not a Windows executable", False)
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


def sha256_of(data):
    return hashlib.sha256(data).hexdigest()


def bytes_to_image(data):
    """Lay raw bytes out as a grayscale image at the training width (1024)."""
    width = IMAGE_WIDTH
    usable = (len(data) // width) * width
    if usable == 0:
        raise ValueError("File is too small to render as an image.")
    array = np.frombuffer(data[:usable], dtype=np.uint8).reshape(-1, width)
    return Image.fromarray(array, mode="L")


def image_to_data_uri(img, max_side=700):
    preview = img
    if max(preview.width, preview.height) > max_side:
        ratio = max_side / max(preview.width, preview.height)
        preview = preview.resize(
            (max(1, int(preview.width * ratio)),
             max(1, int(preview.height * ratio))), Image.LANCZOS)
    buffer = io.BytesIO()
    preview.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def classify(img):
    square = img.convert("L").resize(IMAGE_SIZE, Image.LANCZOS)
    tensor = preprocess(square).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = F.softmax(MODEL(tensor), dim=1)[0]
    index = int(torch.argmax(probabilities))
    return {
        "verdict": CLASS_NAMES[index],
        "confidence": float(probabilities[index]) * 100,
        "scores": {name: float(probabilities[i]) * 100
                   for i, name in enumerate(CLASS_NAMES)},
        "model_input": square,
    }


def interpret(verdict, img):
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


def current_user_id():
    """The logged-in user's id, or None for a guest."""
    user_id = session.get("user_id")
    if db.user_exists(user_id):
        return user_id
    session.pop("user_id", None)
    session.pop("user_name", None)
    return None


def login_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if not current_user_id():
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapper


def recent_for(user_id, limit=3):
    if not user_id:
        return []
    return db.list_scan_history(user_id=user_id, limit=limit)


@app.template_filter("filesize")
def filesize_filter(num):
    try:
        num = float(num)
    except (TypeError, ValueError):
        return "-"
    for unit in ("B", "KB", "MB", "GB"):
        if num < 1024:
            return ("%d %s" % (num, unit)) if unit == "B" else ("%.1f %s" % (num, unit))
        num /= 1024
    return "%.1f TB" % num


@app.template_filter("nice_date")
def nice_date_filter(value, with_time=False):
    from datetime import datetime
    if not value:
        return "-"
    try:
        dt = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return str(value)
    if with_time:
        return dt.strftime("%b %d, %Y, %I:%M %p")
    return dt.strftime("%b %d, %Y")


@app.template_filter("duration")
def duration_filter(ms):
    try:
        ms = float(ms)
    except (TypeError, ValueError):
        return "-"
    if ms < 1000:
        return "%d ms" % ms
    return "%.1f s" % (ms / 1000.0)


@app.context_processor
def inject_globals():
    return {
        "active_model": db.get_active_model(),
        "user_name": session.get("user_name"),
    }


@app.route("/register", methods=["GET", "POST"])
def register():
    error = None
    name = email = ""
    if request.method == "POST":
        name = (request.form.get("name") or "").strip()
        email = (request.form.get("email") or "").strip()
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm") or ""
        if not name or not email or not password:
            error = "Please fill in every field."
        elif "@" not in email or "." not in email:
            error = "Please enter a valid email address."
        elif len(password) < 6:
            error = "Password must be at least 6 characters."
        elif password != confirm:
            error = "The two passwords don't match."
        elif db.email_exists(email):
            error = "An account with that email already exists."
        else:
            user_id = db.create_user(name, email, password)
            if user_id:
                session.clear()
                session["user_id"] = user_id
                session["user_name"] = name
                return redirect(url_for("history"))
            error = "Couldn't create that account. Try a different email."
    return render_template("register.html", error=error, name=name, email=email)


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    email = ""
    nxt = request.args.get("next") or request.form.get("next") or url_for("history")
    if request.method == "POST":
        email = (request.form.get("email") or "").strip()
        password = request.form.get("password") or ""
        user = db.authenticate_user(email, password)
        if user:
            session.clear()
            session["user_id"] = user["userID"]
            session["user_name"] = user["name"]
            return redirect(nxt)
        error = "That email and password don't match an account."
    return render_template("login.html", error=error, email=email, next=nxt)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))


@app.route("/")
def index():
    uid = current_user_id()
    return render_template("scan.html", recent=recent_for(uid),
                           max_mb=MAX_UPLOAD_BYTES // (1024 * 1024))


@app.route("/history")
@login_required
def history():
    uid = current_user_id()
    verdict = (request.args.get("verdict") or "").upper()
    search = (request.args.get("q") or "").strip()
    return render_template(
        "history.html",
        scans=db.list_scan_history(user_id=uid, verdict=verdict, search=search),
        stats=db.scan_statistics(user_id=uid),
        verdict=verdict, search=search,
        max_mb=MAX_UPLOAD_BYTES // (1024 * 1024))


@app.route("/history/<int:result_id>")
@login_required
def scan_detail(result_id):
    uid = current_user_id()
    scan = db.get_scan(result_id)
    if scan is None or scan["userID"] != uid:
        return render_template("not_found.html"), 404
    return render_template("scan_detail.html", scan=scan)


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

    file_id = db.create_file_record(filename, len(data), user_id,
                                    sha256=digest, file_type=file_type)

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
            img = bytes_to_image(data)
    except ValueError as exc:
        db.set_file_status(file_id, db.STATUS_REJECTED)
        return jsonify({"error": str(exc)}), 400
    except Exception:
        db.set_file_status(file_id, db.STATUS_REJECTED)
        return jsonify({"error": "Couldn't read that file as an image."}), 400

    db.set_file_status(file_id, db.STATUS_VALIDATED)
    db.set_file_status(file_id, db.STATUS_SCANNING)
    rendered_at = time.perf_counter()

    result = classify(img)
    finished = time.perf_counter()
    duration_ms = int((finished - started) * 1000)

    active_model = db.get_active_model()
    db.create_scan_result(
        classification=result["verdict"], file_id=file_id,
        model_id=active_model["modelID"] if active_model else None,
        confidence=result["confidence"], duration_ms=duration_ms,
        image_width=img.width, image_height=img.height)
    db.set_file_thumbnail(file_id, image_to_data_uri(img, max_side=96))
    db.set_file_status(file_id, db.STATUS_SCANNED)

    return jsonify({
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
        "input_size": f"{IMAGE_SIZE[0]} x {IMAGE_SIZE[1]}",
        "model_version": active_model["version"] if active_model else "-",
        "model_arch": active_model["architecture"] if active_model else "",
        "recorded": user_id is not None,
        "timings": {
            "validate_ms": int((read_at - started) * 1000),
            "render_ms": int((rendered_at - read_at) * 1000),
            "classify_ms": int((finished - rendered_at) * 1000),
            "total_ms": duration_ms,
        },
    })


@app.route("/api/recent")
def api_recent():
    rows = recent_for(current_user_id())
    return jsonify([
        {"resultID": r["resultID"], "fileName": r["fileName"],
         "classification": r["classification"]}
        for r in rows
    ])


@app.route("/healthz")
def healthz():
    return "ok", 200


@app.errorhandler(413)
def too_large(_):
    limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
    return jsonify({"error": f"That file is over the {limit_mb} MB limit."}), 413


if __name__ == "__main__":
    print("MycelScan is running at http://127.0.0.1:5000")
    print("Create an account from the sidebar to keep your scan history.")
    print("Press Ctrl+C to stop.\n")
    app.run(debug=False, port=5000)