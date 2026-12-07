"""
MycelScan - model files and background training jobs.

Two jobs live here. Neither needs PyTorch, so this file is safe to import
from both app.py and Train.py.

1. MODEL FILES
   Each model version has its own checkpoint file in models/:

       v1.0  ->  models/mycelscan_resnet18.pth        (your original model)
       v1.1  ->  models/mycelscan_resnet18_v1.1.pth
       v1.2  ->  models/mycelscan_resnet18_v1.2.pth   ... and so on

   A new training run always writes a NEW file, so the original
   mycelscan_resnet18.pth is never overwritten.
   Next to each new checkpoint, Train.py writes a small .json "report
   card": the settings used, the per-epoch numbers, and which images were
   kept aside for validation (so evaluation can use exactly those).

2. TRAINING JOBS
   When an analyst presses "Start training", the website starts Train.py
   as a separate Python process - the same thing as typing
   `python Train.py` in PowerShell, just launched for you. Because it is a
   separate process, the website keeps responding while the GPU trains.

   Train.py writes one line of JSON per event (batch done, epoch done,
   checkpoint saved...) to runs/<id>/progress.jsonl. The Train page asks
   for /api/train/status every second, and this file reads those lines
   back. Stopping works by creating a STOP file that Train.py checks
   between batches, so it can finish cleanly instead of being killed
   half-way through writing a file.
"""

import json
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path("models")
RUNS_DIR = Path("runs")
DATA_DIR = Path("data_small")

ORIGINAL_VERSION = "1.0"
ORIGINAL_CHECKPOINT = MODEL_DIR / "mycelscan_resnet18.pth"

# The image types torchvision's ImageFolder reads. Anything else in the
# dataset folders is skipped by training, so we report it as skipped.
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm",
                  ".tif", ".tiff", ".webp"}

EXPECTED_CLASSES = ["Benign", "Malware"]   # alphabetical -> Benign 0, Malware 1
MIN_IMAGES_PER_CLASS = 10

# Exit codes Train.py uses, so the website can tell what happened.
EXIT_DONE = 0
EXIT_FAILED = 1
EXIT_STOPPED = 2


# ---------------------------------------------------------------
# Model files and versions
# ---------------------------------------------------------------

_VERSION_FILE = re.compile(r"^mycelscan_resnet18_v(\d+)\.(\d+)\.pth$")


def checkpoint_path(version: str) -> Path:
    """Where the weights for a given model version live."""
    if version == ORIGINAL_VERSION:
        return ORIGINAL_CHECKPOINT
    return MODEL_DIR / f"mycelscan_resnet18_v{version}.pth"


def report_path(version: str) -> Path:
    """The .json report card written next to a checkpoint by Train.py."""
    return checkpoint_path(version).with_suffix(".json")


def read_report(version: str):
    path = report_path(version)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _parse_version(text):
    match = re.fullmatch(r"(\d+)\.(\d+)", str(text or "").strip())
    return (int(match.group(1)), int(match.group(2))) if match else None


def discover_versions():
    """Versions that have a checkpoint file in models/."""
    found = []
    if ORIGINAL_CHECKPOINT.exists():
        found.append(ORIGINAL_VERSION)
    if MODEL_DIR.is_dir():
        for path in MODEL_DIR.iterdir():
            match = _VERSION_FILE.match(path.name)
            if match:
                found.append(f"{int(match.group(1))}.{int(match.group(2))}")
    return found


def next_version(existing) -> str:
    """1.0 -> 1.1 -> 1.2 ... always one above the highest seen."""
    parsed = [v for v in (_parse_version(x) for x in existing) if v]
    parsed.append(_parse_version(ORIGINAL_VERSION))
    major, minor = max(parsed)
    return f"{major}.{minor + 1}"


# ---------------------------------------------------------------
# Dataset check (runs before training starts)
# ---------------------------------------------------------------

def inspect_dataset(data_dir: Path = DATA_DIR) -> dict:
    """Count what is on disk and look for problems that would break training.

    The most important check: ImageFolder turns EVERY sub-folder into a
    class, in alphabetical order. If someone added a third folder, the
    labels would shift and Malware would no longer be number 1. So we
    insist on exactly Benign and Malware.
    """
    result = {"path": str(data_dir), "ok": False, "counts": {},
              "skipped": [], "problems": [], "total": 0}

    if not data_dir.is_dir():
        result["problems"].append(
            f"Couldn't find the {data_dir} folder next to app.py. "
            "Run build_dataset.py first.")
        return result

    folders = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    extra = [f for f in folders if f not in EXPECTED_CLASSES]
    missing = [c for c in EXPECTED_CLASSES if c not in folders]
    if missing:
        result["problems"].append("Missing folder(s): " + ", ".join(missing))
    if extra:
        result["problems"].append(
            "Extra folder(s) " + ", ".join(extra) + " would be treated as extra "
            "classes and shift the labels. Move them out of " + str(data_dir) + ".")

    for cls in EXPECTED_CLASSES:
        folder = data_dir / cls
        if not folder.is_dir():
            result["counts"][cls] = 0
            continue
        n = 0
        for path in folder.iterdir():
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                n += 1
            elif path.is_file():
                result["skipped"].append(f"{cls}/{path.name}")
        result["counts"][cls] = n
        if n < MIN_IMAGES_PER_CLASS:
            result["problems"].append(
                f"{cls} has only {n} images (need at least {MIN_IMAGES_PER_CLASS}).")

    result["total"] = sum(result["counts"].values())
    result["ok"] = not result["problems"]
    return result


# ---------------------------------------------------------------
# Training settings check
# ---------------------------------------------------------------

def validate_settings(raw: dict, defaults: dict) -> dict:
    """Turn the form values into safe numbers, or raise ValueError."""
    def number(key, kind, low, high):
        value = raw.get(key, defaults[key])
        try:
            value = kind(value)
        except (TypeError, ValueError):
            raise ValueError(f"{key.replace('_', ' ').capitalize()} must be a number.")
        if not (low <= value <= high):
            raise ValueError(
                f"{key.replace('_', ' ').capitalize()} must be between {low} and {high}.")
        return value

    return {
        "epochs": number("epochs", int, 1, 100),
        "batch_size": number("batch_size", int, 1, 256),
        "learning_rate": number("learning_rate", float, 0.000001, 1.0),
        "train_split": number("train_split", float, 0.5, 0.95),
    }


# ---------------------------------------------------------------
# Background training job
# ---------------------------------------------------------------

class TrainingManager:
    """Starts Train.py in the background and reports on it.

    Only one run at a time - a laptop GPU should not train two models at
    once.
    """

    def __init__(self, on_finished=None, script="Train.py"):
        self._lock = threading.Lock()
        self._job = None
        self._on_finished = on_finished   # called once, when a run ends
        self._script = script

    # ---- starting and stopping ----------------------------------

    def is_running(self) -> bool:
        job = self._job
        return bool(job and job["process"].poll() is None)

    def start(self, settings: dict, version: str, analyst_id=None) -> dict:
        with self._lock:
            if self.is_running():
                raise RuntimeError("A training run is already in progress.")

            run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
            run_dir = RUNS_DIR / run_id
            run_dir.mkdir(parents=True, exist_ok=True)

            command = [
                sys.executable, "-u", self._script,
                "--version", version,
                "--epochs", str(settings["epochs"]),
                "--batch-size", str(settings["batch_size"]),
                "--lr", repr(settings["learning_rate"]),
                "--split", repr(settings["train_split"]),
                "--progress-file", str(run_dir / "progress.jsonl"),
                "--stop-file", str(run_dir / "STOP"),
            ]
            (run_dir / "settings.json").write_text(
                json.dumps({"version": version, **settings}, indent=2),
                encoding="utf-8")

            log = open(run_dir / "log.txt", "w", encoding="utf-8")
            # sys.executable is the Python running the website - the one
            # inside your venv - so training uses the same CUDA PyTorch.
            process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT,
                cwd=str(Path.cwd()),
                env={**_child_env()},
            )

            self._job = {
                "id": run_id, "dir": run_dir, "version": version,
                "settings": settings, "analyst_id": analyst_id,
                "process": process, "log": log,
                "started": time.time(), "finished": None,
                "outcome": None, "model_id": None, "stop_requested": False,
            }
            threading.Thread(target=self._watch, args=(self._job,),
                             daemon=True).start()
            return self.status()

    def stop(self) -> dict:
        job = self._job
        if not job or job["process"].poll() is not None:
            raise RuntimeError("No training run is in progress.")
        # Ask nicely: Train.py notices this file between batches, finishes
        # the current step and exits. Any checkpoint already saved stays.
        (job["dir"] / "STOP").write_text("stop requested\n", encoding="utf-8")
        job["stop_requested"] = True
        return self.status()

    def clear(self):
        """Forget a finished run so the page shows "Start training" again.

        The run's files stay in runs/ - only the on-screen state is reset.
        """
        with self._lock:
            if self.is_running():
                raise RuntimeError("A training run is still in progress.")
            if self._job and self._job["outcome"] is None:
                raise RuntimeError("The last run is still being saved.")
            self._job = None

    def _watch(self, job):
        """Wait for Train.py to exit, then record the new model."""
        code = job["process"].wait()
        job["log"].close()

        if code == EXIT_DONE:
            outcome = "done"
        elif code == EXIT_STOPPED:
            outcome = "stopped"
        else:
            outcome = "failed"

        # Record the model BEFORE announcing the outcome, so the page never
        # sees "done" without the new version being in the database.
        report = read_report(job["version"])
        if report and checkpoint_path(job["version"]).exists() and self._on_finished:
            try:
                job["model_id"] = self._on_finished(job, report)
            except Exception as exc:          # never let this kill the thread
                print(f"Couldn't record the new model: {exc}")

        job["finished"] = time.time()
        job["outcome"] = outcome

    # ---- reporting ----------------------------------------------

    def status(self) -> dict:
        job = self._job
        if job is None:
            return {"state": "idle"}

        events = _read_events(job["dir"] / "progress.jsonl")
        epochs = [e for e in events if e.get("type") == "epoch"]
        start = next((e for e in events if e.get("type") == "start"), None)
        batch = next((e for e in reversed(events) if e.get("type") == "batch"), None)
        final = next((e for e in reversed(events) if e.get("type") == "final"), None)
        error = next((e for e in reversed(events) if e.get("type") == "error"), None)
        saved = [e for e in events if e.get("type") == "checkpoint"]

        running = job["process"].poll() is None
        if running:
            state = "stopping" if job["stop_requested"] else "running"
        else:
            state = job["outcome"] or "finishing"

        total_epochs = job["settings"]["epochs"]
        done_epochs = len(epochs)
        fraction = done_epochs / total_epochs
        if running and batch and batch.get("epoch") == done_epochs + 1:
            fraction += (batch["batch"] / max(batch["batches"], 1)) / total_epochs

        return {
            "state": state,
            "id": job["id"],
            "version": job["version"],
            "settings": job["settings"],
            "started": job["started"],
            "elapsed": (job["finished"] or time.time()) - job["started"],
            "phase": _phase(events, running),
            "dataset": start,
            "epochs": epochs,
            "current_epoch": min(done_epochs + (1 if running else 0), total_epochs),
            "total_epochs": total_epochs,
            "batch": batch,
            "fraction": min(fraction, 1.0),
            "best": saved[-1] if saved else None,
            "final": final,
            "error": error.get("message") if error else None,
            "model_id": job["model_id"],
            "log": _tail(job["dir"] / "log.txt"),
        }


def _child_env():
    import os
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"     # Windows consoles default to cp1252
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _phase(events, running):
    if not events:
        return "Starting Python and loading PyTorch…" if running else ""
    last = events[-1].get("type")
    return {
        "start": "Loading the pretrained ResNet18…",
        "model_ready": "Training…",
        "batch": "Training…",
        "epoch": "Training…",
        "checkpoint": "Training…",
        "evaluating": "Scoring the best epoch on the validation images…",
        "final": "Finished",
        "stopped": "Stopped",
        "error": "Failed",
    }.get(last, "Training…")


def _read_events(path: Path):
    if not path.exists():
        return []
    events = []
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    try:
                        events.append(json.loads(line))
                    except ValueError:
                        pass          # a half-written last line; skip it
    except OSError:
        pass
    return events


def _tail(path: Path, max_bytes=6000, max_lines=40) -> str:
    if not path.exists():
        return ""
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-max_lines:])
