"""
MycelScan - database layer.

Implements the six entities from the ER diagram (section 4.2.1) and the
data dictionary (section 4.2.2), plus the extra columns the interface
design in section 4.3 requires.

    User          userID (PK), name
    CyberAnalyst  analystID (PK), name, email *, passwordHash *
    MLModel       modelID (PK), version, accuracy, analystID *,
                  architecture *, precisionScore *, recallScore *,
                  f1Score *, trainedOn *, sampleCount *, status *
    Dataset       datasetID (PK), name, analystID, modelID *,
                  path *, sampleCount *, kind *
    EXEFile       fileID (PK), fileName, fileSize, status, userID,
                  sha256 *, fileType *, thumbnail *
    ScanResult    resultID (PK), classification, scanDate,
                  fileID (FK, unique), modelID,
                  confidence *, durationMs *, imageWidth *, imageHeight *

Columns marked * are NOT in the data dictionary. They are required by
the screens in section 4.3:

    CyberAnalyst.email / passwordHash  the Analyst sign in screen
    MLModel.analystID                  the "trains" relationship in the ER diagram
    MLModel.architecture               "Active model v1.3 · CNN" in the sidebar
    MLModel.precision/recall/f1        the Evaluate model screen
    MLModel.trainedOn / sampleCount    the model versions table
    MLModel.status                     active / ready / archived badges
    Dataset.modelID                    the "used by" relationship in the ER diagram
    Dataset.path / sampleCount / kind  the Train model screen
    EXEFile.sha256                     File details and history search
    EXEFile.fileType                   "PE32 Windows executable"
    EXEFile.thumbnail                  the row previews in Scan history
    ScanResult.confidence              the CONFIDENCE column and the result banner
    ScanResult.durationMs              "Scanned ... · 1.8 s" and average scan time
    ScanResult.imageWidth / Height     "Full image  512 x 417"

Section 4.2.2 of the report should be updated to include them.

SQLite is used because it needs no separate database server, stores
everything in a single file, and runs identically on Windows and
anywhere else.

IMPORTANT: the uploaded executable itself is never stored. Only its
metadata, a small grayscale thumbnail of the byte image, and the
resulting verdict are recorded.
"""

import hashlib
import secrets
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path("mycelscan.db")

# The values EXEFile.status may take, per the data dictionary.
STATUS_UPLOADED = "uploaded"
STATUS_VALIDATED = "validated"
STATUS_SCANNING = "scanning"
STATUS_SCANNED = "scanned"
STATUS_REJECTED = "rejected"

# MLModel.status
MODEL_ACTIVE = "active"
MODEL_READY = "ready"
MODEL_ARCHIVED = "archived"

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS "User" (
    userID   INTEGER PRIMARY KEY AUTOINCREMENT,
    name     VARCHAR(100) NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS CyberAnalyst (
    analystID    INTEGER PRIMARY KEY AUTOINCREMENT,
    name         VARCHAR(100) NOT NULL,
    email        VARCHAR(150) UNIQUE,
    passwordHash VARCHAR(200)
);

CREATE TABLE IF NOT EXISTS MLModel (
    modelID        INTEGER PRIMARY KEY AUTOINCREMENT,
    version        VARCHAR(20) NOT NULL,
    accuracy       FLOAT,
    analystID      INTEGER REFERENCES CyberAnalyst(analystID),
    architecture   VARCHAR(40),
    precisionScore FLOAT,
    recallScore    FLOAT,
    f1Score        FLOAT,
    trainedOn      DATETIME,
    sampleCount    INTEGER,
    status         VARCHAR(20) DEFAULT 'ready'
);

CREATE TABLE IF NOT EXISTS Dataset (
    datasetID   INTEGER PRIMARY KEY AUTOINCREMENT,
    name        VARCHAR(100) NOT NULL,
    analystID   INTEGER REFERENCES CyberAnalyst(analystID),
    modelID     INTEGER REFERENCES MLModel(modelID),
    path        VARCHAR(255),
    sampleCount INTEGER,
    kind        VARCHAR(20)
);

CREATE TABLE IF NOT EXISTS EXEFile (
    fileID    INTEGER PRIMARY KEY AUTOINCREMENT,
    fileName  VARCHAR(255) NOT NULL,
    fileSize  INTEGER NOT NULL,
    status    VARCHAR(20) NOT NULL,
    userID    INTEGER REFERENCES "User"(userID),
    sha256    VARCHAR(64),
    fileType  VARCHAR(60),
    thumbnail TEXT
);

CREATE TABLE IF NOT EXISTS ScanResult (
    resultID       INTEGER PRIMARY KEY AUTOINCREMENT,
    classification VARCHAR(10) NOT NULL,
    scanDate       DATETIME NOT NULL,
    fileID         INTEGER UNIQUE REFERENCES EXEFile(fileID),
    modelID        INTEGER REFERENCES MLModel(modelID),
    confidence     FLOAT,
    durationMs     INTEGER,
    imageWidth     INTEGER,
    imageHeight    INTEGER
);
"""


# ---------------------------------------------------------------
# Connection handling
# ---------------------------------------------------------------

def connect():
    """Open a connection with foreign keys enforced and dict-like rows."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def hash_password(password: str, salt: str = None) -> str:
    """Hash a password with PBKDF2. Stored as salt$hash."""
    if salt is None:
        salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000
    ).hex()
    return f"{salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    if not stored or "$" not in stored:
        return False
    salt, _ = stored.split("$", 1)
    return secrets.compare_digest(hash_password(password, salt), stored)


def init_db(model_version="1.0", model_accuracy=None, architecture="ResNet18"):
    """Create the tables if they do not exist, and seed the first rows."""
    conn = connect()
    conn.executescript(SCHEMA)

    existing = conn.execute("SELECT COUNT(*) AS n FROM MLModel").fetchone()["n"]
    if existing == 0:
        cur = conn.cursor()

        cur.execute(
            "INSERT INTO CyberAnalyst (name, email, passwordHash) VALUES (?, ?, ?)",
            ("Cyber analyst", "analyst@mycelscan.local", hash_password("mycelscan")),
        )
        analyst_id = cur.lastrowid

        cur.execute(
            "INSERT INTO MLModel (version, accuracy, analystID, architecture, "
            "trainedOn, sampleCount, status) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (model_version, model_accuracy, analyst_id, architecture,
             datetime.now().isoformat(timespec="seconds"), 988, MODEL_ACTIVE),
        )
        model_id = cur.lastrowid

        cur.execute(
            "INSERT INTO Dataset (name, analystID, modelID, path, sampleCount, kind) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("Malware samples", analyst_id, model_id,
             "data_small/Malware", 494, "malware"),
        )
        cur.execute(
            "INSERT INTO Dataset (name, analystID, modelID, path, sampleCount, kind) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("Benign samples", analyst_id, model_id,
             "data_small/Benign", 494, "benign"),
        )

    conn.commit()
    conn.close()


# ---------------------------------------------------------------
# User
# ---------------------------------------------------------------

def get_or_create_user(name: str) -> int:
    name = name.strip()
    conn = connect()
    row = conn.execute('SELECT userID FROM "User" WHERE name = ?', (name,)).fetchone()
    if row is None:
        cur = conn.execute('INSERT INTO "User" (name) VALUES (?)', (name,))
        user_id = cur.lastrowid
        conn.commit()
    else:
        user_id = row["userID"]
    conn.close()
    return user_id


# ---------------------------------------------------------------
# CyberAnalyst
# ---------------------------------------------------------------

def authenticate_analyst(email: str, password: str):
    """Return the analyst row if the credentials match, else None."""
    conn = connect()
    row = conn.execute(
        "SELECT * FROM CyberAnalyst WHERE email = ?", (email.strip().lower(),)
    ).fetchone()
    conn.close()
    if row and verify_password(password, row["passwordHash"]):
        return row
    return None


def get_or_create_analyst(name: str) -> int:
    name = name.strip()
    conn = connect()
    row = conn.execute(
        "SELECT analystID FROM CyberAnalyst WHERE name = ?", (name,)
    ).fetchone()
    if row is None:
        cur = conn.execute("INSERT INTO CyberAnalyst (name) VALUES (?)", (name,))
        analyst_id = cur.lastrowid
        conn.commit()
    else:
        analyst_id = row["analystID"]
    conn.close()
    return analyst_id


# ---------------------------------------------------------------
# MLModel
# ---------------------------------------------------------------

def get_active_model():
    """The model currently in use, falling back to the newest."""
    conn = connect()
    row = conn.execute(
        "SELECT * FROM MLModel WHERE status = 'active' ORDER BY modelID DESC LIMIT 1"
    ).fetchone()
    if row is None:
        row = conn.execute(
            "SELECT * FROM MLModel ORDER BY modelID DESC LIMIT 1"
        ).fetchone()
    conn.close()
    return row


def list_models():
    conn = connect()
    rows = conn.execute("""
        SELECT MLModel.*, CyberAnalyst.name AS analystName
        FROM MLModel
        LEFT JOIN CyberAnalyst ON MLModel.analystID = CyberAnalyst.analystID
        ORDER BY MLModel.modelID DESC
    """).fetchall()
    conn.close()
    return rows


def add_model(version, accuracy=None, analyst_id=None, architecture="ResNet18",
              sample_count=None, status=MODEL_READY):
    conn = connect()
    cur = conn.execute(
        "INSERT INTO MLModel (version, accuracy, analystID, architecture, "
        "trainedOn, sampleCount, status) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (version, accuracy, analyst_id, architecture,
         datetime.now().isoformat(timespec="seconds"), sample_count, status),
    )
    model_id = cur.lastrowid
    conn.commit()
    conn.close()
    return model_id


def set_model_metrics(model_id, accuracy, precision, recall, f1):
    conn = connect()
    conn.execute(
        "UPDATE MLModel SET accuracy = ?, precisionScore = ?, recallScore = ?, "
        "f1Score = ? WHERE modelID = ?",
        (accuracy, precision, recall, f1, model_id),
    )
    conn.commit()
    conn.close()


def activate_model(model_id):
    """Make one model active and archive the rest."""
    conn = connect()
    conn.execute("UPDATE MLModel SET status = ? WHERE status = ?",
                 (MODEL_ARCHIVED, MODEL_ACTIVE))
    conn.execute("UPDATE MLModel SET status = ? WHERE modelID = ?",
                 (MODEL_ACTIVE, model_id))
    conn.commit()
    conn.close()


# ---------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------

def list_datasets():
    conn = connect()
    rows = conn.execute("""
        SELECT Dataset.*,
               CyberAnalyst.name AS analystName,
               MLModel.version   AS modelVersion
        FROM Dataset
        LEFT JOIN CyberAnalyst ON Dataset.analystID = CyberAnalyst.analystID
        LEFT JOIN MLModel      ON Dataset.modelID   = MLModel.modelID
        ORDER BY Dataset.datasetID
    """).fetchall()
    conn.close()
    return rows


def add_dataset(name, analyst_id, model_id=None, path=None,
                sample_count=None, kind=None):
    conn = connect()
    cur = conn.execute(
        "INSERT INTO Dataset (name, analystID, modelID, path, sampleCount, kind) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (name, analyst_id, model_id, path, sample_count, kind),
    )
    dataset_id = cur.lastrowid
    conn.commit()
    conn.close()
    return dataset_id


def update_dataset_count(dataset_id, sample_count):
    conn = connect()
    conn.execute("UPDATE Dataset SET sampleCount = ? WHERE datasetID = ?",
                 (sample_count, dataset_id))
    conn.commit()
    conn.close()


# ---------------------------------------------------------------
# EXEFile
# ---------------------------------------------------------------

def create_file_record(file_name, file_size, user_id,
                       sha256=None, file_type=None) -> int:
    """Record an uploaded file. The file's contents are NOT stored."""
    conn = connect()
    cur = conn.execute(
        "INSERT INTO EXEFile (fileName, fileSize, status, userID, sha256, fileType) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (file_name[:255], file_size, STATUS_UPLOADED, user_id, sha256, file_type),
    )
    file_id = cur.lastrowid
    conn.commit()
    conn.close()
    return file_id


def set_file_status(file_id, status):
    conn = connect()
    conn.execute("UPDATE EXEFile SET status = ? WHERE fileID = ?", (status, file_id))
    conn.commit()
    conn.close()


def set_file_thumbnail(file_id, thumbnail):
    conn = connect()
    conn.execute("UPDATE EXEFile SET thumbnail = ? WHERE fileID = ?",
                 (thumbnail, file_id))
    conn.commit()
    conn.close()


# ---------------------------------------------------------------
# ScanResult
# ---------------------------------------------------------------

def create_scan_result(classification, file_id, model_id,
                       confidence=None, duration_ms=None,
                       image_width=None, image_height=None) -> int:
    conn = connect()
    cur = conn.execute(
        "INSERT INTO ScanResult (classification, scanDate, fileID, modelID, "
        "confidence, durationMs, imageWidth, imageHeight) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (classification.upper(), datetime.now().isoformat(timespec="seconds"),
         file_id, model_id, confidence, duration_ms, image_width, image_height),
    )
    result_id = cur.lastrowid
    conn.commit()
    conn.close()
    return result_id


def list_scan_history(user_id=None, verdict=None, search=None, limit=200):
    """Scans, newest first, with optional user, verdict and text filters."""
    conn = connect()
    sql = """
        SELECT ScanResult.resultID,
               ScanResult.classification,
               ScanResult.scanDate,
               ScanResult.confidence,
               ScanResult.durationMs,
               EXEFile.fileName,
               EXEFile.fileSize,
               EXEFile.status,
               EXEFile.sha256,
               EXEFile.thumbnail,
               "User".name     AS userName,
               MLModel.version AS modelVersion
        FROM ScanResult
        JOIN EXEFile        ON ScanResult.fileID  = EXEFile.fileID
        LEFT JOIN "User"    ON EXEFile.userID     = "User".userID
        LEFT JOIN MLModel   ON ScanResult.modelID = MLModel.modelID
        WHERE 1 = 1
    """
    params = []
    if user_id is not None:
        sql += " AND EXEFile.userID = ?"
        params.append(user_id)
    if verdict in ("MALWARE", "BENIGN"):
        sql += " AND ScanResult.classification = ?"
        params.append(verdict)
    if search:
        sql += " AND (EXEFile.fileName LIKE ? OR EXEFile.sha256 LIKE ?)"
        params.extend([f"%{search}%", f"{search}%"])

    sql += " ORDER BY ScanResult.resultID DESC LIMIT ?"
    params.append(limit)

    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return rows


def scan_statistics(user_id=None):
    """Counts for the Scan history header cards."""
    conn = connect()
    where = ""
    params = []
    if user_id is not None:
        where = " WHERE EXEFile.userID = ?"
        params = [user_id]

    base = f"""
        FROM ScanResult
        JOIN EXEFile ON ScanResult.fileID = EXEFile.fileID
        {where}
    """

    total = conn.execute("SELECT COUNT(*) AS n " + base, params).fetchone()["n"]
    malware = conn.execute(
        "SELECT COUNT(*) AS n " + base +
        (" AND " if where else " WHERE ") + "ScanResult.classification = 'MALWARE'",
        params,
    ).fetchone()["n"]
    benign = conn.execute(
        "SELECT COUNT(*) AS n " + base +
        (" AND " if where else " WHERE ") + "ScanResult.classification = 'BENIGN'",
        params,
    ).fetchone()["n"]
    avg_ms = conn.execute(
        "SELECT AVG(ScanResult.durationMs) AS a " + base, params
    ).fetchone()["a"]
    rejected = conn.execute(
        "SELECT COUNT(*) AS n FROM EXEFile WHERE status = 'rejected'"
    ).fetchone()["n"]
    users = conn.execute('SELECT COUNT(*) AS n FROM "User"').fetchone()["n"]

    conn.close()
    return {
        "total_scans": total,
        "malware": malware,
        "benign": benign,
        "rejected": rejected,
        "users": users,
        "malware_rate": (malware / total * 100) if total else 0.0,
        "avg_seconds": (avg_ms / 1000.0) if avg_ms else 0.0,
    }
