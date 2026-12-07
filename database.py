"""
MycelScan - database layer.

Four entities:

    User        userID (PK), name, email (unique), passwordHash, createdOn
    MLModel     modelID (PK), version, accuracy, architecture,
                precisionScore, recallScore, f1Score, trainedOn,
                sampleCount, status
    EXEFile     fileID (PK), fileName, fileSize, status, userID (FK),
                sha256, fileType, thumbnail
    ScanResult  resultID (PK), classification, scanDate, fileID (FK, unique),
                modelID (FK), confidence, durationMs, imageWidth, imageHeight

A User now holds a login (email + hashed password) so each person can
sign in and see their own scan history. The uploaded executable itself
is never stored - only its metadata, a small grayscale thumbnail of the
byte image, and the resulting verdict are recorded (FR-09).

SQLite is used because it needs no separate database server, stores
everything in a single file, and runs identically on Windows and
anywhere else.
"""

import hashlib
import secrets
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path("mycelscan.db")

# The values EXEFile.status may take.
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
    userID       INTEGER PRIMARY KEY AUTOINCREMENT,
    name         VARCHAR(100) NOT NULL,
    email        VARCHAR(150) NOT NULL UNIQUE,
    passwordHash VARCHAR(200) NOT NULL,
    createdOn    DATETIME
);

CREATE TABLE IF NOT EXISTS MLModel (
    modelID        INTEGER PRIMARY KEY AUTOINCREMENT,
    version        VARCHAR(20) NOT NULL,
    accuracy       FLOAT,
    architecture   VARCHAR(40),
    precisionScore FLOAT,
    recallScore    FLOAT,
    f1Score        FLOAT,
    trainedOn      DATETIME,
    sampleCount    INTEGER,
    status         VARCHAR(20) DEFAULT 'ready'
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


def connect():
    """Open a connection with foreign keys enforced and dict-like rows."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def hash_password(password, salt=None):
    """Hash a password with PBKDF2. Stored as salt$hash."""
    if salt is None:
        salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), 100000
    ).hex()
    return f"{salt}${digest}"


def verify_password(password, stored):
    if not stored or "$" not in stored:
        return False
    salt, _ = stored.split("$", 1)
    return secrets.compare_digest(hash_password(password, salt), stored)


def init_db(model_version="1.0", model_accuracy=None, architecture="ResNet18",
            sample_count=None):
    """Create the tables if they do not exist, and seed the active model."""
    conn = connect()
    conn.executescript(SCHEMA)
    existing = conn.execute("SELECT COUNT(*) AS n FROM MLModel").fetchone()["n"]
    if existing == 0:
        conn.execute(
            "INSERT INTO MLModel (version, accuracy, architecture, trainedOn, "
            "sampleCount, status) VALUES (?, ?, ?, ?, ?, ?)",
            (model_version, model_accuracy, architecture,
             datetime.now().isoformat(timespec="seconds"),
             sample_count, MODEL_ACTIVE),
        )
    conn.commit()
    conn.close()


def email_exists(email):
    conn = connect()
    row = conn.execute('SELECT 1 FROM "User" WHERE email = ?',
                       (email.strip().lower(),)).fetchone()
    conn.close()
    return row is not None


def create_user(name, email, password):
    """Create an account. Returns the new userID, or None if the email is taken."""
    email = email.strip().lower()
    name = name.strip()
    conn = connect()
    try:
        cur = conn.execute(
            'INSERT INTO "User" (name, email, passwordHash, createdOn) '
            'VALUES (?, ?, ?, ?)',
            (name, email, hash_password(password),
             datetime.now().isoformat(timespec="seconds")),
        )
        conn.commit()
        return cur.lastrowid
    except sqlite3.IntegrityError:
        return None
    finally:
        conn.close()


def authenticate_user(email, password):
    """Return the user row if the credentials match, else None."""
    conn = connect()
    row = conn.execute('SELECT * FROM "User" WHERE email = ?',
                       (email.strip().lower(),)).fetchone()
    conn.close()
    if row and verify_password(password, row["passwordHash"]):
        return row
    return None


def get_user(user_id):
    if not user_id:
        return None
    conn = connect()
    row = conn.execute('SELECT * FROM "User" WHERE userID = ?', (user_id,)).fetchone()
    conn.close()
    return row


def user_exists(user_id):
    return get_user(user_id) is not None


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


def create_file_record(file_name, file_size, user_id, sha256=None, file_type=None):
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


def create_scan_result(classification, file_id, model_id, confidence=None,
                       duration_ms=None, image_width=None, image_height=None):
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
        sql += ' AND EXEFile.userID = ?'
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


def get_scan(result_id):
    """One scan with full file + model details, for the detail page."""
    conn = connect()
    row = conn.execute("""
        SELECT ScanResult.resultID,
               ScanResult.classification,
               ScanResult.scanDate,
               ScanResult.confidence,
               ScanResult.durationMs,
               ScanResult.imageWidth,
               ScanResult.imageHeight,
               EXEFile.fileName,
               EXEFile.fileSize,
               EXEFile.fileType,
               EXEFile.sha256,
               EXEFile.thumbnail,
               EXEFile.userID       AS userID,
               "User".name          AS userName,
               MLModel.version      AS modelVersion,
               MLModel.architecture AS modelArchitecture
        FROM ScanResult
        JOIN EXEFile        ON ScanResult.fileID  = EXEFile.fileID
        LEFT JOIN "User"    ON EXEFile.userID     = "User".userID
        LEFT JOIN MLModel   ON ScanResult.modelID = MLModel.modelID
        WHERE ScanResult.resultID = ?
    """, (result_id,)).fetchone()
    conn.close()
    return row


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
        params).fetchone()["n"]
    benign = conn.execute(
        "SELECT COUNT(*) AS n " + base +
        (" AND " if where else " WHERE ") + "ScanResult.classification = 'BENIGN'",
        params).fetchone()["n"]
    avg_ms = conn.execute("SELECT AVG(ScanResult.durationMs) AS a " + base,
                          params).fetchone()["a"]
    conn.close()
    return {
        "total_scans": total,
        "malware": malware,
        "benign": benign,
        "malware_rate": (malware / total * 100) if total else 0.0,
        "avg_seconds": (avg_ms / 1000.0) if avg_ms else 0.0,
    }