"""
MycelScan - turning file bytes into a grayscale picture.

This file has no machine-learning code in it. It only:
  * checks that an upload really is a Windows executable (by reading its
    header, never by running it), and
  * lays the raw bytes out as a grayscale image (byte value = brightness).

These functions were moved here unchanged from app.py so that app.py
stays readable. The conversion itself (choose_width + bytes_to_image)
is exactly the same as before.
"""

import base64
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_WIDTH = 1024              # widest row, used for files of 1 MB and up


# ---------------------------------------------------------------
# Executable check
# ---------------------------------------------------------------

def describe_executable(data: bytes) -> tuple:
    """Read the header of a file and decide if it is a valid PE executable.

    Returns (description, is_valid, reason).

    A Windows .exe starts with the two letters "MZ". At byte 0x3C there
    is a number that says where the real "PE" header starts. That PE
    header begins with the 4 bytes  P E 0 0  and a little later says
    whether the program is 32-bit (PE32) or 64-bit (PE32+).

    Nothing here runs the file - we only look at a few bytes.
    """
    if len(data) < 64:
        return ("Too small", False, "too_small")
    if data[:2] != b"MZ":
        return ("Not a Windows executable", False, "no_mz")

    pe_offset = int.from_bytes(data[0x3C:0x40], "little")
    # The PE header must sit inside the file, after the 64-byte DOS header.
    if pe_offset < 0x40 or pe_offset + 26 > len(data):
        return ("Damaged executable header", False, "bad_pe_offset")
    if data[pe_offset:pe_offset + 4] != b"PE\x00\x00":
        return ("MS-DOS program (no PE header)", False, "no_pe")

    magic = int.from_bytes(data[pe_offset + 24:pe_offset + 26], "little")
    if magic == 0x20B:
        return ("PE32+ Windows executable", True, None)
    if magic == 0x10B:
        return ("PE32 Windows executable", True, None)
    return ("Unrecognised PE format", False, "bad_magic")


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_display_name(filename: str) -> str:
    """Keep only the file's own name (no folders) and cap its length.

    The name is only ever displayed and stored as text - nothing is
    written to disk under this name - but stripping folder parts keeps
    odd names like "..\\..\\x.exe" tidy.
    """
    name = Path(filename.replace("\\", "/")).name.strip()
    return name[:255] or "unnamed"


# ---------------------------------------------------------------
# Bytes -> image  (unchanged from the original app.py)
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
