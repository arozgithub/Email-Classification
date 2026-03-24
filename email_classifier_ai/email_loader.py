"""
email_loader.py
---------------
Responsible for recursively scanning a folder structure, opening Outlook .msg
files with the extract_msg library and returning a list of structured email
records ready for classification.
"""

import os
import logging
import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterator, List, Optional

import extract_msg  # pip install extract-msg

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class EmailRecord:
    """Represents a single processed email."""
    email_id: str               # SHA-1 hash of (folder + filename)
    filename: str               # e.g. "RE_Boiler fault.msg"
    folder: str                 # Relative folder path from the root scan directory
    subject: str
    body: str
    sender: str
    date: Optional[datetime]
    # Classification fields – filled later
    classification: str = ""
    reasoning: str = ""
    confidence: float = 0.0


def _make_email_id(folder: str, filename: str) -> str:
    """Create a stable unique ID from folder path + filename."""
    raw = f"{folder}|{filename}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def _safe_str(value) -> str:
    """Convert a value to string safely, returning '' on None/error."""
    try:
        if value is None:
            return ""
        if isinstance(value, bytes):
            # Try common encodings before falling back
            for enc in ("utf-8", "latin-1", "cp1252"):
                try:
                    return value.decode(enc).strip()
                except (UnicodeDecodeError, LookupError):
                    continue
            return value.decode("utf-8", errors="replace").strip()
        return str(value).strip()
    except Exception:
        return ""


def _parse_date(msg) -> Optional[datetime]:
    """
    Try to extract a datetime from the .msg object.
    extract_msg exposes the date on several attributes depending on version.
    """
    for attr in ("date", "receivedTime", "sentOn"):
        try:
            val = getattr(msg, attr, None)
            if val is None:
                continue
            if isinstance(val, datetime):
                return val
            # Some versions return a string
            from dateutil import parser as du
            return du.parse(str(val))
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# Core scanning functions
# ---------------------------------------------------------------------------

def iter_msg_files(root_folder: str) -> Iterator[Path]:
    """
    Recursively yield Path objects for every .msg file found under root_folder.

    Parameters
    ----------
    root_folder : Absolute or relative path to the top-level email directory.
    """
    root = Path(root_folder)
    if not root.exists():
        raise FileNotFoundError(f"Email folder not found: {root_folder}")

    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in filenames:
            if fname.lower().endswith(".msg"):
                yield Path(dirpath) / fname


def _win_long_path(path: Path) -> str:
    """
    Return a path string that bypasses Windows' 260-character MAX_PATH limit
    by prepending the \\?\ extended-length prefix on Windows.
    Has no effect on other platforms.
    """
    p = str(path.resolve())
    if os.name == "nt" and not p.startswith("\\\\?\\"):
        p = "\\\\?\\" + p
    return p


def load_msg_file(msg_path: Path, root_folder: Path) -> Optional[EmailRecord]:
    """
    Open and parse a single .msg file.

    Parameters
    ----------
    msg_path    : Absolute path to the .msg file.
    root_folder : Root scan directory (used to compute relative folder path).

    Returns
    -------
    EmailRecord or None if the file is corrupt / unreadable.
    """
    try:
        with extract_msg.openMsg(_win_long_path(msg_path)) as msg:
            rel_folder = str(msg_path.parent.relative_to(root_folder))

            subject = _safe_str(msg.subject) or "(No Subject)"
            body    = _safe_str(msg.body)   or _safe_str(getattr(msg, "htmlBody", ""))
            sender  = _safe_str(msg.sender)
            date    = _parse_date(msg)
            filename = msg_path.name
            email_id = _make_email_id(rel_folder, filename)

            record = EmailRecord(
                email_id=email_id,
                filename=filename,
                folder=rel_folder,
                subject=subject,
                body=body,
                sender=sender,
                date=date,
            )
            logger.debug("Loaded: %s / %s", rel_folder, filename)
            return record

    except Exception as exc:
        logger.warning("Skipping corrupt/unreadable file %s – %s", msg_path, exc)
        return None


def load_all_emails(
    root_folder: str,
    progress_callback=None,
) -> List[EmailRecord]:
    """
    Recursively scan root_folder and return a list of EmailRecord objects.

    Parameters
    ----------
    root_folder       : Path to the top-level email directory.
    progress_callback : Optional callable(current, total) for progress updates.
                        Also accepts a tqdm instance – update() is called on it.

    Returns
    -------
    List[EmailRecord]  – one entry per successfully loaded .msg file.
    """
    root = Path(root_folder).resolve()
    msg_paths = list(iter_msg_files(str(root)))
    total = len(msg_paths)
    logger.info("Found %d .msg files under '%s'", total, root)

    records: List[EmailRecord] = []
    for idx, msg_path in enumerate(msg_paths, 1):
        record = load_msg_file(msg_path, root)
        if record:
            records.append(record)

        # Progress reporting
        if progress_callback is not None:
            try:
                # tqdm-style
                progress_callback.update(1)
            except AttributeError:
                # plain callable(current, total)
                progress_callback(idx, total)

    logger.info("Successfully loaded %d / %d emails", len(records), total)
    return records
