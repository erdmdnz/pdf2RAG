"""Local configuration for the public Google OAuth web client identifier."""

import os
import re
from pathlib import Path

from pdf2rag.storage import atomic_write

CLIENT_ID = re.compile(
    r"[0-9]+-[a-z0-9_-]+\.apps\.googleusercontent\.com", re.IGNORECASE
)
CLIENT_FILE = ".google-oauth-client"


def write_google_client(output: Path, client_id: str) -> None:
    client_id = client_id.strip()
    if not CLIENT_ID.fullmatch(client_id):
        raise ValueError(
            "Supply a Google OAuth web client ID ending in .apps.googleusercontent.com"
        )
    atomic_write(output / CLIENT_FILE, (client_id + "\n").encode("ascii"))


def google_client(output: Path) -> str:
    configured = os.environ.get("PDF2RAG_GOOGLE_CLIENT_ID", "").strip()
    if configured:
        return configured
    try:
        stored = (output / CLIENT_FILE).read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return ""
    return stored if CLIENT_ID.fullmatch(stored) else ""
