"""The REST API token file (ADR-014): created by `rag api-token`, readable by its owner only."""

import os
import secrets
from pathlib import Path

TOKEN_BYTES = 32  # 43 URL-safe characters


def ensure_token(path: Path, *, rotate: bool = False) -> tuple[str, bool]:
    """The token in `path`, creating the file (0600, its directory 0700) if it is missing or
    empty, or replacing it when `rotate`. Returns the token and whether it is new."""
    if not rotate:
        try:
            existing = path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            existing = ""
        if existing:
            path.chmod(0o600)  # a file made by hand may be readable by others
            return existing, False
    token = secrets.token_urlsafe(TOKEN_BYTES)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(token + "\n")
        os.replace(tmp, path)  # atomic: a reader sees the old token or the new one
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return token, True
