"""Private, locked journal for the opt-in web-research result store."""
from __future__ import annotations

import json
import os
import shutil
import stat
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

from . import run_lifecycle

MAX_JOURNAL_BYTES = 2 * 1024 * 1024
STATE_KIND = "web-research-results"


def result_state_directory(config, fallback):
    explicit = str(getattr(config, "research_results_dir", "") or "").strip()
    if explicit:
        path = Path(explicit).expanduser()
    else:
        state = run_lifecycle._state_path(STATE_KIND, "")
        path = state.with_suffix(".data") if state is not None else Path(fallback())
    if path.is_symlink():
        raise RuntimeError("Research result scope must not be a symlink")
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)
    return path.resolve()


def _read(path):
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        return {"namespace": uuid.uuid4().hex, "sequence": 0, "bytes": 0, "entries": {}}
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise RuntimeError("Research result journal is not a regular file")
        raw = stream.read(MAX_JOURNAL_BYTES + 1)
    if len(raw) > MAX_JOURNAL_BYTES:
        raise RuntimeError("Research result journal exceeds its finite limit")
    try:
        state = json.loads(raw)
        if not isinstance(state, dict) or set(state) != {"namespace", "sequence", "bytes", "entries"}:
            raise ValueError()
        return state
    except (ValueError, TypeError) as error:
        raise RuntimeError("Corrupt research result journal; existing evidence was not reset") from error


@contextmanager
def locked_result_state(root):
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(root / "index.lock", flags, 0o600)
    with os.fdopen(descriptor, "a+") as lock:
        if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
            raise RuntimeError("Research result lock is not a regular file")
        run_lifecycle._lock_file(lock, exclusive=True)
        try:
            # Publishers share this lock; interrupted atomic replacements leave only our own temporary files.
            for path in root.glob(".index-*.tmp"):
                path.unlink(missing_ok=True)
            for path in root.glob(".result-*.tmp"):
                path.unlink(missing_ok=True)
            state = _read(root / "index.json")
            previous = json.dumps(state, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            yield state
            encoded = json.dumps(state, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if len(encoded) > MAX_JOURNAL_BYTES:
                raise RuntimeError("Research result journal exceeds its finite limit")
            if encoded == previous:
                return
            descriptor, temporary = tempfile.mkstemp(prefix=".index-", suffix=".tmp", dir=root)
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(encoded)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, root / "index.json")
            finally:
                Path(temporary).unlink(missing_ok=True)
        finally:
            run_lifecycle._unlock_file(lock)


def cleanup_result_state(session_id):
    path = run_lifecycle._state_path(STATE_KIND, session_id)
    if path is not None:
        root = path.with_suffix(".data")
        if root.is_symlink():
            root.unlink(missing_ok=True)
        elif root.exists():
            shutil.rmtree(root)
