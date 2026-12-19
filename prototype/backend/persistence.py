"""
Optional copy of the SQLite database on persistent storage.

Cloud Run gives each container a disk that disappears when the service scales to zero. Media files
can go straight to a mounted Cloud Storage bucket (FYP_MEDIA_DIR), but SQLite should not run on a
network filesystem. So the live database stays on local disk and, when FYP_DB_BACKUP_PATH is set:

* at start-up, if there is no local database yet, the copy is restored from FYP_DB_BACKUP_PATH;
* every FYP_DB_BACKUP_SEC seconds (default 15) and at shutdown, if anything changed, a consistent
  snapshot (SQLite's online backup API) is written next to the copy and moved over it.

This assumes a single server instance (Cloud Run --max-instances 1). Changes made in the last few
seconds before an instance is killed without a shutdown signal can be lost.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import Optional

from . import settings

INTERVAL = float(os.environ.get("FYP_DB_BACKUP_SEC", "15"))
_stop = threading.Event()
_thread: Optional[threading.Thread] = None
_last_sig: Optional[tuple] = None


def enabled() -> bool:
    return settings.DB_BACKUP_PATH is not None


def restore() -> bool:
    """Copy the saved database into place if the local one does not exist. Returns True if restored."""
    if not enabled() or settings.DB_PATH.exists() or not settings.DB_BACKUP_PATH.exists():
        return False
    settings.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = settings.DB_PATH.with_suffix(".restore")
    shutil.copyfile(settings.DB_BACKUP_PATH, tmp)
    os.replace(tmp, settings.DB_PATH)
    print(f"Restored the database from {settings.DB_BACKUP_PATH}", flush=True)
    return True


def _signature() -> tuple:
    sig = []
    for p in (settings.DB_PATH, Path(str(settings.DB_PATH) + "-wal")):
        try:
            st = p.stat()
            sig.append((st.st_mtime_ns, st.st_size))
        except FileNotFoundError:
            sig.append(None)
    return tuple(sig)


def backup(force: bool = False) -> bool:
    global _last_sig
    if not enabled() or not settings.DB_PATH.exists():
        return False
    sig = _signature()
    if not force and sig == _last_sig:
        return False
    local_tmp = settings.DB_PATH.with_suffix(".snapshot")
    src = sqlite3.connect(settings.DB_PATH, timeout=30)
    dst = sqlite3.connect(local_tmp)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    target = settings.DB_BACKUP_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    remote_tmp = target.with_name(target.name + ".tmp")
    shutil.copyfile(local_tmp, remote_tmp)
    os.replace(remote_tmp, target)
    local_tmp.unlink(missing_ok=True)
    _last_sig = sig
    return True


def _loop() -> None:
    while not _stop.wait(INTERVAL):
        try:
            backup()
        except Exception as e:  # keep serving; try again next round
            print(f"Database backup failed: {type(e).__name__}: {e}", flush=True)


def start() -> None:
    global _thread, _last_sig
    if not enabled():
        return
    _last_sig = _signature() if settings.DB_BACKUP_PATH.exists() else None
    _thread = threading.Thread(target=_loop, name="db-backup", daemon=True)
    _thread.start()


def stop() -> None:
    _stop.set()
    if enabled():
        try:
            backup()
        except Exception as e:
            print(f"Final database backup failed: {type(e).__name__}: {e}", flush=True)
