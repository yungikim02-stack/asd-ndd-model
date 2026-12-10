"""A shared advisory lease for this model's physical GPU0 workflow stages.

Hold the returned object until a GPU child finishes and pass ``fileno()`` with
Popen's ``pass_fds``. Closing a parent lease does not explicitly LOCK_UN the
shared open-file description: an inherited child FD keeps it locked even if
the parent exits before the child initializes CUDA. This lease does not inspect
or stop GPU processes; callers must separately check physical GPU availability.
"""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path

LOCK_PATH = Path(__file__).resolve().parents[1] / 'reports/physical_gpu0_execution.lock'


class GPU0Lease:
    def __init__(self, stream, owner, path):
        self._stream = stream
        self.owner = owner
        self.path = Path(path)
        self.pid = os.getpid()

    def fileno(self):
        if self._stream.closed:
            raise ValueError('GPU0 lease is already released')
        return self._stream.fileno()

    @property
    def released(self):
        return self._stream.closed

    def release(self):
        # Do not LOCK_UN here: an active child may own an inherited duplicate
        # of this same open-file description. Last-FD close releases the flock.
        if not self._stream.closed:
            self._stream.close()

    def __enter__(self):
        self.fileno()
        return self

    def __exit__(self, *_):
        self.release()


def try_acquire(owner: str):
    """Return a held GPU0Lease, or None if another open description owns it.

    The owner JSON is diagnostic only. Exclusivity comes from flock, not PID
    text, timestamps, or existence of a lock file. Never unlink the lock file.
    """
    if not isinstance(owner, str) or not owner.strip():
        raise ValueError('a nonempty GPU0 lease owner is required')
    path = Path(LOCK_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('a+', encoding='utf-8')
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        return None
    except BaseException:
        stream.close()
        raise
    try:
        stream.seek(0); stream.truncate()
        json.dump({'owner': owner, 'pid': os.getpid(), 'physical_gpu': 0,
            'acquired_UTC': datetime.now(timezone.utc).isoformat()}, stream)
        stream.write('\n'); stream.flush()
        return GPU0Lease(stream, owner, path)
    except BaseException:
        stream.close()
        raise
