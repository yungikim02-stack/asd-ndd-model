"""Small local I/O helpers for the independent v3 experiment."""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b''):
            result.update(chunk)
    return result.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def identity(path, contents=True):
    path = Path(path).resolve()
    stat = path.stat()
    result = dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                  inode=stat.st_ino)
    if contents:
        result['sha256'] = sha(path)
    return result


def atomic_npy(path, values):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('wb') as handle:
        np.save(handle, values, allow_pickle=False)
    temporary.replace(path)


def bind(path, value):
    if Path(path).exists():
        if read(path) != value:
            raise ValueError(f'Existing output belongs to different inputs/code: {path}')
    else:
        save(path, value)
    return digest(value)


def destination(root, value):
    root = Path(root).resolve()
    path = Path(value)
    path = (path if path.is_absolute() else root / path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'All new outputs must stay inside model_v3_edit: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path
