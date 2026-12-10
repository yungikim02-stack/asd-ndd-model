"""Verify recorded source hashes against current files or preserved source bytes."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[3]


def recorded_source_status(path, expected, root=ROOT):
    """Return explicit evidence for a historical hash without rewriting the hash."""
    root = Path(root)
    candidate = Path(path)
    candidate = candidate if candidate.is_absolute() else root / candidate
    if candidate.is_file() and hashlib.sha256(candidate.read_bytes()).hexdigest() == expected:
        return "current_file"
    record = root / "Common/provenance/reorganization_20261111.json"
    if not record.is_file():
        return "missing_or_changed"
    metadata = json.loads(record.read_text())
    try:
        relative = candidate.relative_to(root).as_posix()
    except ValueError:
        return "missing_or_changed"
    for old, source in metadata["sources"].items():
        if relative not in {old, source["new"]} or expected != source["sha256"]:
            continue
        with tarfile.open(root / metadata["archive"], "r:gz") as archive:
            stream = archive.extractfile(old)
            if stream is not None and hashlib.sha256(stream.read()).hexdigest() == expected:
                return "archived_pre_reorganization_source"
    return "missing_or_changed"
