"""Verified byte-identical read mirrors; canonical inputs and QC stay unchanged.

The mirror is a physical I/O optimization only. Publication requires matching
SHA256 digests, unchanged canonical source identity, and a readonly target.
Workers validate digests once, then identities before every count read.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

_DIGEST = re.compile(r'[0-9a-f]{64}\Z')
_ORIGINAL_READER = None
_ACTIVE = {}
_AUDIT = {}


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(16 << 20), b''): digest.update(block)
    return digest.hexdigest()


def identity(path):
    stat = Path(path).stat()
    return {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'inode': stat.st_ino}


def _same_identity(path, expected):
    return identity(path) == expected


def copy_verified(source_path, target_path, *, expected_source_stat=None,
                  reserve_bytes=40 << 30, progress=None):
    """Copy once from HDD, hash the stream, verify SSD bytes, publish readonly."""
    source = Path(source_path).resolve(); target = Path(target_path).resolve()
    if source == target: raise ValueError('a read mirror must be a different physical file')
    before = identity(source)
    if expected_source_stat is not None and any(before.get(k) != v for k, v in expected_source_stat.items()):
        raise ValueError('canonical source differs from the immutable job plan')
    target.parent.mkdir(parents=True, exist_ok=True)
    proof_path = target.with_name(target.name + '.verification.json')
    if target.exists():
        if not proof_path.exists(): raise FileExistsError('existing mirror has no committed verification proof')
        saved = json.loads(proof_path.read_text())
        validate_entry(saved, verify_bytes=True)
        if saved['source_identity'] != before or Path(saved['canonical_path']) != source:
            raise ValueError('existing mirror belongs to another canonical source')
        return saved
    if shutil.disk_usage(target.parent).free < before['bytes'] + reserve_bytes:
        raise OSError('insufficient fast-disk space after the configured reserve')
    partial = target.with_name(target.name + '.copying')
    if partial.exists():
        # Only our own incomplete target is removed. No verified source or
        # mirror is ever deleted or overwritten by this routine.
        partial.unlink()
    digest = hashlib.sha256(); copied = 0; started = time.monotonic(); last = 0.
    with source.open('rb') as src, partial.open('xb') as dst:
        for block in iter(lambda: src.read(16 << 20), b''):
            dst.write(block); digest.update(block); copied += len(block)
            if progress is not None and time.monotonic() - last >= 2.:
                last = time.monotonic()
                progress({'stage': 'copying_to_NVMe', 'canonical_path': str(source),
                    'target': str(target), 'copied_bytes': copied, 'total_bytes': before['bytes'],
                    'elapsed_seconds': time.monotonic() - started})
        dst.flush(); os.fsync(dst.fileno())
    if identity(source) != before or copied != before['bytes']:
        raise RuntimeError('canonical source changed or copy was truncated; mirror is not published')
    source_sha = digest.hexdigest()
    if progress is not None: progress({'stage': 'verifying_NVMe_SHA256', 'target': str(target), 'bytes': copied})
    target_sha = sha256(partial)
    if target_sha != source_sha: raise RuntimeError('mirror SHA256 differs from canonical stream')
    if identity(source) != before: raise RuntimeError('canonical source changed during mirror verification')
    partial.chmod(0o444); os.replace(partial, target)
    proof = {'schema_version': 1, 'verified': True,
        'canonical_path': str(source), 'physical_path': str(target),
        'source_identity': before, 'target_identity': identity(target),
        'source_stream_sha256': source_sha, 'target_sha256': target_sha,
        'verification': 'SHA256 during sequential canonical copy; independent complete target SHA256',
        'readonly_target': True, 'source_modified': False,
        'completed_UTC': datetime.now(timezone.utc).isoformat(),
        'elapsed_seconds': time.monotonic() - started}
    write_json(proof_path, proof)
    return proof


def validate_entry(entry, *, expected_sources=None, verify_bytes=False):
    if entry.get('verified') is not True or entry.get('source_stream_sha256') != entry.get('target_sha256'):
        raise ValueError('read mirror has no matching SHA256 verification')
    if not _DIGEST.fullmatch(str(entry.get('target_sha256', ''))):
        raise ValueError('invalid mirror digest')
    source = Path(entry['canonical_path']).resolve(); target = Path(entry['physical_path']).resolve()
    if source == target: raise ValueError('canonical and physical mirror paths must differ')
    if expected_sources is not None:
        if str(source) not in expected_sources: raise ValueError('mirror source is not in the immutable job plan')
        actual = identity(source)
        if any(actual.get(k) != v for k, v in expected_sources[str(source)].items()):
            raise ValueError('canonical source differs from immutable plan')
    if not _same_identity(source, entry['source_identity']): raise ValueError('canonical source identity changed')
    if not _same_identity(target, entry['target_identity']): raise ValueError('physical mirror identity changed')
    if target.stat().st_mode & 0o222: raise ValueError('physical mirror must be readonly')
    if target.stat().st_size != source.stat().st_size: raise ValueError('mirror is not a byte-identical whole-file copy')
    if verify_bytes and sha256(target) != entry['target_sha256']:
        raise ValueError('physical mirror SHA256 changed')
    return entry


def load_manifest(path, *, expected_sources=None, verify_bytes=False):
    path = Path(path).resolve(); value = json.loads(path.read_text())
    if value.get('complete') is not True or value.get('changes_QC_or_canonical_provenance') is not False:
        raise ValueError('read-mirror manifest is not a completed I/O-only optimization')
    entries = {}
    for entry in value['entries']:
        validate_entry(entry, expected_sources=expected_sources, verify_bytes=verify_bytes)
        source = str(Path(entry['canonical_path']).resolve())
        if source in entries: raise ValueError('duplicate canonical path in read mirrors')
        entries[source] = entry
    return value, entries


def install_read_mirrors(path, *, expected_sources=None, verify_bytes=True):
    """Redirect only the physical path passed to the unchanged count reader."""
    global _ORIGINAL_READER, _ACTIVE, _AUDIT
    import source_readers
    value, entries = load_manifest(path, expected_sources=expected_sources, verify_bytes=verify_bytes)
    if _ORIGINAL_READER is None: _ORIGINAL_READER = source_readers.read_h5ad_rows
    _ACTIVE = entries; _AUDIT = {}
    def mirrored_rows(canonical_path, matrix_key, indices, **kwargs):
        canonical = str(Path(canonical_path).resolve()); physical = canonical
        if canonical in _ACTIVE:
            entry = _ACTIVE[canonical]
            validate_entry(entry)
            physical = entry['physical_path']
            record = _AUDIT.setdefault(canonical, {'canonical_path': canonical, 'physical_path': physical, 'calls': 0, 'rows': 0})
            record['calls'] += 1; record['rows'] += len(indices)
        return _ORIGINAL_READER(physical, matrix_key, indices, **kwargs)
    source_readers.read_h5ad_rows = mirrored_rows
    return {'manifest': str(Path(path).resolve()), 'manifest_sha256': sha256(path),
        'physical_count_sources': {key: entry['physical_path'] for key, entry in entries.items()},
        'canonical_source_metadata_unchanged': True, 'QC_implementation_unchanged': True,
        'mirror_digests_verified_in_worker': bool(verify_bytes)}


def read_audit():
    return {key: dict(value) for key, value in _AUDIT.items()}


def read_audit_since(before):
    answer = []
    for key, now in _AUDIT.items():
        old = before.get(key, {})
        calls = now['calls'] - old.get('calls', 0); rows = now['rows'] - old.get('rows', 0)
        if calls: answer.append({**now, 'calls': calls, 'rows': rows})
    return answer
