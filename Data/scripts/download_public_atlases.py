#!/usr/bin/env python3
"""Download explicitly selected public atlas files with resume and receipts.

No login or access-control workaround is attempted. Run detached externally if
downloads must survive SSH. A final filename is published only after validation.
"""
from __future__ import annotations

import argparse
import bz2
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import http.client
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

CHUNK = 4 << 20
BINARY = {'zip', 'tar', 'gzip', 'bz2', 'h5ad', 'binary'}


class BlockedDownload(RuntimeError):
    pass


class ValidationError(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                     prefix=path.name+'.', suffix='.tmp', delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        temporary = stream.name
    os.replace(temporary, path)


def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def public_url(url, *, redirect=False):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {'http', 'https'} or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError('only public HTTP(S) URLs without embedded credentials are supported')
    sensitive = re.compile(r'token|secret|password|signature|credential|authorization|api.?key|policy', re.I)
    query = '' if redirect else urllib.parse.urlencode([(k, '[redacted]' if sensitive.search(k) else v)
        for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)])
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, query, ''))


def destination(root, relative):
    relative = str(relative)
    pure = PurePosixPath(relative)
    if not relative or '\\' in relative or '\x00' in relative or pure.is_absolute() or '..' in pure.parts:
        raise ValueError('destination must be a safe relative path')
    root = Path(root).resolve()
    output = (root / relative).resolve()
    if output == root or root not in output.parents:
        raise ValueError('destination escapes the acquisition root')
    return output


def signature(asset):
    result = {key: asset.get(key) for key in ['id', 'relative_path', 'expected_bytes', 'md5', 'sha256', 'format']}
    result['url'] = public_url(asset['url'])
    return result


def identity(path):
    value = Path(path).stat()
    return {'bytes': value.st_size, 'mtime_ns': value.st_mtime_ns, 'inode': value.st_ino}


def file_format(asset):
    if asset.get('format'):
        return asset['format']
    path = asset['relative_path'].lower()
    return ('zip' if path.endswith('.zip') else 'tar' if path.endswith(('.tar', '.tar.gz', '.tgz'))
            else 'gzip' if path.endswith('.gz') else 'bz2' if path.endswith('.bz2')
            else 'h5ad' if path.endswith(('.h5', '.h5ad')) else 'json' if path.endswith('.json') else 'text')


def validate_file(path, asset, total=None):
    size = Path(path).stat().st_size
    expected = asset.get('expected_bytes', total)
    if size == 0 or expected is not None and size != int(expected):
        raise ValidationError(f'file size {size} does not match expected {expected}')
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(CHUNK), b''):
            sha.update(block); md5.update(block)
    hashes = {'sha256': sha.hexdigest(), 'md5': md5.hexdigest()}
    for key in hashes:
        if asset.get(key) and hashes[key] != asset[key].lower():
            raise ValidationError(f'{key} mismatch')
    kind = file_format(asset)
    if kind == 'zip':
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise ValidationError('ZIP CRC failed')
    elif kind in {'gzip', 'bz2'}:
        opener = gzip.open if kind == 'gzip' else bz2.open
        with opener(path, 'rb') as stream:
            for _ in iter(lambda: stream.read(CHUNK), b''):
                pass
    elif kind == 'tar':
        with tarfile.open(path, 'r|*', bufsize=CHUNK) as archive:
            for member in archive:
                if member.isfile():
                    with archive.extractfile(member) as stream:
                        for _ in iter(lambda: stream.read(CHUNK), b''):
                            pass
    elif kind in {'h5ad', 'hdf5', 'h5'}:
        with Path(path).open('rb') as stream:
            if stream.read(8) != b'\x89HDF\r\n\x1a\n':
                raise ValidationError('HDF5 signature missing')
    elif kind == 'json':
        if size > 32 << 20:
            raise ValidationError('JSON validation exceeds the bounded metadata limit')
        with Path(path).open() as stream:
            json.load(stream)
    return {'bytes': size, **hashes, 'integrity': f'{kind} validation passed'}


def download_asset(asset, root, *, attempts=3, progress=lambda **changes: None):
    """Return a verified receipt. Never overwrite an unrelated existing file."""
    public_url(asset['url'])
    output = destination(root, asset['relative_path'])
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name+'.partial')
    partial_meta = output.with_name(output.name+'.partial.json')
    receipt_path = output.with_name(output.name+'.receipt.json')
    with output.with_name(output.name+'.download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = load_json(receipt_path)
        if output.exists():
            if not old or old.get('status') != 'complete' or old.get('asset_signature') != signature(asset):
                raise FileExistsError('unverified existing destination; refusing to overwrite')
            if identity(output) != old.get('file_identity'):
                verified = validate_file(output, asset, old['bytes'])
                if verified['sha256'] != old['sha256']:
                    raise ValidationError('previously verified destination changed')
                old.update(file_identity=identity(output)); atomic_json(receipt_path, old)
            return {**old, 'reused_verified_file': True}
        meta = load_json(partial_meta)
        if partial.exists() and partial.stat().st_size and (not meta or meta.get('asset_signature') != signature(asset)):
            raise ValidationError('partial file lacks matching source provenance')
        meta = meta or {'asset_signature': signature(asset)}
        total = asset.get('expected_bytes', meta.get('total_bytes'))
        error = None
        for attempt in range(1, attempts+1):
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                if total is None or offset != int(total) or offset == 0:
                    headers = {'User-Agent': 'ASD-NDD-public-atlas-acquisition/1.0', 'Accept-Encoding': 'identity'}
                    if offset:
                        headers['Range'] = f'bytes={offset}-'
                        if meta.get('etag'):
                            headers['If-Range'] = meta['etag']
                    progress(status='downloading', attempt=attempt, downloaded_bytes=offset, total_bytes=total, error=None)
                    with urllib.request.urlopen(urllib.request.Request(asset['url'], headers=headers), timeout=60) as response:
                        status = response.status
                        content_range = response.headers.get('Content-Range', '')
                        if 'text/html' in response.headers.get('Content-Type', '').lower() and not str(asset['relative_path']).lower().endswith(('.html', '.htm')):
                            raise BlockedDownload('received HTML instead of the selected data file')
                        if status == 206:
                            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+|\*)', content_range)
                            if not match or int(match[1]) != offset:
                                raise ValidationError('Content-Range does not match partial offset')
                            if match[3] != '*':
                                remote_total = int(match[3])
                                if asset.get('expected_bytes') is not None and remote_total != int(asset['expected_bytes']):
                                    raise ValidationError('remote file size changed')
                                total = remote_total
                            if total is None:
                                raise ValidationError('ranged response has no verifiable total size')
                            if meta.get('etag') and response.headers.get('ETag') and response.headers['ETag'] != meta['etag']:
                                raise ValidationError('remote validator changed while resuming')
                        elif status == 200:
                            offset = 0  # A server ignoring Range must never append a whole file.
                            length = response.headers.get('Content-Length')
                            if length is not None:
                                if asset.get('expected_bytes') is not None and int(length) != int(asset['expected_bytes']):
                                    raise ValidationError('Content-Length differs from expected file size')
                                total = int(length)
                        else:
                            raise ValidationError(f'unexpected HTTP status {status}')
                        first = response.read(CHUNK)
                        if not str(asset['relative_path']).lower().endswith(('.html', '.htm')) and ('text/html' in response.headers.get('Content-Type', '').lower()
                                or re.match(br'\s*(?:<!doctype\s+html|<html\b)', first[:512], re.I)):
                            raise BlockedDownload('received HTML instead of the selected data file')
                        meta.update(total_bytes=total, etag=response.headers.get('ETag'),
                                    last_modified=response.headers.get('Last-Modified'))
                        atomic_json(partial_meta, meta)
                        transferred, last = offset, 0.
                        with partial.open('ab' if offset else 'wb') as stream:
                            block = first
                            while block:
                                transferred += len(block)
                                if total is not None and transferred > int(total):
                                    raise ValidationError('response exceeds expected file size')
                                stream.write(block)
                                if time.monotonic()-last >= 2:
                                    progress(status='downloading', attempt=attempt, downloaded_bytes=transferred, total_bytes=total)
                                    last = time.monotonic()
                                block = response.read(CHUNK)
                            stream.flush(); os.fsync(stream.fileno())
                        meta['resolved_public_url'] = public_url(response.geturl(), redirect=True)
                if total is not None and partial.stat().st_size < int(total):
                    raise OSError('transfer incomplete; verified source partial retained for resume')
                progress(status='validating', downloaded_bytes=partial.stat().st_size, total_bytes=total)
                try:
                    verified = validate_file(partial, asset, total)
                except (OSError, ValueError, EOFError, zipfile.BadZipFile, tarfile.TarError) as exc:
                    raise ValidationError(f'file integrity check failed: {exc}') from exc
                if output.exists():
                    raise FileExistsError('destination appeared during download; refusing overwrite')
                # Hardlink publication is atomic and cannot overwrite an existing file.
                os.link(partial, output)
                receipt = {'schema_version': 1, 'status': 'complete', 'dataset': asset.get('dataset'),
                    'asset_id': asset['id'], 'asset_signature': signature(asset), 'canonical_public_url': public_url(asset['url']),
                    'resolved_public_url': meta.get('resolved_public_url'), 'path': str(output),
                    'file_identity': identity(output), 'completed_UTC': now(), **verified}
                atomic_json(receipt_path, receipt)
                partial.unlink(); partial_meta.unlink(missing_ok=True)
                return receipt
            except urllib.error.HTTPError as exc:
                if exc.code in {401, 403}:
                    raise BlockedDownload(f'HTTP {exc.code}; authenticated or browser access required') from exc
                if exc.code not in {408, 429, 500, 502, 503, 504}:
                    raise
                error = exc
            except BlockedDownload:
                raise
            except (OSError, ValueError, ValidationError, EOFError, zipfile.BadZipFile, http.client.HTTPException) as exc:
                error = exc
                if isinstance(exc, (ValidationError, EOFError, zipfile.BadZipFile)):
                    partial.unlink(missing_ok=True); partial_meta.unlink(missing_ok=True)
                    meta = {'asset_signature': signature(asset)}; total = asset.get('expected_bytes')
            if attempt < attempts:
                time.sleep(min(attempt*2, 6))
        raise RuntimeError(f'public download failed after {attempts} attempts: {type(error).__name__}: {error}')


def run_manifest(manifest_path, status_path, *, workers=2, attempts=3):
    manifest_path, status_path = Path(manifest_path).resolve(), Path(status_path).resolve()
    raw = manifest_path.read_bytes(); manifest = json.loads(raw)
    root = Path(manifest['root']).resolve(); assets = manifest['assets']
    identifiers = [str(a['id']) for a in assets]
    if not assets or len(identifiers) != len(set(identifiers)):
        raise ValueError('nonempty unique asset IDs required')
    paths = [destination(root, a['relative_path']) for a in assets]
    if len(set(paths)) != len(paths):
        raise ValueError('different assets cannot share a destination')
    for asset in assets:
        public_url(asset['url'])
    status_path.parent.mkdir(parents=True, exist_ok=True)
    with status_path.with_name(status_path.name+'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {'schema_version': 1, 'status': 'running', 'pid': os.getpid(), 'started_UTC': now(),
            'manifest': str(manifest_path), 'manifest_sha256': hashlib.sha256(raw).hexdigest(), 'root': str(root),
            'planned_assets': len(assets), 'completed_assets': 0, 'workers': workers,
            'assets': {str(a['id']): {'dataset': a.get('dataset'), 'relative_path': a['relative_path'],
                'public_url': public_url(a['url']), 'status': 'pending', 'downloaded_bytes': 0} for a in assets}}
        guard = threading.RLock()
        def update(identifier, **changes):
            with guard:
                state['assets'][identifier].update(changes)
                state['completed_assets'] = sum(v['status']=='complete' for v in state['assets'].values())
                state['updated_UTC'] = now(); atomic_json(status_path, state)
        atomic_json(status_path, state)
        def worker(asset):
            identifier = str(asset['id'])
            try:
                receipt = download_asset(asset, root, attempts=attempts, progress=lambda **c: update(identifier, **c))
                update(identifier, status='complete', downloaded_bytes=receipt['bytes'], receipt=receipt, error=None)
            except Exception as error:
                update(identifier, status='blocked' if isinstance(error, BlockedDownload) else 'failed',
                    error=f'{type(error).__name__}: {error}')
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(worker, asset) for asset in assets]
            for future in as_completed(futures):
                future.result()
        state.update(status='complete' if state['completed_assets']==len(assets) else 'incomplete', finished_UTC=now())
        atomic_json(status_path, state)
        return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--status', required=True, type=Path)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=2)
    parser.add_argument('--attempts', type=int, choices=range(1, 6), default=3)
    args = parser.parse_args(argv)
    state = run_manifest(args.manifest, args.status, workers=args.workers, attempts=args.attempts)
    print(json.dumps({k: state[k] for k in ['status', 'completed_assets', 'planned_assets']}, ensure_ascii=False))
    return 0 if state['status']=='complete' else 2


if __name__ == '__main__':
    raise SystemExit(main())
