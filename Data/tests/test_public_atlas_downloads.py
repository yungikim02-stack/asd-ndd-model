"""Public acquisition must resume correctly and never publish unchecked data."""
from contextlib import contextmanager
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import zipfile

import pytest

SPEC = importlib.util.spec_from_file_location('public_atlas_downloads',
    Path(__file__).resolve().parents[1]/'scripts/download_public_atlases.py')
download = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(download)


@contextmanager
def public_server(payload, *, mode='range', content_type='application/octet-stream'):
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(dict(self.headers))
            if mode == 'forbidden':
                self.send_response(403); self.end_headers(); return
            offset = int(self.headers.get('Range', 'bytes=0-').split('=')[1].split('-')[0])
            ranged = mode in {'range', 'bad_range'} and 'Range' in self.headers
            body = payload[offset:] if ranged else payload
            self.send_response(206 if ranged else 200)
            if ranged:
                actual = offset+1 if mode == 'bad_range' else offset
                self.send_header('Content-Range', f'bytes {actual}-{len(payload)-1}/{len(payload)}')
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('ETag', '"public-v1"')
            self.end_headers(); self.wfile.write(body)
        def log_message(self, *_):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/public', requests
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5)


def asset(url, payload, **changes):
    return {'id': 'RNA', 'dataset': 'test_public_atlas', 'url': url,
        'relative_path': 'dataset/counts.tsv.gz', 'format': 'gzip',
        'expected_bytes': len(payload), 'md5': hashlib.md5(payload).hexdigest(), **changes}


def seed_partial(root, item, payload, count=7):
    path = download.destination(root, item['relative_path'])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_name(path.name+'.partial').write_bytes(payload[:count])
    download.atomic_json(path.with_name(path.name+'.partial.json'),
        {'asset_signature': download.signature(item), 'total_bytes': len(payload), 'etag': '"public-v1"'})
    return path


@pytest.mark.parametrize('mode', ['range', 'ignore_range'])
def test_resume_matching206_and_ignored200_both_produce_exact_file(tmp_path, mode):
    payload = gzip.compress(b'gene\tcell\nGENE1\t15\n'*100)
    with public_server(payload, mode=mode) as (url, requests):
        item = asset(url, payload); path = seed_partial(tmp_path, item, payload)
        result = download.download_asset(item, tmp_path, attempts=1)
        assert path.read_bytes() == payload
        assert requests[0]['Range'] == 'bytes=7-'
        assert len(requests) == 1
        assert result['sha256'] == hashlib.sha256(payload).hexdigest()
        assert not path.with_name(path.name+'.partial').exists()


def test_bad_range_cannot_publish_or_append_wrong_offset(tmp_path):
    payload = gzip.compress(b'RNA'*100)
    with public_server(payload, mode='bad_range') as (url, _):
        item = asset(url, payload); path = seed_partial(tmp_path, item, payload)
        with pytest.raises(RuntimeError, match='Content-Range'):
            download.download_asset(item, tmp_path, attempts=1)
        assert not path.exists()


def test_hash_failure_never_publishes_final_filename(tmp_path):
    payload = gzip.compress(b'RNA'*100)
    with public_server(payload) as (url, _):
        item = asset(url, payload, md5='0'*32)
        with pytest.raises(RuntimeError, match='md5 mismatch'):
            download.download_asset(item, tmp_path, attempts=1)
        assert not download.destination(tmp_path, item['relative_path']).exists()


@pytest.mark.parametrize('mode,ctype', [('range', 'text/html'), ('forbidden', 'text/plain')])
def test_browser_html_and403_stop_without_repeated_requests(tmp_path, mode, ctype):
    payload = b'<html>Browser verification required</html>'
    with public_server(payload, mode=mode, content_type=ctype) as (url, requests):
        item = asset(url, payload)
        with pytest.raises(download.BlockedDownload):
            download.download_asset(item, tmp_path, attempts=3)
        assert len(requests) == 1
        assert not download.destination(tmp_path, item['relative_path']).exists()


def test_untracked_existing_file_is_never_overwritten(tmp_path):
    payload = gzip.compress(b'RNA'*100)
    with public_server(payload) as (url, requests):
        item = asset(url, payload); path = download.destination(tmp_path, item['relative_path'])
        path.parent.mkdir(parents=True); path.write_bytes(b'user-supplied evidence')
        with pytest.raises(FileExistsError):
            download.download_asset(item, tmp_path, attempts=1)
        assert path.read_bytes() == b'user-supplied evidence'
        assert not requests


def test_verified_repeat_uses_receipt_without_network_and_checks_changed_file(tmp_path):
    payload = gzip.compress(b'RNA'*100)
    with public_server(payload) as (url, requests):
        item = asset(url, payload)
        first = download.download_asset(item, tmp_path, attempts=1)
        second = download.download_asset(item, tmp_path, attempts=1)
        assert len(requests) == 1 and second['reused_verified_file'] is True
        assert first['sha256'] == second['sha256']
        path = download.destination(tmp_path, item['relative_path'])
        path.write_bytes(b'x'*len(payload))
        with pytest.raises(download.ValidationError):
            download.download_asset(item, tmp_path, attempts=1)
        assert len(requests) == 1


@pytest.mark.parametrize('relative', ['../outside', '/absolute', 'safe/../../outside', 'bad\\path'])
def test_path_escape_is_rejected(tmp_path, relative):
    with pytest.raises(ValueError):
        download.destination(tmp_path, relative)


def test_symlink_destination_escape_is_rejected(tmp_path):
    root = tmp_path/'root'; root.mkdir(); outside = tmp_path/'outside'; outside.mkdir()
    (root/'escape').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        download.destination(root, 'escape/data.gz')


def test_zip_crc_and_invalid_gzip_are_actually_checked(tmp_path):
    blob = io.BytesIO()
    with zipfile.ZipFile(blob, 'w') as archive:
        archive.writestr('counts.txt', 'RNA')
    good = tmp_path/'good.zip'; good.write_bytes(blob.getvalue())
    assert 'zip validation passed' == download.validate_file(good, {'format':'zip'})['integrity']
    bad = tmp_path/'bad.gz'; bad.write_bytes(b'not a gzip stream')
    with pytest.raises(OSError):
        download.validate_file(bad, {'format':'gzip'})


def test_manifest_complete_requires_every_asset_not_just_one_success(tmp_path):
    payload = gzip.compress(b'RNA'*100)
    with public_server(payload) as (url, _), public_server(payload, mode='forbidden') as (blocked, _):
        good = asset(url, payload)
        bad = asset(blocked, payload, id='blocked', relative_path='other/data.gz')
        manifest = tmp_path/'manifest.json'
        manifest.write_text(json.dumps({'schema_version':1, 'root':str(tmp_path/'outputs'), 'assets':[good,bad]}))
        status = tmp_path/'status.json'
        result = download.run_manifest(manifest, status, workers=2, attempts=1)
        assert result['status'] == 'incomplete' and result['completed_assets'] == 1
        assert result['assets']['blocked']['status'] == 'blocked'
        assert json.loads(status.read_text())['assets']['RNA']['receipt']['sha256'] == hashlib.sha256(payload).hexdigest()


def test_redirect_url_queries_and_source_secrets_are_redacted():
    assert 'private' not in download.public_url('https://example.org/data?token=private&download=1')
    assert download.public_url('https://example.org/data?Signature=private', redirect=True) == 'https://example.org/data'
    item = {'url':'https://example.org/data?token=private'}
    assert 'private' not in json.dumps(download.signature(item))
