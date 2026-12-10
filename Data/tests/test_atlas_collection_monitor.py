"""Offline provenance/completion tests; no network or real atlas data touched."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'monitor_atlas_collection.py'
spec = importlib.util.spec_from_file_location('atlas_monitor', SCRIPT)
monitor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(monitor)


@pytest.fixture
def collection(tmp_path):
    (tmp_path / 'manifests').mkdir()
    assets = [dict(id=f'asset{i}', dataset=f'dataset{i}', url=f'https://example.org/{i}',
                   relative_path=f'dataset{i}/source/data.txt', expected_bytes=4, format='text')
              for i in range(2)]
    for name, asset in zip(monitor.MANIFESTS, assets):
        (tmp_path / 'manifests' / name).write_text(json.dumps(
            dict(schema_version=1, root=str(tmp_path), assets=[asset])))
    return tmp_path, assets


def verified(root, asset):
    path = monitor.destination(root, asset['relative_path'])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'RNA\n')
    receipt = dict(status='complete', asset_signature=monitor.signature(asset),
                   file_identity=monitor.identity(path), bytes=4,
                   sha256=hashlib.sha256(b'RNA\n').hexdigest(), integrity='text validation passed')
    sidecar = path.with_name(path.name + '.receipt.json')
    sidecar.write_text(json.dumps(receipt))
    return path, sidecar, receipt


def test_unverified_final_never_complete(collection):
    root, assets = collection
    path, sidecar, _ = verified(root, assets[0])
    sidecar.unlink()
    verified(root, assets[1])
    report = monitor.scan_collection(root, expected_files=2)
    assert report['status'] == 'incomplete'
    assert report['complete_files'] == 1
    assert report['assets'][0]['status'] == 'unverified_final'
    assert report['downloaded_bytes'] == 8


def test_matching_partial_progress_but_not_complete(collection):
    root, assets = collection
    asset = assets[0]
    path = monitor.destination(root, asset['relative_path'])
    path.parent.mkdir(parents=True)
    path.with_name(path.name + '.partial').write_bytes(b'RN')
    path.with_name(path.name + '.partial.json').write_text(json.dumps(
        dict(asset_signature=monitor.signature(asset), total_bytes=4)))
    verified(root, assets[1])
    report = monitor.scan_collection(root, expected_files=2)
    assert report['status'] == 'incomplete'
    assert report['downloaded_bytes'] == 6
    assert report['assets'][0]['status'] == 'partial'
    path.with_name(path.name + '.partial').write_bytes(b'RNA\n')
    report = monitor.scan_collection(root, expected_files=2)
    assert report['status'] == 'incomplete'
    assert report['assets'][0]['status'] == 'validation_pending'


@pytest.mark.parametrize('mismatch', ['source', 'identity', 'checksum', 'size'])
def test_receipt_mismatch_is_incomplete(collection, mismatch):
    root, assets = collection
    path, sidecar, receipt = verified(root, assets[0])
    verified(root, assets[1])
    if mismatch == 'source':
        receipt['asset_signature']['url'] = 'https://wrong.example.org/file'
    elif mismatch == 'identity':
        receipt['file_identity']['mtime_ns'] += 1
    elif mismatch == 'checksum':
        receipt['sha256'] = 'not-a-hash'
    else:
        receipt['bytes'] += 1
    sidecar.write_text(json.dumps(receipt))
    report = monitor.scan_collection(root, expected_files=2)
    assert report['status'] == 'incomplete'
    assert report['complete_files'] == 1
    assert report['assets'][0]['status'] == 'receipt_mismatch'
    assert report['assets'][0]['downloaded_bytes'] == 0


def test_partial_provenance_required(collection):
    root, assets = collection
    path = monitor.destination(root, assets[0]['relative_path'])
    path.parent.mkdir(parents=True)
    path.with_name(path.name + '.partial').write_bytes(b'RNA\n')
    report = monitor.scan_collection(root, expected_files=2)
    assert report['status'] == 'incomplete'
    assert report['assets'][0]['status'] == 'partial_mismatch'
    assert report['downloaded_bytes'] == 0


def test_only_all_receipt_verified_files_complete(collection):
    root, assets = collection
    for asset in assets:
        verified(root, asset)
    report = monitor.scan_collection(root, expected_files=2)
    assert report['status'] == 'complete'
    assert report['complete_files'] == 2
    assert report['total_bytes'] == report['verified_bytes'] == 8
    # A missing second manifest must prevent a partial scope from completing.
    (root / 'manifests' / monitor.MANIFESTS[1]).unlink()
    assert monitor.scan_collection(root, expected_files=2)['status'] != 'complete'


def test_cached_receipts_recheck_file_and_receipt_identity(collection):
    root, assets = collection
    path, sidecar, receipt = verified(root, assets[0])
    verified(root, assets[1])
    cache = {}
    assert monitor.scan_collection(root, expected_files=2, cache=cache)['status'] == 'complete'
    assert len(cache) == 2
    assert monitor.scan_collection(root, expected_files=2, cache=cache)['status'] == 'complete'
    receipt['asset_signature']['id'] = 'changed'
    sidecar.write_text(json.dumps(receipt))
    assert monitor.scan_collection(root, expected_files=2, cache=cache)['status'] == 'incomplete'


def test_stopped_downloaders_do_not_imply_collection_running(collection, monkeypatch):
    root, _ = collection
    manager = dict(pid=123, alive=True, status='running', errors=[])
    monkeypatch.setattr(monitor, 'inspect_managers', lambda root: [manager])
    report = monitor.scan_collection(root, expected_files=2)
    assert report['status'] == 'running'
    assert report['download_execution_status'] == 'running'
    manager.update(alive=False, status='incomplete', errors=[dict(error='HTTP 403')])
    report = monitor.scan_collection(root, expected_files=2)
    assert report['status'] == 'incomplete'
    assert report['monitor_status'] == 'running'
    assert report['download_execution_status'] == 'not_running'
    assert report['running_download_pids'] == []
    assert report['managers'][0]['errors'] == [dict(error='HTTP 403')]


def test_rate_requires_at_least_120_seconds_and_resets(collection):
    root, _ = collection
    report = monitor.scan_collection(root, expected_files=2)
    first = monitor.update_rate(dict(report), timestamp=1000)
    second = dict(report, downloaded_bytes=2)
    second = monitor.update_rate(second, first, timestamp=1119)
    assert second['measured_bytes_per_second'] is None
    third = monitor.update_rate(dict(report, downloaded_bytes=4), second, timestamp=1120)
    assert third['measured_bytes_per_second'] == pytest.approx(4 / 120)
    assert third['estimated_remaining_transfer_seconds'] == pytest.approx(120)
    fourth = monitor.update_rate(dict(report, downloaded_bytes=1), third, timestamp=1150)
    assert fourth['measured_bytes_per_second'] is None
    changed = dict(report, manifests=[dict(path='other', sha256='changed')], downloaded_bytes=6)
    assert monitor.update_rate(changed, third, timestamp=1300)['measured_bytes_per_second'] is None


def test_slow_large_file_bounds_eta_despite_fast_small_files(collection):
    root, _ = collection
    base = monitor.scan_collection(root, expected_files=2)

    def snapshot(slow, fast):
        assets = [dict(asset_id='huge_slow', expected_bytes=10000, downloaded_bytes=slow),
                  dict(asset_id='small_fast', expected_bytes=1200, downloaded_bytes=fast),
                  dict(asset_id='queued', expected_bytes=100, downloaded_bytes=0)]
        return dict(base, assets=assets, total_bytes=11300, downloaded_bytes=slow + fast)

    initial = monitor.update_rate(snapshot(0, 0), timestamp=1000)
    early = monitor.update_rate(snapshot(119, 1190), initial, timestamp=1119)
    assert early['estimated_remaining_transfer_seconds'] is None
    report = monitor.update_rate(snapshot(120, 1200), early, timestamp=1120)
    assert report['per_asset_rates']['huge_slow']['measured_bytes_per_second'] == 1
    assert report['aggregate_remaining_transfer_seconds'] < 1000
    assert report['bottleneck_asset_id'] == 'huge_slow'
    assert report['estimated_remaining_transfer_seconds'] >= 9880
    assert report['unestimated_remaining_asset_ids'] == ['queued']
    assert report['per_asset_rates']['queued']['measured_bytes_per_second'] is None
    assert report['per_asset_rates']['queued']['estimated_remaining_transfer_seconds'] is None
    reset = monitor.update_rate(snapshot(10, 1200), report, timestamp=1150)
    assert reset['per_asset_rates']['huge_slow']['measured_bytes_per_second'] is None


def test_markdown_explains_validation_and_eta(collection):
    root, _ = collection
    report = monitor.update_rate(monitor.scan_collection(root, expected_files=2), timestamp=1)
    text = monitor.markdown(report)
    assert '검증' in text and '120초' in text and '확정 ETA가 아닙니다' in text
