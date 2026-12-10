from pathlib import Path
import json
import os
import shutil
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import source_read_mirrors as mirrors
import source_readers
from accelerate_h5ad_reads import verify_coordinator
import accelerate_h5ad_reads as acceleration


def publish(tmp_path, source=None):
    source = source or tmp_path/'canonical.bin'
    if not source.exists(): source.write_bytes(b'canonical counts\x00'*3000)
    target = tmp_path/'fast/cache.bin'
    entry = mirrors.copy_verified(source, target, reserve_bytes=0)
    manifest = tmp_path/'mirrors.json'
    mirrors.write_json(manifest, {'complete': True,
        'changes_QC_or_canonical_provenance': False, 'entries': [entry]})
    return source, target, entry, manifest


def test_copy_digest_preserves_source_and_commits_readonly_target(tmp_path):
    source, target, entry, manifest = publish(tmp_path)
    assert source.read_bytes() == target.read_bytes()
    assert entry['source_stream_sha256'] == entry['target_sha256'] == mirrors.sha256(source)
    assert not (target.stat().st_mode & 0o222)
    assert entry['source_modified'] is False
    expected = {str(source): {'bytes': source.stat().st_size, 'mtime_ns': source.stat().st_mtime_ns}}
    mirrors.load_manifest(manifest, expected_sources=expected, verify_bytes=True)
    assert mirrors.copy_verified(source, target, reserve_bytes=0) == entry


def test_source_identity_change_blocks_reuse_and_reads(tmp_path):
    source, target, entry, manifest = publish(tmp_path)
    source.write_bytes(b'changed canonical source')
    with pytest.raises(ValueError, match='canonical source identity changed'):
        mirrors.load_manifest(manifest, verify_bytes=True)
    assert target.read_bytes() != source.read_bytes()


def test_same_size_target_tampering_fails_hash_even_if_timestamp_restored(tmp_path):
    source, target, entry, manifest = publish(tmp_path)
    before = target.stat(); target.chmod(0o644)
    with target.open('r+b') as handle: handle.write(b'CORRUPTED')
    os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns)); target.chmod(0o444)
    assert mirrors.identity(target) == entry['target_identity']
    with pytest.raises(ValueError, match='SHA256 changed'):
        mirrors.load_manifest(manifest, verify_bytes=True)


def test_insufficient_space_never_publishes_target(tmp_path, monkeypatch):
    source = tmp_path/'canonical.bin'; source.write_bytes(b'counts')
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(mirrors.shutil, 'disk_usage', lambda _: type(usage)(usage.total, usage.total-1, 1))
    with pytest.raises(OSError, match='insufficient fast-disk'):
        mirrors.copy_verified(source, tmp_path/'fast/cache.bin', reserve_bytes=2)
    assert not (tmp_path/'fast/cache.bin').exists()


def test_source_changed_during_copy_does_not_publish_verified_bytes(tmp_path):
    source = tmp_path/'canonical.bin'; source.write_bytes(b'x'*100)
    def mutate(_): source.write_bytes(b'changed source')
    with pytest.raises(RuntimeError, match='canonical source changed'):
        mirrors.copy_verified(source, tmp_path/'fast/cache.bin', reserve_bytes=0, progress=mutate)
    assert not (tmp_path/'fast/cache.bin').exists()
    assert not (tmp_path/'fast/cache.bin.verification.json').exists()


def test_unknown_canonical_source_or_writable_target_refused(tmp_path):
    source, target, entry, manifest = publish(tmp_path)
    with pytest.raises(ValueError, match='not in the immutable job plan'):
        mirrors.load_manifest(manifest, expected_sources={})
    target.chmod(0o644)
    with pytest.raises(ValueError, match='readonly'):
        mirrors.load_manifest(manifest)


def test_real_count_reader_mirror_preserves_rows_gene_order_and_duplicates(tmp_path, monkeypatch):
    source = tmp_path/'canonical.h5ad'
    counts = sparse.csr_matrix([[1,0,7],[0,9,2],[4,3,0]], dtype=np.int32)
    ad.AnnData(counts, var=pd.DataFrame(index=['ENSG3','ENSG1','SYMBOL::X'])).write_h5ad(source)
    source, target, entry, manifest = publish(tmp_path, source)
    original = source_readers.read_h5ad_rows
    monkeypatch.setattr(mirrors, '_ORIGINAL_READER', None)
    monkeypatch.setattr(mirrors, '_ACTIVE', {})
    monkeypatch.setattr(mirrors, '_AUDIT', {})
    monkeypatch.setattr(source_readers, 'read_h5ad_rows', original)
    proof = mirrors.install_read_mirrors(manifest, verify_bytes=True)
    requested = np.array([2,0,2],dtype=np.int64)
    result = source_readers.read_h5ad_rows(source, 'X', requested)
    np.testing.assert_array_equal(result.toarray(), counts[requested].toarray())
    assert proof['canonical_source_metadata_unchanged']
    assert mirrors.read_audit()[str(source)]['physical_path'] == str(target)
    before = mirrors.read_audit()
    # A new unrelated source still delegates to its original physical path.
    other = tmp_path/'other.h5ad'; ad.AnnData(counts).write_h5ad(other)
    np.testing.assert_array_equal(source_readers.read_h5ad_rows(other,'X',np.array([1])).toarray(), counts[[1]].toarray())
    assert mirrors.read_audit_since(before) == []
    target.chmod(0o644)
    with pytest.raises(ValueError, match='readonly'):
        source_readers.read_h5ad_rows(source, 'X', requested)


def test_only_exact_own_coordinator_can_be_signalled(tmp_path):
    script = tmp_path/'parallel_h5ad_qc.py'; script.touch()
    proc = tmp_path/'proc/123'; proc.mkdir(parents=True)
    (proc/'cmdline').write_bytes(b'python\0'+str(script).encode()+b'\0--run\0--workers\0'+b'2\0')
    assert '--run' in verify_coordinator(123, script, proc_root=tmp_path/'proc')
    (proc/'cmdline').write_bytes(b'python\0other_script.py\0--run\0')
    with pytest.raises(ValueError, match='refusing to signal'):
        verify_coordinator(123, script, proc_root=tmp_path/'proc')


def test_failed_staging_never_signals_or_stops_the_existing_coordinator(tmp_path, monkeypatch):
    root=tmp_path/'Data';plan=root/'staging/jobplan.json';plan.parent.mkdir(parents=True)
    source=tmp_path/'raw.h5ad';source.write_bytes(b'raw original counts')
    plan.write_text(json.dumps({'sources':{'source':{'spec':{'path':str(source)},
        'source_stat':{'bytes':source.stat().st_size,'mtime_ns':source.stat().st_mtime_ns}}}}))
    def fail_copy(*args,**kwargs):raise OSError('NVMe full')
    monkeypatch.setattr(acceleration,'copy_verified',fail_copy)
    monkeypatch.setattr(acceleration.os,'kill',lambda *args:pytest.fail('copy failure must not signal any process'))
    with pytest.raises(OSError,match='NVMe full'):
        acceleration.accelerate(root,plan_path=plan,source_ids=['source'],cache_dir=tmp_path/'SSD',coordinator_pid=123)
    status=json.loads((root/'reports/h5ad_NVMe_acceleration_status_20261127.json').read_text())
    assert status['status']=='failed' and status['canonical_inputs_and_QC_modified'] is False
    assert not (root/'metadata/h5ad_read_mirrors_20261127.json').exists()
    assert source.read_bytes()==b'raw original counts'
