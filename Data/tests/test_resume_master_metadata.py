import json
import hashlib
from pathlib import Path

import anndata
import h5py
import numpy as np
import pandas as pd
import pytest

from test_merge_shards import make_shard
import finalize_integration
from merge_shards import merge_h5ad_shards
from resume_master_metadata import resume


def setup_master(tmp_path,monkeypatch):
    root=tmp_path/'data';(root/'reports').mkdir(parents=True)
    shard=make_shard(root/'source.h5ad','test_source',[[1,2],[3,4],[5,6],[7,8]],['G1','G2'])
    data=anndata.read_h5ad(shard)
    data.obs['donor_id']=['a','a','b','b']
    data.obs['diagnosis']=['ASD','ASD','Control','Control']
    data.obs['diagnosis_original']=data.obs.diagnosis
    data.obs['label_known']=pd.array([True,True,True,False],dtype='boolean')
    data.write_h5ad(shard)
    output=root/'integrated/master.h5ad';directory=root/'metadata/master'
    audit=finalize_integration.audit_master_metadata([shard],directory)
    merge_h5ad_shards([shard],output,directory)
    with h5py.File(output,'a') as handle:
        for name in ['donor_id_available','donor_diagnosis_heterogeneous','single_diagnosis_donor_eligible']:
            d=handle['obs'].create_dataset(name,shape=(4,),dtype=np.bool_)
            d.attrs['encoding-type']='array';d.attrs['encoding-version']='0.2.0'
    report=root/'reports/postmerge_nullable_bool_recovery_20261129';report.mkdir()
    stat=output.stat();merge_path=directory/'master.merge_manifest.json'
    (report/'independent_matrix_audit.json').write_text(json.dumps(dict(passed=True,master=str(output),
        master_stat_after_read_only_audit=dict(size_bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,inode=stat.st_ino),
        master_HDF5_closed=True,merge_manifest_sha256=hashlib.sha256(merge_path.read_bytes()).hexdigest())))
    (root/'reports/integration_manifest.json').write_text(json.dumps(dict(complete=False,status='failed',
        error='ValueError: unsupported bounded obs encoding for label_known',output=str(output),metadata_audit=audit)))
    (root/'reports/integration_supervisor_status_20261126.json').write_text(json.dumps(dict(status='running',last_error='previous failure')))
    monkeypatch.setattr(finalize_integration,'check_status_gate',lambda root:{'passed':True})
    return root,output,report


def test_recover_only_unpublished_flags_preserves_real_counts_and_nullable_labels(tmp_path,monkeypatch):
    root,output,report=setup_master(tmp_path,monkeypatch)
    before=anndata.read_h5ad(output)
    result=resume(root)
    after=anndata.read_h5ad(output)
    assert result['status']=='complete' and not result['counts_rewritten']
    np.testing.assert_array_equal(before.X.toarray(),after.X.toarray())
    pd.testing.assert_series_equal(before.obs.label_known,after.obs.label_known)
    pd.testing.assert_series_equal(before.obs.diagnosis,after.obs.diagnosis)
    assert after.obs.single_diagnosis_donor_eligible.tolist()==[True,True,True,False]
    assert json.loads((root/'reports/integration_manifest.json').read_text())['complete']
    assert json.loads((root/'reports/integration_supervisor_status_20261126.json').read_text())['status']=='complete'
    assert (report/'unpublished_failed_donor_flags.h5').exists()


def test_published_flags_are_never_replaced_even_with_a_stale_failure_manifest(tmp_path,monkeypatch):
    root,output,report=setup_master(tmp_path,monkeypatch)
    with h5py.File(output,'a') as handle:
        order=list(handle['obs'].attrs['column-order'])
        handle['obs'].attrs['column-order']=np.asarray(order+['donor_id_available'],dtype=h5py.string_dtype())
        handle['obs/donor_id_available'][:]=True
    audit_path=report/'independent_matrix_audit.json';audit=json.loads(audit_path.read_text());stat=output.stat()
    audit['master_stat_after_read_only_audit']=dict(size_bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,inode=stat.st_ino)
    audit_path.write_text(json.dumps(audit))
    with pytest.raises(ValueError,match='already published'):
        resume(root)
    with h5py.File(output,'r') as handle:
        np.testing.assert_array_equal(handle['obs/donor_id_available'][:],[True]*4)
    assert not json.loads((root/'reports/integration_manifest.json').read_text())['complete']


def test_stale_independent_audit_cannot_complete_a_changed_master(tmp_path,monkeypatch):
    root,output,report=setup_master(tmp_path,monkeypatch)
    with h5py.File(output,'a') as handle:handle.attrs['test_change_after_audit']=True
    with pytest.raises(ValueError,match='changed since the independent audit'):
        resume(root)
    assert not (report/'unpublished_failed_donor_flags.h5').exists()
    assert not json.loads((root/'reports/integration_manifest.json').read_text())['complete']
