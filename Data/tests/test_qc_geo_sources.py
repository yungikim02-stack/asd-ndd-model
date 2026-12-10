import sys
from pathlib import Path
import json
import gzip

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import qc_geo_sources as geo
from common_qc import QCConfig
from gene_harmonization import load_reference_maps


def library(source='GSETEST',gsm='GSM1'):
    return {'source_id':source,'library_id':gsm or'shared','GSM':gsm,
        'clinical_metadata':{'organism':['Homo sapiens']},'cell_metadata_join':{}}


def test_dense_stream_transpose_duplicates_and_integer_validation(tmp_path):
    path=tmp_path/'counts.csv.gz'
    with gzip.open(path,'wt')as f:f.write(',c1,c2\nA,1,0\nB,0,2\nA,3,1\n')
    counts,obs,var=geo.read_dense_gene_csv(path,rows_per_chunk=1)
    assert obs.index.tolist()==['c1','c2'];assert var.index.tolist()==['A','B']
    np.testing.assert_array_equal(counts.toarray(),[[4,0],[1,2]])
    with pytest.raises(geo.PendingSourceError,match='bounded_nnz'):
        geo.read_dense_gene_csv(path,max_nnz=2,rows_per_chunk=1)
    with gzip.open(path,'wt')as f:f.write(',c1\nA,0.5\n')
    with pytest.raises(ValueError,match='non-integer'):geo.read_dense_gene_csv(path)


def test_GSM_never_becomes_independent_donor_and_unknown_labels_retained():
    obs=geo.standardize_obs(library(),pd.DataFrame(index=['AAAA-1','CCCC-1']),{})
    assert len(obs.columns)>=20
    assert obs.library_id.tolist()==['GSETEST::GSM1']*2
    assert obs.donor_id.eq('').all()and not obs.label_known.any()and not obs.train_eligible.any()
    assert obs.donor_mapping_status.eq('unknown').all()
    assert geo.normalized_diagnosis('Case')=='Case'
    assert geo.normalized_diagnosis('CTL')=='Control'


def test_combined_GEM_suffix_retains_all_captures_without_faking_people():
    obs=geo.standardize_obs(library('GSE288106',None),pd.DataFrame(index=['AAAA-1','CCCC-2','TTTT-18']),{})
    assert obs.library_id.tolist()==['GSE288106::GEM_1','GSE288106::GEM_2','GSE288106::GEM_18']
    assert obs.donor_id.eq('').all()
    pooled=geo.standardize_obs(library('GSE259298',None),pd.DataFrame({'SampleID':['Ctrl_1']},index=['98139-0']),{})
    assert pooled.library_id.eq('').all()
    assert pooled.library_resolution.eq('pooled_well_assignment_unresolved').all()


def test_sidecar_exact_join_preserves_matrix_order_and_rejects_duplicates(tmp_path):
    path=tmp_path/'metadata.csv'
    pd.DataFrame({'Barcode':['c2','c1'],'Patient':['P2','P1'],'Diagnosis':['ASD','Control'],'orig.ident':['L2','L1']}).to_csv(path,index=False)
    lib=library('GSE222494',None)
    lib.update(metadata_resources=[{'path':str(path)}],cell_metadata_join={'metadata_filename_contains':'metadata','cell_join_key':'Barcode','donor_column':'Patient','diagnosis_column':'Diagnosis'})
    aligned=geo.attach_cell_metadata(lib,pd.DataFrame(index=['c1','c2']))
    assert aligned.Patient.tolist()==['P1','P2']
    obs=geo.standardize_obs(lib,aligned,{})
    assert obs.donor_id.tolist()==['GSE222494::P1','GSE222494::P2']
    assert obs.library_id.tolist()==['GSE222494::L1','GSE222494::L2']
    assert obs.diagnosis.tolist()==['Control','ASD']
    pd.concat([pd.read_csv(path),pd.read_csv(path)]).to_csv(path,index=False)
    with pytest.raises(ValueError,match='Duplicate IDs'):geo.attach_cell_metadata(lib,pd.DataFrame(index=['c1','c2']))


def test_selected_capture_QC_count_preservation_resume_and_changed_cache_guard(tmp_path,monkeypatch):
    counts=sparse.csr_matrix([[2,3],[3,2],[2,3],[3,2],[2,3],[3,2]],dtype=np.int64)
    raw_obs=pd.DataFrame(index=[f'c{i}'for i in range(6)])
    var=pd.DataFrame({'gene_symbol':['A','B']},index=['A','B'])
    origin={'kind':'synthetic','source_stats':{'matrix':{'bytes':1}}}
    monkeypatch.setattr(geo,'load_asset',lambda *a,**k:(counts,raw_obs,var,origin))
    config=QCConfig(minimum_genes=1,minimum_umi=1,minimum_cells_per_library=3)
    scorer=lambda matrix,**kw:np.zeros(matrix.shape[0])
    progress=[]
    kwargs=dict(output_root=tmp_path/'out',staging_root=tmp_path/'normalized',scorer=scorer,progress=progress.append)
    results,pending=geo.process_asset(library(),{},load_reference_maps(),config,**kwargs)
    assert not pending and results[0]['status']=='passed'and results[0]['kept_cells']==6
    assert len(progress)==1 and progress[0]==results[0]
    result=ad.read_h5ad(results[0]['output_shard'])
    np.testing.assert_array_equal(result.X.toarray(),counts.toarray())
    assert result.obs.donor_id.eq('').all()and not result.obs.label_known.any()
    assert result.obs.qc_pass.all()and result.obs.index.is_unique
    resumed,_=geo.process_asset(library(),{},load_reference_maps(),config,**kwargs)
    assert resumed==results
    origin['source_stats']['matrix']['bytes']=2
    with pytest.raises(ValueError,match='cache identity changed'):
        geo.process_asset(library(),{},load_reference_maps(),config,**kwargs)


def test_combined_without_capture_mapping_is_explicitly_pending(tmp_path,monkeypatch):
    counts=sparse.csr_matrix([[1,2],[2,1]])
    obs=pd.DataFrame(index=['c1','c2']);var=pd.DataFrame({'gene_symbol':['A','B']},index=['A','B'])
    monkeypatch.setattr(geo,'load_asset',lambda *a,**k:(counts,obs,var,{'kind':'synthetic'}))
    results,pending=geo.process_asset(library('GSEUNKNOWN',None),{},load_reference_maps(),QCConfig(),output_root=tmp_path)
    assert results==[]and pending[0]['status']=='pending_capture_library_mapping'and pending[0]['cells']==2


def test_Maitra_female_exact_row_selection_avoids_duplicate_male_processing(tmp_path,monkeypatch):
    counts=sparse.csr_matrix([[2,3],[99,99],[3,2],[98,98],[2,3],[97,97]],dtype=np.int64)
    raw_obs=pd.DataFrame(index=['F1.c1','M1.c1','F1.c2','M24_2.c2','F1.c3','M34.c3'])
    var=pd.DataFrame({'gene_symbol':['A','B']},index=['A','B'])
    monkeypatch.setattr(geo,'load_asset',lambda *a,**k:(counts,raw_obs,var,{'kind':'synthetic'}))
    config=QCConfig(minimum_genes=1,minimum_umi=1,minimum_cells_per_library=3)
    results,audit=geo.process_asset(library('GSE213982',None),{},load_reference_maps(),config,
        output_root=tmp_path/'out',staging_root=tmp_path/'norm',scorer=lambda m,**k:np.zeros(len(m.toarray())))
    assert results[0]['kept_cells']==3 and audit[0]['cells']==3
    assert audit[0]['status']=='excluded_alternate_processing_version'
    saved=ad.read_h5ad(results[0]['output_shard'])
    np.testing.assert_array_equal(saved.X.toarray(),counts[[0,2,4]].toarray())
    assert saved.obs.source_original_row.tolist()==[0,2,4]
    assert saved.obs.source_cell_id.str.startswith('F').all()
    with pytest.raises(ValueError,match='Unrecognized Maitra'):
        geo.apply_version_selection(library('GSE213982',None),pd.DataFrame(index=['UNDEFINED.cell']))
