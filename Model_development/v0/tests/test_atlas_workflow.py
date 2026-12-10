import json
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import atlas_workflow as workflow


def make_metadata(ids_by_label, times=('D52',), library_prefix='lib'):
    rows=[]
    for label, identities in ids_by_label.items():
        for ident in identities:
            for time in times:
                for n in range(3):
                    rows.append(dict(cell_id=f'{ident}::{label}::{time}::{n}',identity_id=ident,
                                     target_label=label,time_point=time,
                                     library_id=f'{library_prefix}_{label}_{time}',
                                     supervision_eligible=True,cell_type='Glut',context_id='Glut|'+time))
    return pd.DataFrame(rows)


def test_small_scz_cv_never_splits_a_donor_and_covers_every_test_cell_once():
    meta=make_metadata({'Control':['c1','c2','c3','c4'],'SCZ':['s1','s2','s3']})
    ds=dict(split_method='stratified_identity',n_splits=3,class_names=['Control','SCZ'])
    folds=workflow.build_folds(meta,ds,dict(split_seed=1))
    assert len(folds)==3
    seen=[]
    for fold in folds:
        assert not set(fold['train_identity_ids'])&set(fold['test_identity_ids'])
        assert min(fold['training_identities_per_class'].values())>=2
        seen+=fold['test_identity_ids']
    assert sorted(seen)==sorted(meta.identity_id.unique())


def test_ko_keeps_real_line_ids_while_its_test_capture_and_time_are_unseen():
    meta=make_metadata({'WT':['a','b'],'KO':['a','b']},times=['0h','1h','6h'])
    ds=dict(split_method='leave_one_time_out',class_names=['WT','KO'])
    folds=workflow.build_folds(meta,ds,dict(split_seed=1))
    assert len(folds)==3
    for fold in folds:
        assert not set(fold['train_time_points'])&set(fold['test_time_points'])
        assert fold['training_identities_per_class']=={'KO':2,'WT':2}
    assert sorted(t for fold in folds for t in fold['test_time_points'])==['0h','1h','6h']


def test_jerber_holds_out_entire_connected_component():
    meta=make_metadata({'NONE':['a','b','c','d','e','f'],'ROT':['a','b','c','d','e','f']})
    groups={'a':'one','b':'one','c':'two','d':'two','e':'three','f':'three'}
    ds=dict(split_method='co_culture_component',class_names=['NONE','ROT'])
    folds=workflow.build_folds(meta,ds,dict(split_seed=1),component_map=groups)
    for fold in folds:
        assert {groups[x] for x in fold['test_identity_ids']}=={fold['held_out_component']}
        assert fold['held_out_component'] not in {groups[x] for x in fold['train_identity_ids']}


def test_after_qc_insufficient_training_identities_are_not_hidden():
    meta=make_metadata({'Control':['a','b'],'SCZ':['c','d']})
    ds=dict(split_method='stratified_identity',n_splits=2,class_names=['Control','SCZ'])
    with pytest.raises(ValueError,match='two training identities'):
        workflow.build_folds(meta,ds,dict(split_seed=1))


def test_gene_universe_is_feature_only_union_and_preserves_unmapped_nodes(tmp_path,monkeypatch):
    import atlas_inputs
    frames=[pd.DataFrame({'symbol':['A','B'],'mito':[False,False]},index=['ENSG1','SYMBOL::B']),
            pd.DataFrame({'symbol':['C','A'],'mito':[False,False]},index=['ENSG3','ENSG1'])]
    monkeypatch.setattr(atlas_inputs,'inspect_gene_universe',lambda ds:frames[ds['i']].copy())
    config={'results_root':str(tmp_path),'datasets':[{'id':'one','key':'one','i':0},{'id':'two','key':'two','i':1}]}
    path=workflow.create_gene_universe(config);record=json.loads(path.read_text())
    genes=pd.read_csv(record['genes_path'],sep='\t').gene_id.tolist()
    assert genes==['ENSG1','SYMBOL::B','ENSG3']
    assert record['gene_universe_only'] and not record['diagnoses_used'] and not record['expression_used']
    assert not record['clinical_master']


def test_readouts_align_gene_order_and_reject_changed_metadata_cache(tmp_path):
    data_dir=tmp_path/'data';data_dir.mkdir()
    source=data_dir/'counts.h5ad'
    counts=sparse.csr_matrix([[2,0],[0,3]],dtype=np.int32)
    cells=['c1','c2'];obs=pd.DataFrame(index=cells)
    anndata.AnnData(counts,obs=obs,var=pd.DataFrame(index=['gB','gA'])).write_h5ad(source)
    metadata=data_dir/'metadata.tsv'
    pd.DataFrame({'cell_id':cells,'identity_id':['a','b']}).to_csv(metadata,sep='\t',index=False)
    workflow.write_json(data_dir/'dataset_manifest.json',dict(complete=True,counts_location='X',normalization='none',output=str(source),metadata_path=str(metadata)))
    results=tmp_path/'results';(results/'shared_prior').mkdir(parents=True)
    np.savez(results/'shared_prior/frozen_gene_prior.npz',gene_ids=['gA','gB','unmeasured'],embeddings=np.array([[1,2],[3,4],[9,9]],dtype=np.float32))
    ds=dict(key='fixture',prepared_data_dir=str(data_dir),results_dir=str(results/'fixture'),report_dir=str(tmp_path/'report'))
    config=dict(results_root=str(results),globals={'max_chunk_nnz':5},datasets=[ds])
    record=workflow.prepare_readouts(config,'fixture',device='cpu')
    np.testing.assert_allclose(np.load(record['readouts_path']),[[3,4],[1,2]])
    assert workflow.prepare_readouts(config,'fixture',device='cpu')['complete']
    pd.DataFrame({'cell_id':cells[::-1],'identity_id':['b','a']}).to_csv(metadata,sep='\t',index=False)
    with pytest.raises(ValueError,match='different inputs'):
        workflow.prepare_readouts(config,'fixture',device='cpu')
