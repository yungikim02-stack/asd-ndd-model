"""Scientific input invariants for the single-atlas v0 adapter; no real data/GPU."""
import importlib.util
import json
from pathlib import Path
import sys

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
spec=importlib.util.spec_from_file_location('jubao_test_preparation',SCRIPTS/'jubao_preparation.py')
prep=importlib.util.module_from_spec(spec);spec.loader.exec_module(prep)


def arc_fixture(path,counts=None):
    ids=['ENSG00000000001.1','ENSG00000000001.2','ENSG00000000002',
        'ENSRNOG00000000001','chr1:1-20','unresolved_source_feature',
        'ENSG00000000003','ENSG00000000004']
    names=['GAD1','GAD1','GAD2','RatGene','peak','unresolved','NEFM','AllZeroGene']
    types=['Gene Expression']*8;types[4]='Peaks'
    genomes=['GRCh38']*8;genomes[3]='rn6';genomes[5]=''
    if counts is None:counts=np.array([[1,2,0,7,99,4,0,0],[0,0,3,0,4,0,5,0],[0,0,0,0,0,0,1,0]],dtype=np.int32)
    matrix=sparse.csc_matrix(np.asarray(counts).T)
    with h5py.File(path,'w') as handle:
        root=handle.create_group('matrix');features=root.create_group('features')
        for name,values in [('id',ids),('name',names),('feature_type',types),('genome',genomes)]:
            features.create_dataset(name,data=np.asarray(values,dtype='S'))
        root.create_dataset('barcodes',data=np.array([f'BC{i}-1' for i in range(len(counts))],dtype='S'))
        for name,values in [('data',matrix.data),('indices',matrix.indices),('indptr',matrix.indptr),('shape',matrix.shape)]:root.create_dataset(name,data=values)
    return path


def clinical_fixture(pools=5):
    rows=[];members={}
    for pool in range(pools):
        pool_id=f'pool{pool}';members[pool_id]=[]
        for diagnosis in ['Control','SCZ']:
            for individual in range(2):
                donor=f'{diagnosis}_{pool}_{individual}';members[pool_id].append(donor)
                for condition in ['0h','1h','6h']:
                    rows.append(dict(cell_id=f'{donor}::{condition}',donor_id=donor,
                        donor_assignment_verified=True,diagnosis=diagnosis,condition=condition,
                        pool_id=pool_id,cell_type='GABA',cell_type_source='author_annotation'))
    return pd.DataFrame(rows),members


def test_arc_keeps_all_human_rna_sums_duplicate_ids_and_excludes_atac_rat(tmp_path):
    path=arc_fixture(tmp_path/'arc.h5');axes=prep.inspect_arc(path)
    assert list(axes['var'].index)==[f'ENSG{i:011d}' for i in [1,2,3,4]]
    assert axes['report']['duplicate_human_features_summed']==1
    assert axes['report']['verified_nonhuman_reference_RNA_features']==1
    assert axes['report']['nonhuman_or_unresolved_RNA_features']==2
    assert not axes['report']['cell_species_verified_by_human_features']
    parts=list(prep.iter_arc_rows(path,axes,max_rows=3,max_nnz=5))
    assert [(start,stop) for start,stop,_,_ in parts]==[(0,1),(1,3)]
    actual=sparse.vstack([matrix for _,_,matrix,_ in parts]).toarray()
    np.testing.assert_array_equal(actual,[[3,0,0,0],[0,3,5,0],[0,0,1,0]])
    np.testing.assert_array_equal(np.concatenate([stats['all_reference_RNA_UMI'] for *_,stats in parts]),[14,8,1])
    np.testing.assert_array_equal(np.concatenate([stats['verified_nonhuman_reference_RNA_UMI'] for *_,stats in parts]),[7,0,0])
    assert actual.dtype==np.int32
    with pytest.raises(ValueError,match='one ARC barcode'):list(prep.iter_arc_rows(path,axes,max_nnz=4))


@pytest.mark.parametrize('bad',[-1,np.nan,1.2,np.iinfo(np.int32).max+1])
def test_arc_rejects_invalid_raw_counts_before_model(tmp_path,bad):
    path=arc_fixture(tmp_path/'bad.h5')
    with h5py.File(path,'a') as handle:
        values=handle['matrix/data'][:].astype(float);values[0]=bad
        del handle['matrix/data'];handle['matrix'].create_dataset('data',data=values)
    with pytest.raises(ValueError,match='count'):list(prep.iter_arc_rows(path))


def test_duplicate_gene_sum_cannot_overflow_and_conflicting_species_fails(tmp_path):
    counts=np.zeros((1,8),dtype=np.int64);counts[0,:2]=[np.iinfo(np.int32).max,1]
    path=arc_fixture(tmp_path/'overflow.h5',counts)
    with pytest.raises(ValueError,match='int32'):list(prep.iter_arc_rows(path))
    with h5py.File(path,'a') as handle:handle['matrix/features/genome'][0]=b'rn6'
    with pytest.raises(ValueError,match='conflict'):prep.inspect_arc(path)


def test_default_metadata_never_infers_donor_type_or_diagnosis_from_markers_or_pool(tmp_path):
    path=arc_fixture(tmp_path/'arc.h5');axes=prep.inspect_arc(path)
    counts=sparse.vstack([m for _,_,m,_ in prep.iter_arc_rows(path)])
    labels=prep.cell_metadata({'donor_members':['CaseA','ControlB']},axes['barcodes'],counts,axes['var'])
    assert set(labels.cell_type)=={'Unknown'}
    assert labels.donor_id.eq('').all() and labels.diagnosis.eq('').all()
    assert not labels.donor_assignment_verified.any()
    assert not labels.author_singlet_assignment_available.any()
    # Diagnostic marker counts may be audited, but never become author types.
    assert labels.GAD1_GAD2_UMI.iloc[0]==3


def test_exact_partial_author_map_requires_independent_verification_flags(tmp_path):
    path=arc_fixture(tmp_path/'arc.h5');axes=prep.inspect_arc(path)
    counts=sparse.vstack([m for _,_,m,_ in prep.iter_arc_rows(path)])
    source=tmp_path/'author.tsv';pd.DataFrame([dict(barcode='BC0-1',donor_id='001',
        diagnosis='SCZ',cell_type='GABA',is_singlet='true')]).to_csv(source,sep='\t',index=False)
    lib={'cell_metadata_path':str(source),'donor_members':['001']}
    unverified=prep.cell_metadata(lib,axes['barcodes'],counts,axes['var'])
    assert not unverified.donor_assignment_verified.any()
    assert set(unverified.cell_type)=={'Unknown'}
    lib.update(cell_metadata_donor_assignment_verified=True,cell_metadata_author_annotation_verified=True)
    labels=prep.cell_metadata(lib,axes['barcodes'],counts,axes['var'])
    assert labels.donor_id.iloc[0]=='001'  # Leading zeros never disappear in CSV inference.
    assert labels.donor_assignment_verified.tolist()==[True,False,False]
    assert labels.cell_type.tolist()==['GABA','Unknown','Unknown']
    assert labels.author_singlet_assignment_available.tolist()==[True,False,False]
    assert labels.cell_type_source.iloc[1]=='author_cell_annotation_unavailable'
    lib['donor_diagnoses']={'001':'Control'}
    with pytest.raises(ValueError,match='conflicts'):prep.cell_metadata(lib,axes['barcodes'],counts,axes['var'])


def test_clinical_split_uses_real_people_all_times_and_disjoint_pool_components():
    obs,members=clinical_fixture();original=obs.copy(deep=True)
    frame,report=prep.clinical_metadata(obs,members,split_trials=100)
    pd.testing.assert_frame_equal(obs,original)
    assert frame.groupby('donor_id').model_split.nunique().max()==1
    assert frame.groupby('pool_id').model_split.nunique().max()==1
    assert frame.groupby('split_group_id').model_split.nunique().max()==1
    assert set(frame.condition)=={'0h','1h','6h'}
    assert set(frame.time_hours)=={0,1,6}
    assert frame.context.equals(frame.condition)
    assert set(frame.broad_cell_type)=={'Inhibitory_neuron'}
    assert frame.supervised_eligible.all() and frame.supcon_eligible.all()
    assert report['split_component_counts']=={'train':3,'val':1,'test':1}
    assert all(min(counts.values())>=2 for counts in report['donor_counts_by_split_and_class'].values())
    np.testing.assert_array_equal(frame.master_row,np.arange(len(frame)))
    pd.testing.assert_frame_equal(frame,prep.clinical_metadata(obs,members,split_trials=100)[0])


def test_overlapping_cultures_are_joined_transitively():
    members={'a':['one','two'],'b':['two','three'],'c':['three','four'],'d':['other']}
    groups=prep.overlap_components(members)
    assert groups['a']==groups['b']==groups['c'] and groups['a']!=groups['d']
    obs,members=clinical_fixture(6)
    # A participant shared across two pools ties the complete cultures together.
    members['pool1'].append(members['pool0'][0])
    frame,report=prep.clinical_metadata(obs,members,split_trials=100)
    assert report['independent_components']==5
    assert frame.loc[frame.pool_id.isin(['pool0','pool1']),'model_split'].nunique()==1


def test_unassigned_cells_are_readout_only_and_unknown_types_never_get_supcon():
    obs,members=clinical_fixture()
    extra=obs.iloc[0].copy();extra['cell_id']='unassigned';extra['donor_id']='';extra['donor_assignment_verified']=False
    obs=pd.concat([obs,pd.DataFrame([extra])],ignore_index=True);obs.loc[0,'cell_type']='Unknown'
    frame,report=prep.clinical_metadata(obs,members,split_trials=100)
    assert not frame.iloc[0].supervised_eligible and not frame.iloc[0].supcon_eligible
    assert frame.iloc[0].model_split=='readout_only'
    assert frame.iloc[-1].model_split=='readout_only' and not frame.iloc[-1].supervised_eligible
    assert report['readout_only_cells']==2


def test_missing_donor_map_cannot_turn_a_pool_into_clinical_donor():
    obs,members=clinical_fixture();obs['donor_assignment_verified']=False
    with pytest.raises(ValueError,match='pooled library membership'):prep.clinical_metadata(obs,members)
    obs['donor_assignment_verified']=True;obs.loc[0,'donor_id']='wrong_pool_person'
    with pytest.raises(ValueError,match='pool membership'):prep.clinical_metadata(obs,members)


def test_clinical_conflict_or_inadequate_independent_units_blocks():
    obs,members=clinical_fixture();obs.loc[0,'diagnosis']='SCZ'
    with pytest.raises(ValueError,match='conflicting clinical'):prep.clinical_metadata(obs,members)
    obs,members=clinical_fixture(4)
    with pytest.raises(ValueError,match='independent participant'):prep.clinical_metadata(obs,members)


def test_preparation_requires_approved_target_complete_scope_and_true_cell_map(tmp_path):
    config=tmp_path/'config.json';source=tmp_path/'inputs.json';output=tmp_path/'out'
    config.write_text(json.dumps({'task':'SCZ_vs_control_all_times','target_authorized':False}))
    with pytest.raises(ValueError,match='not been authorized'):prep.prepare_dataset(source,output,config_path=config)
    config.write_text(json.dumps({'task':'SCZ_vs_control_all_times','target_authorized':True}))
    source.write_text(json.dumps({'complete':False,'libraries':[]}))
    with pytest.raises(ValueError,match='acquisition is incomplete'):prep.prepare_dataset(source,output,config_path=config)
    count=arc_fixture(tmp_path/'arc.h5')
    libraries=[]
    for condition in ['0h','1h','6h']:
        copy=tmp_path/f'{condition}.h5';copy.write_bytes(count.read_bytes())
        libraries.append(dict(library_id=condition,count_h5_path=str(copy),pool_id='pool',
            condition=condition,capture_identity_verified=True,time_assignment_verified=True,donor_members=['person1','person2']))
    source.write_text(json.dumps({'complete':True,'libraries':libraries}))
    with pytest.raises(ValueError,match='blocked before QC'):prep.prepare_dataset(source,output,config_path=config)
    assert not output.exists()


def test_all_three_time_captures_and_unique_physical_files_are_required(tmp_path):
    path=arc_fixture(tmp_path/'arc.h5')
    lib=dict(library_id='library',count_h5_path=str(path),pool_id='pool',condition='0h',
        capture_identity_verified=True,donor_members=['person'])
    with pytest.raises(ValueError,match='paired source conditions'):prep.validate_libraries({'libraries':[lib]},required_conditions=['0h','1h','6h'])
    other={**lib,'library_id':'duplicate','condition':'6h'}
    with pytest.raises(ValueError,match='physical count file'):prep.validate_libraries({'libraries':[lib,other]})
    with pytest.raises(ValueError,match='time assignment is not verified'):
        prep.validate_libraries({'libraries':[lib]},require_verified_time=True)


def test_verified_registry_aliases_hashes_and_requested_scope(tmp_path):
    assert prep.annotation_verified({'donor_assignments_verified':True},'donor')
    assert prep.annotation_verified({'author_cell_types_verified':True},'cell_type')
    with pytest.raises(ValueError,match='conflicting annotation'):
        prep.annotation_verified({'donor_assignments_verified':True,'cell_metadata_donor_assignment_verified':False},'donor')
    config=tmp_path/'config.json';source=tmp_path/'inputs.json'
    config.write_text(json.dumps({'task':'SCZ_vs_control_all_times','target_authorized':True,'expected_capture_ids':['missing']}))
    source.write_text(json.dumps({'complete':False,'libraries':[]}))
    with pytest.raises(ValueError,match='waiting for explicitly requested'):
        prep.prepare_dataset(source,tmp_path/'out',config_path=config)
    config.write_text(json.dumps({'task':'SCZ_vs_control_all_times','target_authorized':True,'split_seed':1}))
    with pytest.raises(ValueError,match='split seed differs'):
        prep.prepare_dataset(source,tmp_path/'out',config_path=config,seed=2)


def test_interrupted_files_are_preserved_in_unique_archives(tmp_path):
    directory=tmp_path/'prepared';directory.mkdir();(directory/'readouts.npy.partial').write_bytes(b'interrupted')
    archive=tmp_path/'model/archive/interrupted_runs'
    first=Path(prep.preserve_interrupted(directory,['readouts.npy.partial'],archive_root=archive))
    assert (first/'readouts.npy.partial').read_bytes()==b'interrupted'
    assert not (directory/'readouts.npy.partial').exists()
    (directory/'readouts.npy.partial').write_bytes(b'second interruption')
    second=Path(prep.preserve_interrupted(directory,['readouts.npy.partial'],archive_root=archive))
    assert first!=second and (second/'readouts.npy.partial').read_bytes()==b'second interruption'


def test_counts_manifest_and_existing_v0_frozen_readout_contract_end_to_end(tmp_path):
    pytest.importorskip('torch')
    gene_ids=np.asarray([f'ENSG{i:011d}' for i in range(1,406)])
    counts=np.full((12,405),2,dtype=np.int32);counts[:,-1]=0
    matrix=sparse.csc_matrix(counts.T);libraries=[];asset_ids=[]
    for pool in range(5):
        donors=[f'{label}_{pool}_{individual}' for label in ['Control','SCZ'] for individual in range(2)]
        for condition in ['0h','1h','6h']:
            library_id=f'pool{pool}_{condition}';asset_ids.append(library_id)
            path=tmp_path/f'{library_id}.h5';barcodes=[f'BC{i}-1' for i in range(12)]
            with h5py.File(path,'w') as handle:
                root=handle.create_group('matrix');features=root.create_group('features')
                for key,values in [('id',gene_ids),('name',[f'Gene{i}' for i in range(405)]),
                    ('feature_type',['Gene Expression']*405),('genome',['GRCh38']*405)]:
                    features.create_dataset(key,data=np.asarray(values,dtype='S'))
                root.create_dataset('barcodes',data=np.asarray(barcodes,dtype='S'))
                for key,values in [('data',matrix.data),('indices',matrix.indices),('indptr',matrix.indptr),('shape',matrix.shape)]:root.create_dataset(key,data=values)
            annotation=tmp_path/f'{library_id}.tsv'
            pd.DataFrame([dict(barcode=barcode,donor_id=donors[i//3],diagnosis=donors[i//3].split('_')[0],
                cell_type='GABA',is_singlet=True) for i,barcode in enumerate(barcodes)]).to_csv(annotation,sep='\t',index=False)
            libraries.append(dict(library_id=library_id,count_h5_path=str(path),count_h5_sha256=prep.file_sha(path),
                pool_id=f'pool{pool}',condition=condition,capture_identity_verified=True,donor_members=donors,
                time_assignment_verified=True,
                cell_metadata_path=str(annotation),cell_metadata_sha256=prep.file_sha(annotation),
                donor_assignments_verified=True,author_cell_types_verified=True))
    config=tmp_path/'config.json';source=tmp_path/'inputs.json'
    config.write_text(json.dumps({'model_name':'v0','task':'SCZ_vs_control_all_times','target_authorized':True,
        'physical_gpu':0,'split_seed':123,'split_ratios':[.6,.2,.2],'expected_capture_ids':asset_ids,'metadata_split_trials':100,
        'stop_early':False,'main_encoder_receives_time_loss':False,'classification_min_cells':3,
        'minimum_train_groups':3,'minimum_validation_groups':1,'minimum_test_groups':1,
        'minimum_donors_per_class_per_split':2}))
    source.write_text(json.dumps({'complete':False,'libraries':libraries}))
    dataset=prep.prepare_dataset(source,tmp_path/'processed',config_path=config,scorer=lambda selected:np.zeros(selected.shape[0]))
    # A supervisor can die after child completion but before acknowledging the
    # manifest. Re-entering the stage must validate/reuse, not overwrite/fail.
    manifest_identity=prep.file_identity(tmp_path/'processed/dataset_manifest.json')
    source.write_text(json.dumps({'complete':False,'updated_UTC':'new heartbeat','libraries':libraries}))
    reused=prep.prepare_dataset(source,tmp_path/'processed',config_path=config,scorer=lambda _:pytest.fail('completed count stage was recomputed'))
    assert reused==dataset
    assert prep.file_identity(tmp_path/'processed/dataset_manifest.json')==manifest_identity
    assert dataset['shape']==[180,405]
    assert dataset['raw_count_sum']==int(counts.sum())*15
    assert dataset['scope']!='all_brain_master'
    assert dataset['split_policy']['split_seed']==123
    assert dataset['split_policy']['ratios_requested']==[.6,.2,.2]
    from data_preparation import require_final_master
    assert require_final_master(dataset['output'],tmp_path/'processed/dataset_manifest.json')[1]['shape']==[180,405]
    h5ad=ad.read_h5ad(dataset['output'])
    np.testing.assert_array_equal(h5ad.X.toarray(),np.tile(counts,(15,1)))
    assert h5ad.var.index[-1]==gene_ids[-1] and h5ad.X[:,-1].nnz==0
    assert h5ad.obs.cell_id.is_unique
    embeddings=np.random.default_rng(7).normal(size=(405,3)).astype(np.float32)
    prior=tmp_path/'prior.npz';np.savez(prior,gene_ids=gene_ids,embeddings=embeddings)
    prepared=prep.prepare_readouts(tmp_path/'processed/dataset_manifest.json',prior,config,tmp_path/'prepared',device='cpu')
    assert prepared['task']=='SCZ_vs_control_all_times' and prepared['unit_type']=='donor'
    assert prepared['donor_assignment_verified']
    assert prepared['metadata_policy']['config_sha256']==prep.file_sha(config)
    assert np.load(prepared['readouts_path']).shape==(180,3)
    for record in prepared['files'].values():assert record['sha256']==prep.file_sha(record['path'])
    metadata=pd.read_csv(prepared['metadata_path'],sep='\t')
    assert metadata.groupby('donor_id').model_split.nunique().max()==1
    assert set(metadata.condition)=={'0h','1h','6h'}
    assert set(metadata.diagnosis)=={'Control','SCZ'}
    # Validate the actual clinical runner's manifest boundary on CPU, without
    # calling its optimizer, main(), GPU availability or real-data workflow.
    from jubao_diagnosis import read_prepared
    _,_,runner_values,runner_metadata,_,_,support=read_prepared(config,tmp_path/'prepared/preparation_manifest.json')
    assert runner_values.shape==(180,3) and runner_metadata.diagnosis_eligible.all()
    assert support['independent_components']=={'train':3,'val':1,'test':1}
    # Frozen first encoder readouts use expression only, never time/diagnosis.
    np.testing.assert_allclose(np.load(prepared['readouts_path'])[0],np.load(prepared['readouts_path'])[-1])
    reused=prep.prepare_readouts(tmp_path/'processed/dataset_manifest.json',prior,config,tmp_path/'prepared',device='cpu')
    assert reused==prepared
    # Changed values are rejected even when a bare completion flag remains.
    values=np.load(prepared['readouts_path']);values[0,0]+=1;np.save(prepared['readouts_path'],values)
    with pytest.raises(ValueError,match='artifact changed'):
        prep.prepare_readouts(tmp_path/'processed/dataset_manifest.json',prior,config,tmp_path/'prepared',device='cpu')
