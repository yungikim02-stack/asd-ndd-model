"""Meaningful mass/no-op, donor leakage, and multiple-testing contracts."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
import torch
import h5py
import json
from scipy import sparse

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import validate_full_master_biology as biology


def test_mass_matching_never_uses_target_or_overdraws_count():
    x=np.array([9.,2.,5.,0.,7.])
    controls=biology.mass_matched_control(x,-4,[0,1,2,3,4],exclude=[0],n=2)
    assert controls==[2,4]
    for control in controls:
        modified=x.copy();modified[control]-=4
        assert modified.min()>=0 and modified.sum()==x.sum()-4


class IdentityModel:
    def forward_readout_cells(self,x):return {'cell_embedding':x}


def toy_encoder():
    result=biology.Encoder.__new__(biology.Encoder)
    result.prior=np.array([[1.,0.],[0.,1.],[.4,.6]])
    result.model=IdentityModel()
    return result


def test_noop_is_identical_for_both_normalizations_and_preserves_original():
    encoder=toy_encoder();x=np.array([3.,4.,0.]);before=x.copy()
    for norm in ['original_library_fixed','library_recomputed']:
        result=encoder.interventions(x,[{}, {2:0.}],norm)
        expected=np.log1p(x*10000/x.sum())@encoder.prior/np.log1p(x*10000/x.sum()).sum()
        np.testing.assert_allclose(result['E1_readout'],np.tile(expected,(2,1)),atol=1e-14)
        np.testing.assert_array_equal(result['E1_readout'][0],result['E1_readout'][1])
    np.testing.assert_array_equal(x,before)


def test_norm_modes_use_exact_signed_count_mass_and_correct_denominators():
    encoder=toy_encoder();x=np.array([3.,4.,0.]);change={0:-1.5}
    for norm,total in [('original_library_fixed',7.),('library_recomputed',5.5)]:
        value=encoder.interventions(x,[change],norm)['E1_readout'][0]
        altered=x.copy();altered[0]-=1.5;weights=np.log1p(altered*10000/total)
        np.testing.assert_allclose(value,weights@encoder.prior/weights.sum(),atol=1e-14)
    with pytest.raises(ValueError,match='negative'):
        encoder.interventions(x,[{0:-4.}], 'library_recomputed')


def test_float32_sensitivity_has_same_path_baseline_and_fractional_counts():
    encoder=toy_encoder();x=np.array([3.,4.,0.])
    for norm in ['original_library_fixed','library_recomputed']:
        baseline,encoded=encoder.cpu32_interventions(x,[{0:0.},{0:-1.5}],norm)
        np.testing.assert_array_equal(baseline['E1_readout'],encoded['E1_readout'][0])
        expected=encoder.interventions(x,[{0:-1.5}],norm)['E1_readout'][0]
        np.testing.assert_allclose(encoded['E1_readout'][1],expected,rtol=2e-6,atol=1e-7)


def fixture_groups():
    return pd.DataFrame({'group_id':range(6),'donor_id':[f'd{i}' for i in range(6)],
                         'dataset':['source']*6,'broad_cell_type':['Astrocyte']*6,
                         'coarse_region':['Cortex']*6,'model_split':['train']*6})


def test_disease_axis_rejects_heldout_donors_mixed_source_and_shared_donor():
    groups=fixture_groups();z=np.arange(12,dtype=float).reshape(6,2)
    axis=biology.training_axis(groups,z,[0,1,2],[3,4,5]);assert np.isclose(np.linalg.norm(axis),1)
    for column,value,match in [('model_split','test','held-out'),('dataset','other','mixes'),('donor_id','d0','share')]:
        bad=groups.copy();bad.loc[5,column]=value
        with pytest.raises(ValueError,match=match):biology.training_axis(bad,z,[0,1,2],[3,4,5])


def test_small_donor_signflip_cannot_become_cell_level_significance():
    assert np.isnan(biology.paired_signflip([1,1]))
    assert biology.paired_signflip([1,1,1])==.25
    assert biology.paired_signflip([0,0,0])==1


def test_bh_excludes_nonestimable_values_without_changing_family():
    result=biology.bh([.01,.03,np.nan,.5])
    np.testing.assert_allclose(result[[0,1,3]],[.03,.045,.5]);assert np.isnan(result[2])


def test_welch_reports_constant_no_difference_as_one():
    delta,p=biology.welch_logcpm(np.ones((3,2)),np.ones((4,2)))
    np.testing.assert_array_equal(delta,0);np.testing.assert_array_equal(p,1)


def test_no_significant_deg_does_not_force_pathway_hits():
    table=pd.DataFrame({'gene_id':[f'ENSG{i}' for i in range(30)],'tested':[True]*30,
                        'q_value':[1.]*30,'delta_log2CPM':[.5]*30})
    result=biology.pathway_ora(table,{'R-HSA-test':set(table.gene_id[:12])},{'R-HSA-test':'fixture'})
    assert len(result)==2
    assert result.DEG_genes.eq(0).all() and result.p_value.eq(1).all() and result.q_value.eq(1).all()


def test_bounded_pseudobulk_preserves_raw_counts_and_query_order(tmp_path,monkeypatch):
    out=tmp_path/'output';out.mkdir();report=tmp_path/'report';report.mkdir()
    root=tmp_path/'model';(root/'results/prepared_20261126').mkdir(parents=True)
    (root/'results/disease_20261126/seed_20261126').mkdir(parents=True)
    monkeypatch.setattr(biology,'OUT',out);monkeypatch.setattr(biology,'REPORT',report);monkeypatch.setattr(biology,'HERE',root)
    raw=sparse.csr_matrix(np.array([[5,0,0,0],[1,2,0,0],[0,0,3,0],[0,4,0,0],[1,0,0,7]],dtype=np.int32))
    master=tmp_path/'master.h5ad'
    with h5py.File(master,'w') as handle:
        x=handle.create_group('X');x.attrs['shape']=raw.shape;x.attrs['encoding-type']='csr_matrix'
        for k,value in [('data',raw.data),('indices',raw.indices.astype(np.int64)),('indptr',raw.indptr.astype(np.int64))]:x.create_dataset(k,data=value)
    before=biology.identity(master)
    manifest=tmp_path/'integration.json';manifest.write_text(json.dumps({'merge':{'raw_count_sum':int(raw.sum()),'nnz':raw.nnz}}))
    (report/'DESIGN.json').write_text(json.dumps({'master_identity':before}))
    np.save(out/'group_codes.npy',np.array([-1,0,0,1,1],dtype=np.int32))
    pd.DataFrame({'gene_id':['g1','g2','g3','g4']}).to_csv(out/'genes.tsv',sep='\t',index=False)
    pd.DataFrame({'group_id':[0,1],'master_row':[1,4]}).to_csv(out/'queries.tsv',sep='\t',index=False)
    read=np.arange(5*128,dtype=np.float32).reshape(5,128)
    np.save(root/'results/prepared_20261126/readouts.npy',read)
    np.save(root/'results/disease_20261126/seed_20261126/cell_embeddings.npy',read*2)
    groups=pd.DataFrame({'group_id':[0,1],'cells':[2,2]})
    biology.stream_pseudobulk({'master_h5ad':str(master),'master_manifest':str(manifest)},groups)
    np.testing.assert_array_equal(np.load(out/'pseudobulk_counts.npy'),[[1,2,3,0],[1,4,0,7]])
    np.testing.assert_array_equal(np.load(out/'pseudobulk_detection.npy'),[[1,1,1,0],[1,1,0,1]])
    np.testing.assert_array_equal(sparse.load_npz(out/'query_counts.npz').toarray(),raw[[1,4]].toarray())
    np.testing.assert_allclose(np.load(out/'group_mean_E2.npy'),np.stack([read[1:3].mean(0)*2,read[3:5].mean(0)*2]))
    result=json.loads((out/'pseudobulk_manifest.json').read_text())
    assert result['raw_count_sum']==23 and result['raw_nnz']==raw.nnz and result['master_identity_unchanged']
    assert biology.identity(master)==before


def test_native_region_directions_keep_ACC_PFC_separate(tmp_path,monkeypatch):
    out=tmp_path/'output';out.mkdir();report=tmp_path/'report';report.mkdir()
    monkeypatch.setattr(biology,'OUT',out);monkeypatch.setattr(biology,'REPORT',report)
    monkeypatch.setattr(biology,'availability',lambda config:{'velmeshev2019':np.ones(3,dtype=bool)})
    columns=pd.DataFrame({'gene_id':['ENSG0000001','ENSG0000002','ENSG0000003'],'symbol':['CHD8','UBE3A','OTHER']})
    columns.to_csv(out/'genes.tsv',sep='\t',index=False)
    group_codes=np.repeat(np.arange(6),40);np.save(out/'group_codes.npy',group_codes.astype(np.int32))
    region_codes=np.tile(np.repeat([0,1],20),6)
    values=[]
    for g,r in zip(group_codes,region_codes):
        chd8=2 if g<3 else (4 if r==0 else 1)
        values.append([chd8,3,97-chd8])
    raw=sparse.csr_matrix(np.asarray(values,dtype=np.int32));master=tmp_path/'master.h5ad'
    with h5py.File(master,'w') as h:
        x=h.create_group('X');x.attrs['shape']=raw.shape
        for k,v in [('data',raw.data),('indices',raw.indices),('indptr',raw.indptr)]:x.create_dataset(k,data=v)
        region=h.create_group('obs').create_group('region')
        region.create_dataset('categories',data=np.array(['ACC','PFC'],dtype=object),dtype=h5py.string_dtype())
        region.create_dataset('codes',data=region_codes)
    before=biology.identity(master)
    groups=pd.DataFrame({'group_id':range(6),'donor_id':[f'd{i}' for i in range(6)],'cells':[40]*6,
                         'dataset':['velmeshev2019']*6,'class_label':['Control']*3+['ASD']*3,
                         'model_split':['train']*6,'broad_cell_type':['Excitatory_neuron']*6,
                         'coarse_region':['Cerebral_cortex']*6})
    result=biology.native_region_directions({'master_h5ad':str(master)},groups)
    table=pd.read_csv(out/'native_region_target_directions.tsv',sep='\t')
    chd8=table.loc[table.symbol.eq('CHD8')&table.scope.eq('all_splits_descriptive')].set_index('native_region')
    assert result['selected_cells_read']==240 and result['native_groups']==12
    assert chd8.loc['ACC','delta_log2CPM']>0 and chd8.loc['PFC','delta_log2CPM']<0
    assert chd8.n_ASD.eq(3).all() and chd8.n_Control.eq(3).all()
    assert biology.identity(master)==before


def test_report_emits_component_data_without_a_new_report_markdown(tmp_path,monkeypatch):
    out=tmp_path/'out';out.mkdir();report=tmp_path/'component';report.mkdir();root=tmp_path/'model'
    monkeypatch.setattr(biology,'OUT',out);monkeypatch.setattr(biology,'REPORT',report);monkeypatch.setattr(biology,'HERE',root)
    pd.DataFrame([{'dataset':'source','broad_cell_type':'Astrocyte','disease':'ASD','scope':'all_splits_descriptive',
                   'n_control':3,'n_disease':3,'tested_genes':100,'BH_significant_genes':0,'BH_significant_pathways':0}]).to_csv(out/'DEG_summary.tsv',sep='\t',index=False)
    pd.DataFrame([{'dataset':'source','broad_cell_type':'Astrocyte','native_region':'ACC','scope':'all_splits_descriptive',
                   'gene_id':'ENSG001','symbol':'CHD8','delta_log2CPM':.1,'measured_in_source':True}]).to_csv(out/'native_region_target_directions.tsv',sep='\t',index=False)
    biology.js(out/'pseudobulk_manifest.json',{'raw_cells_read':12,'raw_nnz':20,'raw_count_sum':100})
    biology.js(out/'deg_manifest.json',{'comparisons':1,'excluded':1})
    biology.js(out/'perturbation_manifest.json',{'C3_rows':0,'C3prime_rows':0,'C4_rows':0,'query_cells_reencoded':0})
    biology.js(out/'native_region_manifest.json',{'native_regions':['ACC'],'native_groups':6})
    result=biology.report({})
    section=json.loads((report/'component_section.json').read_text())
    assert section['title'] and section['source_base']==str(report) and section['markdown']
    assert result['component_section_sha256']==biology.sha(report/'component_section.json')
    assert not (report/'report.md').exists() and not Path(result['report']).exists()
    assert all(Path(path).exists() for path in result['figures'])


def test_gene_count_coverage_is_distinct_from_actual_RNA_mass(tmp_path,monkeypatch):
    out=tmp_path/'out';out.mkdir();root=tmp_path/'model';assets=root/'assets/full_master_prior_20261126';assets.mkdir(parents=True)
    monkeypatch.setattr(biology,'OUT',out);monkeypatch.setattr(biology,'HERE',root)
    pd.DataFrame({'gene_id':['g0','g1','g2','g3'],'symbol':['a','b','c','d']}).to_csv(out/'genes.tsv',sep='\t',index=False)
    pd.DataFrame({'gene_id':['g0','g1','g2','g3'],'description_available':[True,True,False,False]}).to_csv(assets/'nodes.tsv',sep='\t',index=False)
    pd.DataFrame({'source':['g0'],'target':['g2']}).to_csv(assets/'edges.tsv',sep='\t',index=False)
    np.save(out/'pseudobulk_counts.npy',np.array([[1,9,10,80]],dtype=np.uint64))
    groups=pd.DataFrame({'group_id':[0],'donor_id':['d1'],'broad_cell_type':['Astrocyte'],'coarse_region':['Cortex'],'dataset':['source'],'cells':[3]})
    result=biology.coverage_by_RNA(groups)
    rows={row['category']:row for row in result['all_scope_rows']}
    assert rows['functional_and_connected']['gene_fraction']==.25
    assert rows['functional_and_connected']['raw_RNA_fraction']==.01
    assert rows['identifier_only_and_isolated']['raw_RNA_fraction']==.8
    assert result['cells']==3 and result['source_master_reread'] is False
