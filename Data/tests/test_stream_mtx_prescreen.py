import sys
from pathlib import Path
import csv
import gzip
import json

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import stream_mtx_prescreen as prescreen
import qc_geo_sources as geo
from gene_harmonization import harmonize_counts,load_reference_maps


def fixture_paths(tmp_path):
    matrix=tmp_path/'matrix.mtx.gz';features=tmp_path/'features.tsv';barcodes=tmp_path/'barcodes.tsv.gz'
    with gzip.open(matrix,'wt')as f:
        f.write('%%MatrixMarket matrix coordinate integer general\n4 100 9\n'
            '1 3 200\n1 3 200\n2 3 400\n3 3 0\n4 3 10000\n'
            '1 97 800\n2 97 0\n1 99 400\n3 99 400\n')
    features.write_text('A\tA\tGene Expression\nA\tA\tGene Expression\nB\tB\tGene Expression\nPEAK\tPEAK\tPeaks\n')
    with gzip.open(barcodes,'wt')as f:
        for i in range(100):f.write(f'cell_{i}\n')
    return {'matrix':str(matrix),'features':str(features),'barcodes':str(barcodes)}


def test_sparse_empty_barcode_gaps_chunk_boundaries_RNA_only_and_conservative_duplicates(tmp_path):
    paths=fixture_paths(tmp_path)
    proof=prescreen.build_prescreen_cache(paths,'synthetic',cache_root=tmp_path/'cache',minimum_genes=2,minimum_umi=800,coordinate_chunk=2,stats_chunk=7)
    assert proof['source_shape_genes_by_barcodes']==[4,100]
    assert proof['candidate_barcodes']==2 and proof['lower_filter_rejected_barcodes']==98
    assert proof['source_coordinate_entries']==9 and proof['stored_positive_RNA_entries']==6
    saved=ad.read_h5ad(proof['candidate_h5ad'])
    assert saved.obs_names.tolist()==['cell_2','cell_98']and saved.shape==(2,3)
    assert saved.obs.source_original_row.tolist()==[2,98]
    np.testing.assert_array_equal(saved.X.toarray(),[[400,400,0],[400,0,400]])
    assert saved.X.indices.dtype==saved.X.indptr.dtype
    np.testing.assert_array_equal(saved.X[[1,0]].toarray(),[[400,0,400],[400,400,0]])
    assert int(saved.X.sum())==1600
    assert saved.obs.prescreen_positive_entries_upper_bound.tolist()==[3,2]
    canonical,var,_=harmonize_counts(saved.X,saved.var,'s',load_reference_maps())
    # False positive from duplicate source genes is allowed and removed later;
    # no truly passing canonical cell was excluded by the raw upper bound.
    assert np.diff(canonical.indptr).tolist()==[1,2]
    audit=pd.read_csv(proof['all_barcode_audit'],sep='\t')
    assert len(audit)==100 and audit.pass_approved_lower_filters.sum()==2
    assert audit.loc[2,'RNA_UMI']==800 # 10,000 ATAC counts were excluded.
    assert audit.loc[96,'RNA_UMI']==800 and not audit.loc[96,'pass_approved_lower_filters']
    with h5py.File(proof['temporary_CSR'],'r')as f:
        assert 'obs'not in f
        assert len(f['X/indptr'])==101
        assert f['X/indptr'][-1]==6


def test_compact_count_row_never_uses_gapped_original_barcode_row(tmp_path):
    paths=fixture_paths(tmp_path)
    proof=prescreen.build_prescreen_cache(paths,'s',cache_root=tmp_path/'cache',minimum_genes=2,minimum_umi=800,coordinate_chunk=2,stats_chunk=7)
    source=ad.read_h5ad(proof['candidate_h5ad'])
    library={'source_id':'GSETEST','library_id':'GSM1','GSM':'GSM1','clinical_metadata':{},'cell_metadata_join':{}}
    raw,_=geo.apply_version_selection(library,source.obs)
    obs=geo.standardize_obs(library,raw,{})
    assert obs.source_original_row.tolist()==[2,98]
    assert obs.source_count_row.tolist()==[0,1]
    spec,normalized,var=geo.normalize_library_cache('GSETEST::GSM1','GSETEST',None,obs,source.var,
        {'path':proof['candidate_h5ad'],'matrix_key':'X','kind':'lower_prescreen'},staging_root=tmp_path/'normalized')
    saved=ad.read_h5ad(spec['path'])
    np.testing.assert_array_equal(saved.X.toarray(),source.X.toarray())
    assert normalized.source_row.tolist()==[0,1]and normalized.source_original_row.tolist()==[2,98]


@pytest.mark.parametrize('entries,error',[('1 99 400\n1 3 400\n',NotImplementedError),('1 3 0.5\n1 3 1\n',ValueError),('1 101 1\n1 101 2\n',ValueError)])
def test_bad_order_fractional_or_out_of_bounds_fail(tmp_path,entries,error):
    paths=fixture_paths(tmp_path)
    with gzip.open(paths['matrix'],'wt')as f:f.write('%%MatrixMarket matrix coordinate real general\n4 100 2\n'+entries)
    with pytest.raises(error):prescreen.build_prescreen_cache(paths,'bad',cache_root=tmp_path/'cache',minimum_genes=1,minimum_umi=1,coordinate_chunk=1)


def test_csv_table_axes_and_empty_candidate_file(tmp_path):
    paths=fixture_paths(tmp_path)
    genes=tmp_path/'genes.csv';cells=tmp_path/'cells.csv'
    genes.write_text(',x\n1,A\n2,A\n3,B\n4,C\n')
    with cells.open('w',newline='')as f:
        w=csv.writer(f);w.writerow(['x']);w.writerows([[f'F{i}.cell']for i in range(100)])
    paths.update(features=str(genes),barcodes=str(cells))
    proof=prescreen.build_prescreen_cache(paths,'CSV',cache_root=tmp_path/'cache',table_axes=True,minimum_genes=99,minimum_umi=800,coordinate_chunk=2)
    saved=ad.read_h5ad(proof['candidate_h5ad'])
    assert saved.shape==(0,4)and proof['candidate_barcodes']==0
    assert len(pd.read_csv(proof['all_barcode_audit'],sep='\t'))==100


def test_completed_prescreen_cache_is_reused_without_reparse(tmp_path,monkeypatch):
    paths=fixture_paths(tmp_path);kwargs=dict(cache_root=tmp_path/'cache',minimum_genes=2,minimum_umi=800,coordinate_chunk=2)
    first=prescreen.build_prescreen_cache(paths,'reuse',**kwargs)
    # Simulate the early intermediate's mixed sparse-index storage. Repair must
    # preserve the completed cache identity and every RNA count.
    with h5py.File(first['candidate_h5ad'],'r+')as f:
        indices=f['X/indices'][:].astype(np.int32);del f['X/indices'];f['X'].create_dataset('indices',data=indices)
    monkeypatch.setattr(prescreen,'_stream_raw',lambda *a,**kw:pytest.fail('completed source reparsed'))
    second=prescreen.build_prescreen_cache(paths,'reuse',**kwargs)
    assert first==second
    saved=ad.read_h5ad(second['candidate_h5ad'])
    np.testing.assert_array_equal(saved.X[[1,0]].toarray(),[[400,0,400],[400,400,0]])


def test_GEO_limit_fallback_uses_only_approved_lower_filter_and_keeps_row_coordinates(tmp_path,monkeypatch):
    matrix=tmp_path/'matrix.mtx';features=tmp_path/'features.tsv';barcodes=tmp_path/'barcodes.tsv'
    with matrix.open('w')as f:
        f.write('%%MatrixMarket matrix coordinate integer general\n500 5 1000\n')
        for cell in [2,4]:
            for gene in range(1,501):f.write(f'{gene} {cell} 2\n')
    features.write_text(''.join(f'G{i}\tG{i}\tGene Expression\n'for i in range(500)))
    barcodes.write_text('c0\nc1\nc2\nc3\nc4\n')
    build=prescreen.build_prescreen_cache
    monkeypatch.setattr(prescreen,'build_prescreen_cache',lambda paths,source_id,**kwargs:build(paths,source_id,cache_root=tmp_path/'cache',**kwargs))
    lib={'source_id':'GSETEST','library_id':'GSM1','GSM':'GSM1','format':'10x_mtx',
        'resources':{key:{'path':str(p)}for key,p in [('matrix',matrix),('features',features),('barcodes',barcodes)]},
        'clinical_metadata':{},'cell_metadata_join':{}}
    counts,obs,var,origin=geo.load_asset(lib,max_nnz=100_000_000,max_cells=1)
    assert counts is None and origin['kind']=='lower_prescreen_candidate_h5ad'
    assert obs.index.tolist()==['c1','c3']and obs.source_original_row.tolist()==[1,3]
    assert origin['lower_prescreen']['identity']['minimum_genes']==500
    assert origin['lower_prescreen']['identity']['minimum_umi']==800
    raw,_=geo.apply_version_selection(lib,obs)
    standard=geo.standardize_obs(lib,raw,{})
    assert standard.source_count_row.tolist()==[0,1]
    spec,_,_=geo.normalize_library_cache('GSETEST::GSM1','GSETEST',None,standard,var,origin,staging_root=tmp_path/'norm')
    saved=ad.read_h5ad(spec['path'])
    np.testing.assert_array_equal(np.asarray(saved.X.sum(axis=1)).ravel(),[1000,1000])
