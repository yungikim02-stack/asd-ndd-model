import csv
import gzip
import importlib.util
import json
from pathlib import Path
import sys

import anndata as ad
import h5py
import numpy as np
import pytest

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
spec=importlib.util.spec_from_file_location('stream_gene_csv',SCRIPTS/'stream_gene_csv.py')
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)


def write_csv(path,rows,header=('','C2','C1','zero','C3','C4'),delimiter=','):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'wt',newline='')as stream:
        writer=csv.writer(stream,delimiter=delimiter);writer.writerow(header);writer.writerows(rows)


def test_bounded_external_transpose_exact_order_empty_cells_and_duplicate_genes(tmp_path):
    source=tmp_path/'counts.csv.gz'
    write_csv(source,[['G2',2,0,0,3,0],['G1',0,4,0,0,5],['G2',7,0,0,0,2],['zero',0,0,0,0,0]])
    before=source.read_bytes();report=module.build_gene_csv_cache(source,tmp_path/'cache',bucket_cells=2,
        max_bucket_nnz=6,buffer_bytes=16)
    result=ad.read_h5ad(report['output'])
    assert result.obs_names.tolist()==['C2','C1','zero','C3','C4']
    assert result.var_names.tolist()==['G2','G1','zero']
    np.testing.assert_array_equal(result.X.toarray(),[[9,0,0],[0,4,0],[0,0,0],[3,0,0],[2,5,0]])
    assert report['duplicate_gene_rows_summed']==1 and report['RNA_total_counts']==23
    assert report['source_nnz']==6 and report['RNA_nnz']==5
    assert report['source_cells_filtered'] is False and report['QC_applied'] is False
    assert report['observed_max_bucket_nnz']<=6 and report['gzip_CRC_verified'] is True
    assert source.read_bytes()==before
    assert not list((tmp_path/'cache').glob('*.scratch'))
    with h5py.File(report['output'])as f:
        assert f['X/indices'].dtype==np.int64 and f['X/indptr'].dtype==np.int64
    assert module.build_gene_csv_cache(source,tmp_path/'cache')==report


@pytest.mark.parametrize('row',[
    ['G',-1,0,0,0,0],['G',1.5,0,0,0,0],['G','nan',0,0,0,0],
    ['G','inf',0,0,0,0],['G','text',0,0,0,0],['',1,0,0,0,0],['G',1,0],
    ['G',2**31,0,0,0,0]])
def test_invalid_counts_or_axes_fail_without_a_final_cache(tmp_path,row):
    source=tmp_path/'bad.csv';write_csv(source,[row])
    with pytest.raises((ValueError,OverflowError)):module.build_gene_csv_cache(source,tmp_path/'cache')
    assert not list((tmp_path/'cache').glob('*.h5ad'))
    assert not list((tmp_path/'cache').glob('*.json'))


def test_duplicate_cell_ids_rejected_and_tab_delimiter_supported(tmp_path):
    source=tmp_path/'bad.csv';write_csv(source,[['G',1,2]],header=['','same','same'])
    with pytest.raises(ValueError,match='unique nonblank'):module.build_gene_csv_cache(source,tmp_path/'badcache')
    tab=tmp_path/'good.txt';write_csv(tab,[['G',1,2]],header=['','C2','C1'],delimiter='\t')
    result=module.build_gene_csv_cache(tab,tmp_path/'goodcache',bucket_cells=1)
    np.testing.assert_array_equal(ad.read_h5ad(result['output']).X.toarray(),[[1],[2]])


def test_single_bucket_limit_explicit_and_completed_csv_stage_reused(tmp_path,monkeypatch):
    source=tmp_path/'counts.csv';write_csv(source,[['G1',1,1,1,1,1],['G2',1,1,1,1,1]])
    directory=tmp_path/'cache'
    with pytest.raises(NotImplementedError,match='decrease bucket_cells'):
        module.build_gene_csv_cache(source,directory,bucket_cells=2,max_bucket_nnz=3)
    assert len(list(directory.glob('*.scratch/stage.json')))==1
    # Completed staging is reusable without rereading the CSV body.
    monkeypatch.setattr(module,'_reader',lambda path: (_ for _ in ()).throw(AssertionError('source reread')))
    result=module.build_gene_csv_cache(source,directory,bucket_cells=2,max_bucket_nnz=4)
    assert result['RNA_total_counts']==10 and result['observed_max_bucket_nnz']==4


def test_interrupted_sparse_assembly_reuses_stage_and_recreates_only_own_partial(tmp_path):
    source=tmp_path/'counts.csv.gz';write_csv(source,[['G1',1,0,2,0,3]])
    interrupted=[False]
    def progress(event):
        if event['stage']=='assembling_gene_csv_CSR' and not interrupted[0]:
            interrupted[0]=True;raise RuntimeError('interrupted')
    with pytest.raises(RuntimeError,match='interrupted'):
        module.build_gene_csv_cache(source,tmp_path/'cache',bucket_cells=2,progress=progress)
    result=module.build_gene_csv_cache(source,tmp_path/'cache',bucket_cells=2)
    np.testing.assert_array_equal(ad.read_h5ad(result['output']).X.toarray(),[[1],[0],[2],[0],[3]])


def test_cached_output_tampering_rejected(tmp_path):
    source=tmp_path/'counts.csv';write_csv(source,[['G1',1,0,2,0,3]])
    result=module.build_gene_csv_cache(source,tmp_path/'cache')
    with open(result['output'],'ab')as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='proof changed'):module.build_gene_csv_cache(source,tmp_path/'cache')


@pytest.mark.parametrize('compressed',[False,True])
def test_R_style_missing_gene_heading_preserves_first_and_last_cell(tmp_path,compressed):
    # R write.table(row.names=TRUE, col.names=TRUE) may leave the gene heading
    # absent. Every header item is a real cell, including the first item.
    source=tmp_path/('counts.csv.gz' if compressed else 'counts.csv')
    write_csv(source,[['G2',7,0,3],['G1',1,4,9],['G2',2,0,0]],
        header=['first_cell','middle_cell','last_cell'])
    proof=module.build_gene_csv_cache(source,tmp_path/'cache',bucket_cells=1)
    result=ad.read_h5ad(proof['output'])
    assert result.obs_names.tolist()==['first_cell','middle_cell','last_cell']
    assert result.var_names.tolist()==['G2','G1']
    np.testing.assert_array_equal(result.X.toarray(),[[9,1],[0,4],[3,9]])
    assert proof['CSV_header_layout']=='implicit_gene_heading_R_style'
    assert proof['RNA_total_counts']==26 and proof['source_nnz']==6


def test_explicit_named_gene_header_and_later_row_width_validation(tmp_path):
    source=tmp_path/'named.csv'
    write_csv(source,[['G1',2,3],['G2',4,5]],header=['gene_symbol','first_cell','last_cell'])
    proof=module.build_gene_csv_cache(source,tmp_path/'goodcache')
    assert proof['CSV_header_layout']=='explicit_gene_heading'
    np.testing.assert_array_equal(ad.read_h5ad(proof['output']).X.toarray(),[[2,4],[3,5]])
    broken=tmp_path/'broken.csv'
    write_csv(broken,[['G1',2,3],['G2',4]],header=['first_cell','last_cell'])
    with pytest.raises(ValueError,match='row 3 has the wrong number'):
        module.build_gene_csv_cache(broken,tmp_path/'badcache')
    assert not list((tmp_path/'badcache').glob('*.h5ad'))


def test_missing_first_count_is_not_silently_interpreted_as_gene_heading(tmp_path):
    source=tmp_path/'ambiguous.csv'
    write_csv(source,[['G1',2]],header=['first_cell','last_cell'])
    with pytest.raises(ValueError,match='explicit blank or named gene heading'):
        module.build_gene_csv_cache(source,tmp_path/'cache')


def test_primary_bounded_reader_uses_same_R_style_header_and_stream_fallback(tmp_path):
    from qc_geo_sources import read_dense_gene_csv, PendingSourceError
    source=tmp_path/'counts.csv.gz'
    write_csv(source,[['G1',7,0,3],['G2',1,4,9]],header=['first_cell','middle_cell','last_cell'])
    counts,obs,var=read_dense_gene_csv(source,max_nnz=6)
    assert obs.index.tolist()==['first_cell','middle_cell','last_cell']
    np.testing.assert_array_equal(counts.toarray(),[[7,1],[0,4],[3,9]])
    with pytest.raises(PendingSourceError,match='bounded_nnz'):
        read_dense_gene_csv(source,max_nnz=1)
