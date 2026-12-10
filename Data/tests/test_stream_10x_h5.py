import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import h5py
import numpy as np
import pandas as pd
import anndata as ad
import pytest
from scipy import sparse
from stream_10x_h5 import build_10x_h5_cache
from qc_geo_sources import standardize_obs


def test_native_h5ad_already_materialized_is_not_decompressed_again(tmp_path):
    from stream_10x_h5 import decompress_h5ad
    source=tmp_path/'already_decompressed.h5ad'
    ad.AnnData(sparse.csr_matrix([[2,0],[1,3]],dtype=np.int32)).write_h5ad(source)
    before=source.read_bytes()
    result=decompress_h5ad(source,tmp_path/'unused_cache')
    assert result==str(source.resolve())
    assert source.read_bytes()==before
    assert not(tmp_path/'unused_cache').exists()


def test_gzip_h5ad_decompression_is_exact_and_invalid_hdf5_is_rejected(tmp_path):
    import gzip
    from stream_10x_h5 import decompress_h5ad
    source=tmp_path/'original.h5ad'
    ad.AnnData(sparse.csr_matrix([[7,1]],dtype=np.int32)).write_h5ad(source)
    compressed=tmp_path/'input.h5ad.gz'
    with gzip.open(compressed,'wb')as stream:stream.write(source.read_bytes())
    result=decompress_h5ad(compressed,tmp_path/'cache')
    assert Path(result).read_bytes()==source.read_bytes()
    assert decompress_h5ad(compressed,tmp_path/'cache')==result
    bad=tmp_path/'not_anndata.h5'
    with h5py.File(bad,'w')as handle:handle['values']=[1,2]
    with pytest.raises(ValueError,match='not H5AD'):decompress_h5ad(bad,tmp_path/'bad_cache')
    bad.write_text('not HDF5 or gzip')
    with pytest.raises(ValueError,match='neither native'):decompress_h5ad(bad,tmp_path/'bad_cache')


def test_rna_duplicate_features_stream_count_conservation(tmp_path):
    original=sparse.csc_matrix([[1,0,3],[2,4,0],[9,8,7],[0,5,6]],dtype=np.int64)
    source=tmp_path/'input.h5'
    with h5py.File(source,'w') as f:
        m=f.create_group('matrix')
        for key,value in [('data',original.data),('indices',original.indices),('indptr',original.indptr),('shape',original.shape)]:m[key]=value
        m['barcodes']=np.array(['A-1','B-1','C-1'],dtype='S')
        features=m.create_group('features');features['id']=np.array(['G1','G1','P','G2'],dtype='S')
        features['name']=np.array(['one','one','peak','two'],dtype='S');features['feature_type']=np.array(['Gene Expression','Gene Expression','Peaks','Gene Expression'],dtype='S')
    result=build_10x_h5_cache(source,tmp_path/'cache',chunk_nnz=2)
    data=ad.read_h5ad(result['output'])
    np.testing.assert_array_equal(data.X.toarray(),[[3,0],[4,5],[3,6]])
    assert result['RNA_total_counts']==21 and result['excluded_non_RNA_features']==1
    assert data.obs_names.tolist()==['A-1','B-1','C-1']
    assert data.var_names.tolist()==['G1','G2']
    assert build_10x_h5_cache(source,tmp_path/'cache')==result


def test_numbered_geo_libraries_not_shared_B_batch():
    ids=['Ex_1.1_Suicide_B3_AAACCTGAGGTAGCCA','Ast.2_Control_B3_AAACCTGAGGTAGCCA']
    obs=pd.DataFrame(index=ids)
    study={'GEO_samples':{
        'GSM1':{'Sample_title':['1: Post-mortem'],'characteristics':{'group':['Major Depressive Disorder (MDD)']}},
        'GSM2':{'Sample_title':['2: Post-mortem'],'characteristics':{'group':['Control']}}}}
    lib={'source_id':'GSE144136','library_id':'matrix'}
    result=standardize_obs(lib,obs,study)
    assert result.library_id.tolist()==['GSE144136::GSM1','GSE144136::GSM2']
    assert result.donor_id.tolist()==['GSE144136::subject_1','GSE144136::subject_2']
    assert result.diagnosis.tolist()==['MDD','Control']
    assert result.diagnosis_original.tolist()==['Suicide','Control']


def test_non_geo_output_root_is_collected(tmp_path):
    from test_finalize_integration import make_shard
    import finalize_integration as final
    original=make_shard(tmp_path,'non_geo',['ASD'])
    target=tmp_path/'processed/libraries_non_geo/non_geo';target.parent.mkdir(parents=True)
    original.parent.rename(target)
    import json
    summary=target/'summary.json';value=json.loads(summary.read_text());value['output_shard']=str(target/'singlets.h5ad');summary.write_text(json.dumps(value))
    report=final.collect_completed_shards(tmp_path)
    assert not report['blockers'] and len(report['shard_paths'])==1
    assert report['input_rows_by_source']=={'non_geo':1}
