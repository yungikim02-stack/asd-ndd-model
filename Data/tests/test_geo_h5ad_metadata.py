import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from geo_h5ad_metadata import enrich_h5ad_source
from qc_geo_sources import load_asset, standardize_obs
from source_readers import read_h5ad_rows


def test_verified_gse254569_preparations_not_shared_lib_batch():
    source=pd.DataFrame({'Donor':['s2','s1','s2'],
        'Classification':['MajorDepression','Schizophrenia','MajorDepression'],
        'lib_batch':['15','15','15'],'celltypes_final':['Exc_L2-3','OPC','Astro_PP']},
        index=['B','A','C'])
    study={'GEO_samples':{
        'GSM2':{'Sample_title':['s2_PFC_RNA'],'Sample_organism_ch1':['Homo sapiens'],
            'characteristics':{'classification':['MajorDepression'],'sex':['Female']}},
        'GSM1':{'Sample_title':['s1_PFC_RNA'],'Sample_organism_ch1':['Homo sapiens'],
            'characteristics':{'classification':['Schizophrenia'],'sex':['Male']}}}}
    lib={'source_id':'GSE254569','library_id':'combined.h5ad'}
    result=standardize_obs(lib,source,study)
    assert result.library_id.tolist()==['GSE254569::GSM2','GSE254569::GSM1','GSE254569::GSM2']
    assert result.donor_original_id.tolist()==['s2','s1','s2']
    assert result.diagnosis.tolist()==['MajorDepression','Schizophrenia','MajorDepression']
    assert result.cell_type_original.tolist()==['Exc_L2-3','OPC','Astro_PP']
    assert result.source_cell_id.tolist()==source.index.tolist()
    assert source.columns.tolist()==['Donor','Classification','lib_batch','celltypes_final']
    conflict=source.copy();conflict.loc['B','Classification']='Control'
    with pytest.raises(ValueError,match='classifications disagree'):
        standardize_obs(lib,conflict,study)


def test_gse254205_author_scrublet_samples_not_sequencing_records():
    source=pd.DataFrame({'sample':['1354','1244'],'type':['ad apoe 33','nd apoe 33']},index=['A','B'])
    study={'GEO_samples':{}}
    for capture,original,dx,sex in [('13-54','ad apoe 33','AD','Female'),('12-44','nd apoe 33','Healthy','Female')]:
        for lane in ['001','002','003','004']:
            study['GEO_samples'][capture+'-'+lane]={'Sample_title':[f'Sample {capture}-L{lane} [snRNA-seq]'],
                'Sample_organism_ch1':['Homo sapiens'],
                'characteristics':{'disease status':[dx],'sex':[sex],'treatment':[original]}}
    result=standardize_obs({'source_id':'GSE254205','library_id':'combined.h5ad'},source,study)
    assert result.library_id.tolist()==['GSE254205::LDAM_sample_1354','GSE254205::LDAM_sample_1244']
    assert result.diagnosis.tolist()==['AD','Control']
    assert result.library_resolution.str.contains('per_sample_Scrublet').all()
    bad=source.copy();bad.loc['A','sample']='9999'
    with pytest.raises(ValueError,match='lacks exact GEO library identity'):
        standardize_obs({'source_id':'GSE254205','library_id':'combined.h5ad'},bad,study)


def test_materialized_h5ad_counts_layer_selected_instead_of_log_X(tmp_path):
    raw=sparse.csr_matrix([[1,3,0],[5,0,2]],dtype=np.float32)
    data=ad.AnnData(raw.copy());data.layers['counts']=raw.copy();data.X.data=np.log1p(data.X.data)
    path=tmp_path/'source.h5ad';data.write_h5ad(path)
    library={'source_id':'fixture','library_id':'combined.h5ad','format':'h5ad_gzip',
        'resources':{'matrix':{'path':str(path)}}}
    counts,obs,var,origin=load_asset(library,max_nnz=100,max_cells=100)
    assert counts is None and origin['matrix_key']=='layers/counts'
    loaded=read_h5ad_rows(origin['path'],origin['matrix_key'],np.array([0,1]))
    np.testing.assert_array_equal(loaded.toarray(),raw.toarray())
