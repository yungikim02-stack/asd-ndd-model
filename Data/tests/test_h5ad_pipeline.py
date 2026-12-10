from pathlib import Path
import sys
import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from qc_h5ad_sources import process_library,deduplicate_exact_cells
from common_qc import QCConfig
from gene_harmonization import load_reference_maps


def test_real_sparse_io_qc_keeps_counts_and_unknown_metadata_and_resumes(tmp_path):
    counts=sparse.csr_matrix(np.full((400,1000),2,dtype=np.int32))
    counts.data[counts.indptr[0]:counts.indptr[1]]=0
    counts.eliminate_zeros()
    genes=[f"ENSG{i:011d}" for i in range(1000)]
    var=pd.DataFrame({"gene_symbol":[f"G{i}" for i in range(1000)]},index=genes)
    path=tmp_path/"counts.h5ad"
    ad.AnnData(counts,var=var).write_h5ad(path)
    original=path.read_bytes()
    obs=pd.DataFrame({"source_row":np.arange(400),"source_cell_id":[f"cell{i}" for i in range(400)],
        "library_id":"study:capture1","library_resolution":"verified_capture",
        "study_id":"study","dataset":"study","donor_id":"",
        "donor_mapping_status":"unknown","diagnosis_original":"","diagnosis":"",
        "label_known":False,"cell_type_original":"unannotated","region":"brain","sex":"",
        "cell_equivalence_key":""})
    # Exercise nullable string metadata that AnnData0.9 cannot write directly.
    obs["donor_id"]=pd.Series([None]*400,dtype="string")
    cache={"study":({"path":str(path),"matrix_key":"X"},obs,var)}
    args=("study:capture1",[("study",np.arange(400))],cache,load_reference_maps(),tmp_path/"out",QCConfig())
    result=process_library(*args,scorer=lambda x,**kwargs:np.zeros(x.shape[0]))
    assert result["status"]=="passed" and result["kept_cells"]==399
    restored=ad.read_h5ad(tmp_path/"out/singlets.h5ad")
    assert restored.shape==(399,1000)
    assert (restored.X!=counts[1:]).nnz==0
    assert restored.obs.label_known.eq(False).all()
    assert restored.obs.qc_pass.all() and restored.obs.qc_doublet_score.eq(0).all()
    assert path.read_bytes()==original
    audit=pd.read_csv(tmp_path/"out/all_cell_qc.tsv.gz",sep="\t")
    assert len(audit)==400 and not bool(audit.iloc[0].qc_pass)
    def no_rescoring(*args,**kwargs):raise AssertionError("completed library was rescored")
    assert process_library(*args,scorer=no_rescoring)==result
    assert json.loads((tmp_path/"out/summary.json").read_text())["criteria"]["minimum_cells_per_library"]==300


def test_cell_dedup_requires_exact_counts_and_explicit_identity():
    matrix=sparse.csr_matrix([[1,2],[1,2],[1,2],[2,3]])
    obs=pd.DataFrame({"cell_equivalence_key":["capture|A","capture|A","",""],
        "dataset":["a","b","a","b"],"source_cell_id":["A","A","B","B"]})
    kept,meta,audit=deduplicate_exact_cells(matrix,obs)
    assert kept.shape[0]==3 and len(audit)==1
    assert meta.source_cell_id.tolist()==["A","B","B"]
    conflicting=matrix.copy();conflicting[1,0]=4
    with pytest.raises(ValueError,match="conflicting count versions"):
        deduplicate_exact_cells(conflicting,obs)
