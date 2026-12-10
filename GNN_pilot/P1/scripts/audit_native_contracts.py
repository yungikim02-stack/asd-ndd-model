#!/usr/bin/env python3
"""Read-only source/fixture audit of P1 preprocessing, native loss and readout."""
from pathlib import Path
import ast
import json
import os
import random
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/"Common/src"),str(ROOT/"GNN_pilot/P1/src")]
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["OMP_NUM_THREADS"]="2"
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["MKL_NUM_THREADS"]="2"


def main():
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    import torch
    import torch.nn.functional as F
    from asd_ndd.gnn_benchmark.data import write_json,sha256_file
    from gnn_p1.training import load_runtime,_scnet_loss
    torch.set_num_threads(2)
    source=ROOT/"GNN_pilot/assets/source"
    out=ROOT/"Common/provenance/p1_native_contract_audit_20261111"
    out.mkdir(parents=True,exist_ok=True)
    # Execute the exact original CellLoss methods without its training framework.
    p=source/"CGCompass/src/losses/cell_loss.py"
    cls=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.ClassDef) and n.name=="ScLoss")
    methods=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in {"loss","masked_mse_loss_sum"}]
    tree=ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name="OriginalCriterion",bases=[],keywords=[],body=methods,decorator_list=[])],type_ignores=[]))
    ns={"torch":torch,"F":F}
    exec(compile(tree,str(p),"exec"),ns)
    criterion=ns["OriginalCriterion"]()
    criterion.criterion=criterion.masked_mse_loss_sum
    criterion.criterion_mvc=F.mse_loss
    criterion.criterion_dab=torch.nn.CrossEntropyLoss(reduction="sum")
    torch.manual_seed(20261111)
    truth=torch.randint(0,51,(8,129)).float();truth[:,0]=0
    mask=torch.rand_like(truth)<.4;mask[:,0]=False
    outputs={"mlm_output":torch.randn_like(truth,requires_grad=True),"mvc_output":torch.randn_like(truth,requires_grad=True),
             "loss_ecs":torch.tensor(.4,requires_grad=True),"dab_output":torch.randn(8,3,requires_grad=True),"mask_position":mask}
    labels=torch.tensor([0,1,2,0,1,2,0,1])
    batch={"values":truth.clone(),"truth":truth,"batch_id":labels,"celltype":torch.zeros(8,dtype=torch.long)}
    fake=SimpleNamespace(do_mvg=True,do_mvc=True,do_ecs=True,do_dab=True,do_cls=False,explicit_zero_prob=False,dab_weight=1.,dtype=torch.float32)
    exact,sample,_=criterion.loss(outputs,batch,fake)
    exact=exact/sample
    implemented=F.mse_loss(outputs["mlm_output"][mask],truth[mask])+F.mse_loss(outputs["mvc_output"],truth)+10*outputs["loss_ecs"]+F.cross_entropy(outputs["dab_output"],labels)
    tensors=[outputs[k] for k in ["mlm_output","mvc_output","loss_ecs","dab_output"]]
    ga=torch.autograd.grad(exact,tensors,retain_graph=True)
    gb=torch.autograd.grad(implemented,tensors)
    loss_fixture={"native_per_sample_loss":float(exact),"implemented_loss":float(implemented),
                  "absolute_error":float(abs(exact-implemented)),"relative_error":float(abs(exact-implemented)/exact.abs()),
                  "gradient_max_abs_error":max(float((a-b).abs().max()) for a,b in zip(ga,gb)),
                  "passed":bool(torch.allclose(exact,implemented,atol=1e-4,rtol=1e-6) and all(torch.allclose(a,b,atol=1e-7,rtol=1e-6) for a,b in zip(ga,gb)))}
    # Native scGNN numpy.matrix compatibility behavior is measured, not assumed.
    p=source/"scGNN2/util.py"
    funcs=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {"graph_celltype_regu_handler","normalize_cell_cell_matrix","generateCelltypeRegu"}]
    ns={"np":np,"sp":sp};exec(compile(ast.Module(body=funcs,type_ignores=[]),str(p),"exec"),ns)
    adjacency=sp.csr_matrix(np.array([[1,1,0,0],[1,1,1,0],[0,1,1,1],[0,0,1,1]],np.float32))
    ng,nc=ns["graph_celltype_regu_handler"](adjacency,np.array([0,0,1,1]))
    intended=(sp.diags(1/np.asarray(adjacency.sum(1)).ravel())@adjacency).toarray()
    reg_fixture={"source_graph_output_type":type(ng).__name__,"source_graph_matrix":np.asarray(ng).tolist(),
                 "current_graph_matrix":intended.tolist(),"source_graph_row_sums":np.asarray(ng).sum(1).tolist(),
                 "current_graph_row_sums":intended.sum(1).tolist(),"max_abs_difference":float(np.max(np.abs(np.asarray(ng)-intended))),
                 "celltype_regularizer_matches":bool(np.array_equal(nc,np.array([[.5,.5,0,0],[.5,.5,0,0],[0,0,.5,.5],[0,0,.5,.5]]))),
                 "cause":"official csr_matrix.todense yields numpy.matrix; avg_mtx*x dispatches matrix multiplication rather than elementwise normalization",
                 "scope":"upstream requirements networkx2.4/scipy sparse matrix path; ndarray/sparse-array semantics may differ"}
    # Compare native scNET's full source loss with the implemented finite variant
    # on a saved model and identical context/input/negative-sampling RNG.
    run=ROOT/"GNN_pilot/P1/results/benchmarks/p1_native_loss_v1/run_20261111/velmeshev/scnet/all_splits/seed_20261111"
    runtime=load_runtime(run,device="cpu");runtime.eval();model=runtime.objects["model"]
    x=runtime._tensor(runtime._context_x(0))
    x=(x-runtime._tensor(runtime.extra["context_means"][0]))/runtime._tensor(runtime.extra["context_stds"][0])
    rng=lambda:(random.seed(20261111),np.random.seed(20261111),torch.manual_seed(20261111))
    with torch.no_grad():
        rng();ours,parts=_scnet_loss(runtime,0)
        rng();original,row,col=model.calculate_loss(x.T,runtime.torch_edges[0],runtime.ppi_edge,pd.Series(np.ones(len(runtime.genes),bool)))
    loss_scnet={"native_loss":float(original),"implemented_loss":float(ours),"native_finite":bool(torch.isfinite(original)),
                "implemented_finite":bool(torch.isfinite(ours)),"native_ppi":float(row),"native_expression":float(col),"implemented_components":parts,
                "absolute_error":float(abs(original-ours)) if bool(torch.isfinite(original)) else None,
                "already_declared_difference":"epsilon-stable Pearson regularizer handles zero-variance rows"}
    sources=[source/"scNET/scNET/main.py",source/"scNET/scNET/MultyGraphModel.py",source/"scGNN2/preprocess.py",source/"scGNN2/auto_encoders/train.py",source/"scGNN2/auto_encoders/feature_AE.py",source/"scGNN2/auto_encoders/cluster_AE.py",source/"scGNN2/util.py",source/"CGCompass/exps/cellClus.sh",source/"CGCompass/src/losses/cell_loss.py",ROOT/"GNN_pilot/P1/src/gnn_p1/training.py"]
    result={"audit_type":"read-only; no model optimization or retraining","source_files_modified":False,"GPU_used":False,
            "cgc_native_loss_fixture":loss_fixture,"scgnn_regularizer_fixture":reg_fixture,"scnet_native_loss_fixture":loss_scnet,
            "source_sha256":{str(p.relative_to(ROOT)):sha256_file(p) for p in sources}}
    write_json(out/"numerical_fixtures.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":main()
