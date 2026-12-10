#!/usr/bin/env python3
"""Independent saved-run validation of P1's restored frozen gene scaling."""
from pathlib import Path
import argparse
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/"Common/src"),str(ROOT/"GNN_pilot/P1/src")]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True)
    parser.add_argument("--prepared",required=True)
    parser.add_argument("--out")
    args=parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    os.environ["OMP_NUM_THREADS"]="2"
    os.environ["TF_NUM_INTRAOP_THREADS"]="2"
    os.environ["TF_NUM_INTEROP_THREADS"]="1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"]="2"
    import numpy as np
    import scanpy as sc
    from asd_ndd.gnn_benchmark.data import write_json,sha256_file,transform_common_count_row
    from asd_ndd.gnn_benchmark.scgae_scaling import fit_gene_scaling,scale_numpy
    from gnn_p1 import scgae_scaled
    run=Path(args.run);prepared=Path(args.prepared)
    raw_file=prepared/"x512.npy"
    raw_sha=sha256_file(raw_file)
    runtime=scgae_scaled.load_runtime(run,prepared,"cpu")
    stats=runtime.extra["scgae_global_zscore"]
    x=np.asarray(runtime.x)
    mean,std=fit_gene_scaling(x)
    scaled=scale_numpy(x,mean,std)
    expected=sc.pp.scale(x.copy(),zero_center=True,copy=True)
    error=float(np.max(np.abs(scaled.astype(np.float64)-np.asarray(expected,dtype=np.float64))))
    scanpy_passed=bool(np.allclose(scaled,expected,atol=1e-5,rtol=1e-5))
    fixture=np.array([[1.,2.,0.],[1.,3.,0.],[1.,4.,0.]],np.float32)
    fm,fs=fit_gene_scaling(fixture)
    fixture_scaled=scale_numpy(fixture,fm,fs)
    constant_passed=bool(np.array_equal(fs[[0,2]],np.ones(2)) and np.array_equal(fixture_scaled[:,[0,2]],np.zeros((3,2))))
    stored=np.load(run/"embedding.npy")
    replay=runtime.encode_all()
    replay_error=float(np.max(np.abs(replay-stored)))
    queries=[]
    for _,part in runtime.data["obs"].groupby("cell_type",sort=True):
        queries.extend(part.index.to_numpy()[:2].tolist())
    queries.append(int(runtime.contexts[-1]["indices"][0]))
    rows=[]
    for q in sorted(set(map(int,queries))):
        count=runtime.data["counts"].getrow(q)
        baseline=runtime.reencode(q,count,"library_fixed")
        no_op_error=float(np.max(np.abs(baseline-stored[q])))
        values=count.toarray().ravel().copy()
        eligible=runtime.gene_indices[values[runtime.gene_indices]>0]
        if not len(eligible):raise ValueError("Validation query lacks an expressed execution gene.")
        gene=int(eligible[np.argmax(values[eligible])])
        modified=values.copy();modified[gene]*=.5
        modified_z=runtime.reencode(q,modified,"library_fixed")
        transformed=transform_common_count_row(runtime.data,q,modified,"library_fixed",hvg=False)[runtime.gene_indices]
        block=int(runtime.context_of[q]);context=runtime.contexts[block]
        position=int(np.flatnonzero(context["indices"]==q)[0])
        actual=runtime._context_x(block,(q,transformed))[position]
        expected_changed=scale_numpy(transformed,mean,std)
        input_error=float(np.max(np.abs(actual-expected_changed)))
        rows.append({"query_index":q,"changed_gene_common_index":gene,"actual_count_change":float(modified[gene]-values[gene]),
                     "forced_noop_max_abs_error":no_op_error,"changed_scaled_input_max_abs_error":input_error,
                     "embedding_delta_norm":float(np.linalg.norm(modified_z-baseline)),
                     "changed_prediction_finite":bool(np.isfinite(modified_z).all()),
                     "passed":bool(np.allclose(baseline,stored[q],atol=2e-5,rtol=2e-4) and input_error==0 and np.isfinite(modified_z).all())})
    source=Path(scgae_scaled.__file__)
    result={"status":"passed" if scanpy_passed and constant_passed and replay_error<2e-5 and all(r["passed"] for r in rows) else "failed",
            "run":str(run),"dataset":runtime.data["manifest"]["dataset"],"preprocessing_backend":scgae_scaled.BACKEND,
            "scanpy_version":sc.__version__,"scanpy_scale_max_abs_error":error,"scanpy_scale_passed_at_1e_5":scanpy_passed,
            "statistics_match_checkpoint_exactly":bool(np.array_equal(mean,stats["mean"]) and np.array_equal(std,stats["std"])),
            "zero_std_fixture_passed":constant_passed,"full_cohort_replay_max_abs_error":replay_error,
            "changed_count_tests":rows,"prepared_x512_sha256_before":raw_sha,
            "prepared_x512_sha256_after":sha256_file(raw_file),"prepared_matrix_unchanged":raw_sha==sha256_file(raw_file),
            "independent_process_reload":True,"GPU_used":False,"training_updates_during_validation":0,
            "backend_module_sha256":sha256_file(source),"native_trainer_sha256":sha256_file(Path(scgae_scaled.native.__file__))}
    if not result["statistics_match_checkpoint_exactly"] or not result["prepared_matrix_unchanged"]:result["status"]="failed"
    write_json(args.out or run/"scaled_preprocessing_validation.json",result)
    print(json.dumps(result,indent=2),flush=True)
    if result["status"]!="passed":raise SystemExit(1)


if __name__=="__main__":main()
