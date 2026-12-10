#!/usr/bin/env python3
"""CPU two-update preflight of the scaled port and its frozen raw-count API."""
from pathlib import Path
import argparse,builtins,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'Common/src'),str(ROOT/'GNN_pilot/P2/src')]
parser=argparse.ArgumentParser();parser.add_argument('--dataset',choices=['velmeshev','perez'],required=True);parser.add_argument('--out',required=True);args=parser.parse_args()
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='1',TF_CPP_MIN_LOG_LEVEL='2')
import numpy as np,torch,scanpy as sc
from asd_ndd.gnn_benchmark.execution import load_execution_data
from asd_ndd.gnn_benchmark.scgae_scaling import fit_gene_scaling,scale_numpy
from asd_ndd.gnn_benchmark.data import sha256_file,write_json
from gnn_p2 import training
from gnn_p2.gradient_guard import build_single_sync_train
from gnn_p2.scgae_torch_training import train,load_predictor,ScGAETorchRuntime
out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
prepared=ROOT/'Common/data/metadata/gnn_benchmark_v1'/args.dataset
data=load_execution_data(prepared);raw=np.asarray(data['x']);mean,std=fit_gene_scaling(raw)
expected=scale_numpy(raw,mean,std);scanpy=sc.pp.scale(raw,copy=True)
reference_error=float(np.max(np.abs(expected-scanpy)))
probe=ScGAETorchRuntime(data,{'scgae_scale':True},'cpu',native_initialization=False)
with torch.no_grad():torch_scaled=probe.scale_input(torch.tensor(raw.copy())).numpy()
assert np.array_equal(torch_scaled,expected)
zero_mean,zero_std=fit_gene_scaling(np.ones((4,2),dtype=np.float32)*3.5)
zero_std_ok=bool(np.array_equal(zero_std,np.ones(2)) and not scale_numpy(np.ones((4,2),dtype=np.float32)*3.5,zero_mean,zero_std).any())
function,proof=build_single_sync_train(out/'generated_train.py');training.train=function
write_json(out/'gradient_guard_backend.json',proof)
source_paths=[ROOT/'GNN_pilot/P2/src/gnn_p2'/name for name in ['training.py','runtime.py','scgae_torch_training.py']]
before={str(p):sha256_file(p) for p in source_paths}
metadata=train(prepared,'seed_20261105_fold_0' if args.dataset=='velmeshev' else 'pair_0',20261111,2,out,device='cpu',threads=2)
predictor=load_predictor(out,prepared,device='cpu')
saved=np.load(out/'embedding.npy');actual=predictor.encode_all()
stats_before=[predictor.encoder.scale_mean.clone(),predictor.encoder.scale_std.clone()]
queries=[0,int(data['contexts'][-1]['indices'][0]),len(saved)-1];noop=[]
for query in queries:
 value=predictor.reencode(query,data['counts'].getrow(query),'library_fixed',force=True)
 noop.append({'query_index':query,'max_abs_error':float(np.max(np.abs(value-saved[query])))})
query=0;changed=data['counts'].getrow(query).toarray().ravel().astype(np.float64)
execution_gene=int(np.argmax(raw[query]));common_gene=int(data['gene_indices'][execution_gene]);changed[common_gene]*=.5
modified=predictor.reencode(query,changed,'library_fixed',force=True)
stats_unchanged=torch.equal(stats_before[0],predictor.encoder.scale_mean) and torch.equal(stats_before[1],predictor.encoder.scale_std)
checkpoint=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=False)
checkpoint_stats_ok=torch.equal(checkpoint['encoder']['scale_mean'],predictor.encoder.scale_mean) and torch.equal(checkpoint['encoder']['scale_std'],predictor.encoder.scale_std)
report={'dataset':args.dataset,'backend':metadata['encoder_backend'],'preprocessing_backend':metadata['preprocessing_backend'],'updates':2,'cells':len(saved),'embedding_shape':list(saved.shape),'scanpy_version':sc.__version__,'official_scanpy_scale_max_abs_error':reference_error,'official_scanpy_scale_allclose':bool(np.allclose(expected,scanpy,atol=2e-5,rtol=2e-5)),'torch_vs_shared_numpy_scaling_bitwise_equal':np.array_equal(torch_scaled,expected),'zero_std_replacement_one_and_constant_output_zero':zero_std_ok,'saved_reload_fullcohort_max_abs_error':float(np.max(np.abs(actual-saved))),'forced_raw_count_noop':noop,'perturbation_output_finite':bool(np.isfinite(modified).all()),'perturbation_change_norm':float(np.linalg.norm(modified-saved[query])),'scaling_statistics_frozen_after_perturbation':bool(stats_unchanged),'checkpoint_scaling_buffers_exact':bool(checkpoint_stats_ok),'fit_scope':json.loads((out/'scaling.json').read_text())['fit_scope'],'core_sources_unchanged':all(sha256_file(Path(p))==h for p,h in before.items()),'stats_sidecar_sha_matches_manifest':sha256_file(out/'scaling_stats.npz')==metadata['scaling_stats_sha256'],'frozen_reencoding_validated':metadata['frozen_reencoding_validated']}
report['passed']=all([report['official_scanpy_scale_allclose'],report['torch_vs_shared_numpy_scaling_bitwise_equal'],zero_std_ok,report['saved_reload_fullcohort_max_abs_error']==0,all(q['max_abs_error']==0 for q in noop),report['perturbation_output_finite'],stats_unchanged,checkpoint_stats_ok,report['core_sources_unchanged'],report['stats_sidecar_sha_matches_manifest'],report['frozen_reencoding_validated']])
write_json(out/'scaled_backend_review.json',report);print(json.dumps(report,indent=2),flush=True)
assert report['passed']
