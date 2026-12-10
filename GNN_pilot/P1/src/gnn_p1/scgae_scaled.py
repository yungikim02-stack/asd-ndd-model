"""P1 scGAE native loss with the official gene-scaling preprocessing restored.

The shared prepared logCP10K matrix and original trainer/factory stay unchanged.
This separate backend applies frozen full-cohort, label-free gene z-scores at
the NativeRuntime context boundary, including every changed-count replay.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import numpy as np

from asd_ndd.gnn_benchmark.data import write_json,sha256_file
from asd_ndd.gnn_benchmark import scgae_scaling
from . import training as native

BACKEND="scgae_global_zscore_v1"
_BASE_RUNTIME=native.NativeRuntime
_ACTIVE_OUT=None


def _array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _source_hashes():
    return {"backend_module_sha256":sha256_file(Path(__file__)),
            "scaler_helper_sha256":sha256_file(Path(scgae_scaling.__file__)),
            "native_trainer_sha256":sha256_file(Path(native.__file__))}


def fit_statistics(x):
    """Scanpy scale's zero-centering and unbiased per-gene variance."""
    x=np.asarray(x)
    mean,std=scgae_scaling.fit_gene_scaling(x)
    zero=np.all(x==x[0],axis=0)
    return mean,std,zero


def frozen_scale(x,mean,std):
    # Match scanpy.pp.scale's two inplace operations on the float32 source.
    return scgae_scaling.scale_numpy(x,mean,std)


class ScaledNativeRuntime(_BASE_RUNTIME):
    def __init__(self,prepared,model,seed,device="cpu",config=None):
        if model!="scgae":raise ValueError("This backend is only defined for P1 scGAE.")
        super().__init__(prepared,model,seed,device,config)
        mean,std,zero=fit_statistics(self.x)
        self.extra["preprocessing_backend"]=BACKEND
        self.extra["scgae_global_zscore"]={"mean":mean,"std":std,"zero_std_mask":zero,
            "ddof":1,"zero_std_replacement":1.,"fit_cells":len(self.x),
            "fit_scope":"full_primary_cohort_label_free_transductive",
            "execution_gene_indices":self.gene_indices.copy(),
            "raw_matrix_dtype":str(self.x.dtype),"raw_matrix_sha256":_array_hash(self.x),
            "mean_sha256":_array_hash(mean),"std_sha256":_array_hash(std),
            **_source_hashes()}
        if _ACTIVE_OUT is not None:
            out=Path(_ACTIVE_OUT);out.mkdir(parents=True,exist_ok=True)
            np.savez(out/"preprocessing_stats.npz",mean=mean,std=std,zero_std_mask=zero,
                     execution_gene_indices=self.gene_indices)
            write_json(out/"preprocessing_backend.json",self.preprocessing_info())

    def preprocessing_info(self):
        stats=self.extra["scgae_global_zscore"]
        return {"preprocessing_backend":BACKEND,"gene_transform":"frozen global gene z-score after shared logCP10K",
                "fit_scope":stats["fit_scope"],"fit_cells":stats["fit_cells"],"genes":len(stats["mean"]),
                "ddof":1,"zero_std_replacement":1.,"zero_std_genes":int(stats["zero_std_mask"].sum()),
                "mean_sha256":stats["mean_sha256"],"std_sha256":stats["std_sha256"],
                "raw_matrix_sha256":stats["raw_matrix_sha256"],
                "original_prepared_matrix_modified":False,"diagnosis_used_in_scaler":False,
                "changed_count_reencoding":"raw count -> original normalization -> execution genes -> same frozen mean/std",
                "reason":"restore official normalize(scale=True) gene centering/scaling; preprocessing contract correction",
                "native_loss_optimizer_stage_budget_changed":False,
                "backend_module_sha256":stats["backend_module_sha256"],
                "scaler_helper_sha256":stats["scaler_helper_sha256"],
                "native_trainer_sha256":stats["native_trainer_sha256"]}

    def _context_x(self,block,changed=None):
        raw=super()._context_x(block,changed)
        stats=self.extra["scgae_global_zscore"]
        return frozen_scale(raw,stats["mean"],stats["std"])


@contextmanager
def _dispatch(out=None):
    """Process-local class dispatch; the original module file is never edited."""
    global _ACTIVE_OUT
    previous=native.NativeRuntime
    previous_out=_ACTIVE_OUT
    native.NativeRuntime=ScaledNativeRuntime
    _ACTIVE_OUT=out
    try:yield
    finally:
        native.NativeRuntime=previous
        _ACTIVE_OUT=previous_out


def run(prepared,model,seed,updates,out,device="cpu",threads=4):
    if model!="scgae":raise ValueError("Only model=scgae uses this backend.")
    if device!="cpu":raise ValueError("P1 native TensorFlow scGAE is currently validated for CPU execution only.")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    marker=out/"preprocessing_backend.json"
    if any((out/name).exists() for name in ["manifest.json","checkpoint.pt","embedding.npy"]):
        if not marker.exists() or json.loads(marker.read_text()).get("preprocessing_backend")!=BACKEND:
            raise ValueError("Existing run is from another preprocessing backend; archive it and use a separate output.")
        prior=json.loads(marker.read_text())
        if prior.get("backend_module_sha256")!=sha256_file(Path(__file__)):
            raise ValueError("Backend source changed after this run; preserve it and choose a new output.")
    with _dispatch(out):
        path=native.run(prepared,model,seed,updates,out,device,threads)
    info=json.loads(marker.read_text())
    manifest=json.loads((out/"manifest.json").read_text())
    manifest.update(preprocessing_backend=BACKEND,preprocessing=info,
                    preprocessing_backend_source_sha256=info["backend_module_sha256"])
    write_json(out/"manifest.json",manifest)
    status=json.loads((out/"status.json").read_text())
    write_json(out/"status.json",{**status,"preprocessing_backend":BACKEND})
    return path


def load_runtime(run_dir,prepared_dir=None,device="cpu"):
    import torch
    run=Path(run_dir)
    state=torch.load(run/"checkpoint.pt",map_location="cpu",weights_only=False)
    extra=state.get("extra",{})
    if extra.get("preprocessing_backend")!=BACKEND or "scgae_global_zscore" not in extra:
        raise ValueError("This checkpoint lacks the frozen scGAE z-score preprocessing contract.")
    stats=extra["scgae_global_zscore"]
    if stats.get("backend_module_sha256")!=sha256_file(Path(__file__)):
        raise ValueError("Frozen scGAE backend source differs from checkpoint provenance.")
    if stats.get("scaler_helper_sha256")!=sha256_file(Path(scgae_scaling.__file__)):
        raise ValueError("Frozen gene-scaling helper differs from checkpoint provenance.")
    with _dispatch():
        runtime=native.load_runtime(run,prepared_dir,device)
    frozen=runtime.extra["scgae_global_zscore"]
    if not np.array_equal(frozen["execution_gene_indices"],runtime.gene_indices):
        raise ValueError("Frozen scaling statistics have a different gene order.")
    if _array_hash(frozen["mean"])!=frozen["mean_sha256"] or _array_hash(frozen["std"])!=frozen["std_sha256"]:
        raise ValueError("Frozen gene-scaling statistics are corrupted.")
    if _array_hash(runtime.x)!=frozen["raw_matrix_sha256"]:
        raise ValueError("Prepared raw log expression changed after scaler fitting.")
    return runtime


def load_predictor(run_dir,prepared_dir=None):
    return load_runtime(run_dir,prepared_dir,"cpu").reencode
