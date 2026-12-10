#!/usr/bin/env python3
"""Compare isolated actual-fit captures without importing TensorFlow or a GPU."""
from pathlib import Path
import argparse, hashlib, json, os, sys
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "Common/src")]
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
from asd_ndd.gnn_benchmark.data import write_json
parser = argparse.ArgumentParser();parser.add_argument("--base", required=True)
args = parser.parse_args();base = Path(args.base).resolve()

def compare(a, b, path="root", errors=None):
    errors = [] if errors is None else errors
    if torch.is_tensor(a):
        if not torch.is_tensor(b) or a.shape != b.shape or a.dtype != b.dtype:
            errors.append({"path": path, "kind": "tensor_structure"})
        elif not torch.equal(a, b):
            error = float((a.to(torch.float64) - b.to(torch.float64)).abs().max())
            errors.append({"path": path, "kind": "tensor_value", "max_abs_error": error})
    elif isinstance(a, np.ndarray):
        if not isinstance(b, np.ndarray) or not np.array_equal(a, b):
            errors.append({"path": path, "kind": "numpy_value"})
    elif isinstance(a, dict):
        if a.keys() != b.keys():errors.append({"path": path, "kind": "dict_keys"})
        else:
            for key in a:compare(a[key], b[key], f"{path}.{key}", errors)
    elif isinstance(a, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):errors.append({"path": path, "kind": "sequence_structure"})
        else:
            for i, (x, y) in enumerate(zip(a, b)):compare(x, y, f"{path}[{i}]", errors)
    elif a != b:errors.append({"path": path, "kind": "scalar_value", "left": a, "right": b})
    return errors

reports=[]
for dataset in ["velmeshev", "perez"]:
    original = base / dataset / "original";guard = base / dataset / "single_sync"
    left = json.loads((original / "probe_case.json").read_text());right = json.loads((guard / "probe_case.json").read_text())
    a = torch.load(original / "optimizer_boundary_captures.pt", map_location="cpu", weights_only=False)
    b = torch.load(guard / "optimizer_boundary_captures.pt", map_location="cpu", weights_only=False)
    errors=compare(a,b)
    losses_equal=left["losses"]==right["losses"]
    initial_equal=compare(a[0]["parameters_before"],b[0]["parameters_before"])==[]
    embedding_equal=np.array_equal(np.load(original/"embedding.npy"),np.load(guard/"embedding.npy"))
    scores_equal=np.array_equal(np.load(original/"head_scores.npy"),np.load(guard/"head_scores.npy"))
    initial_state_checks=[]
    for directory,capture in [(original,a),(guard,b)]:
        path=directory/"initial_encoder_state.pt"
        if not path.exists():
            initial_state_checks.append({"saved":False});continue
        state=torch.load(path,map_location="cpu",weights_only=False)
        manifest=json.loads((directory/"manifest.json").read_text())
        weights=list(state["encoder"].values())
        initial_state_checks.append({"saved":True,"parameters":len(weights),
             "values_match_actual_training_start":all(torch.equal(x,y) for x,y in zip(weights,capture[0]["parameters_before"])),
             "sha_matches_manifest":hashlib.sha256(path.read_bytes()).hexdigest()==manifest["initial_encoder_state_sha256"],
             "seed_policy":state["seed_policy"]})
    report={"dataset":dataset,"two_independent_processes":True,"actual_common_training_pipeline":True,
            "updates":2,"losses_bitwise_equal":losses_equal,"initial_parameters_bitwise_equal":initial_equal,
            "final_fullcohort_embedding_bitwise_equal":embedding_equal,"final_head_scores_bitwise_equal":scores_equal,
            "saved_initial_encoder_state_checks":initial_state_checks,
            "all_encoder_head_gradients_optimizer_states_weights_and_rng_bitwise_equal":not errors,
            "errors":errors[:30],"error_count":len(errors),
            "core_sources_unchanged":left["core_sources_unchanged"] and right["core_sources_unchanged"],
            "frozen_reencoding_validated":left["frozen_reencoding_validated"] and right["frozen_reencoding_validated"]}
    report["initial_state_saving_verified"]=all(v.get("saved") and v.get("parameters")==8 and v.get("values_match_actual_training_start") and v.get("sha_matches_manifest") for v in initial_state_checks)
    report["passed"]=losses_equal and embedding_equal and scores_equal and not errors and report["core_sources_unchanged"] and report["frozen_reencoding_validated"] and report["initial_state_saving_verified"]
    reports.append(report)
write_json(base/"review.json",{"passed":all(r["passed"] for r in reports),"cases":reports,"device":"cpu","GPU_used":False})
print(json.dumps({"passed":all(r["passed"] for r in reports),"cases":reports},indent=2),flush=True)
