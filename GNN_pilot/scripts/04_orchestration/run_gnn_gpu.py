#!/usr/bin/env python3
"""Run only our requested training with a small, monitored GPU memory budget."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import runpy
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--physical-gpu", required=True)
    parser.add_argument("--fraction", type=float, default=.05)
    parser.add_argument("--max-own-mib", type=int, default=2048)
    parser.add_argument("--cgc-checkpoint", action="store_true")
    parser.add_argument("script")
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.physical_gpu)
    sys.path[:0] = [str(ROOT / p) for p in ["Common/src", "GNN_pilot/P1/src", "GNN_pilot/P2/src"]]
    target_args = args.script_args
    if "--out" not in target_args:
        raise ValueError("A dedicated run output is required.")
    out = Path(target_args[target_args.index("--out") + 1])
    out.mkdir(parents=True, exist_ok=True)
    run_id = next((p for p in out.parts if p.startswith("run_")), "run_20261111")
    resource_file = ROOT / "Common/reports/gnn_execution_20261111" / run_id / "resources.json"
    resources = json.loads(resource_file.read_text()) if resource_file.exists() else {}
    pipeline2 = "P2" in Path(args.script).parts
    model = target_args[target_args.index("--model") + 1] if "--model" in target_args else None
    official_cgc_optimizer = not pipeline2 and "P1" in Path(args.script).parts and model == "cgc" and resources.get("cgc_native_optimizer_backend", False)
    if pipeline2 and model == "scgae" and resources.get("scgae_torch_backend"):
        args.script = str(ROOT / "GNN_pilot/P2/scripts/train_scgae_torch.py")
    elif official_cgc_optimizer:
        args.script = str(ROOT / "GNN_pilot/P1/scripts/train_cgc_native_optimizer.py")
    sidecar = out / "training_device.json"
    info = {"device": "cuda:0", "physical_gpu": str(args.physical_gpu), "pid": os.getpid(),
            "allocator_fraction": args.fraction, "own_memory_limit_mib": args.max_own_mib,
            "peak_own_memory_mib": 0, "activation_checkpointing": args.cgc_checkpoint,
            "recorded_by": "bounded_gpu_dispatcher", "status": "running"}
    stop = threading.Event()

    def save():
        temporary = sidecar.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(info, indent=2))
        temporary.replace(sidecar)

    def watch():
        while not stop.is_set():
            try:
                text = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                                "--format=csv,noheader,nounits"], text=True, timeout=4)
                for line in text.splitlines():
                    pid, memory = [v.strip() for v in line.split(",")]
                    if pid == str(os.getpid()):
                        used = int(memory)
                        info["peak_own_memory_mib"] = max(info["peak_own_memory_mib"], used)
                        if used > args.max_own_mib:
                            info["status"] = "own_gpu_memory_limit_exceeded"
                            save()
                            os._exit(72)
                save()
            except Exception as error:
                info["monitor_last_error"] = repr(error)
            stop.wait(1)

    save()
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        import torch
        torch.cuda.set_per_process_memory_fraction(args.fraction, device=0)
        torch.cuda.reset_peak_memory_stats(0)
        original_save = torch.save
        original_optimizer_load = torch.optim.Optimizer.load_state_dict
        pending_cuda_rng = None
        resume_file = out / "resume.pt"
        if resume_file.exists():
            resume = torch.load(resume_file, map_location="cpu", weights_only=False)
            pending_cuda_rng = resume.get("cuda_rng_state_all")
            info["cuda_rng_resume"] = "restored_after_optimizer_load" if pending_cuda_rng is not None else "unavailable_backend_transition_recorded"

        def save_with_cuda_rng(obj, target, *positional, **keywords):
            if isinstance(obj, dict) and "optimizer" in obj and "numpy_rng_state" in obj:
                obj = {**obj, "cuda_rng_state_all": torch.cuda.get_rng_state_all(),
                       "gpu_dispatcher_rng_extension": "v1"}
            return original_save(obj, target, *positional, **keywords)

        def optimizer_load_with_cuda_rng(optimizer, state_dict, *positional, **keywords):
            nonlocal pending_cuda_rng
            result = original_optimizer_load(optimizer, state_dict, *positional, **keywords)
            if pending_cuda_rng is not None:
                torch.cuda.set_rng_state_all([state.cpu() for state in pending_cuda_rng])
                pending_cuda_rng = None
            return result

        torch.save = save_with_cuda_rng
        torch.optim.Optimizer.load_state_dict = optimizer_load_with_cuda_rng
        info["cuda_rng_checkpoint_extension"] = "saved_in_resume_payload_without_rewriting_original_trainer_provenance"
        if args.cgc_checkpoint:
            from gnn_p2.cgc_checkpointing import install_cgc_checkpointing
            install_cgc_checkpointing()
        guard_proof = None
        if pipeline2 and resources.get("single_sync_gradient_guard") and (model != "scgae" or resources.get("scgae_torch_backend")):
            import gnn_p2.training as training
            from gnn_p2.gradient_guard import build_single_sync_train
            generated, guard_proof = build_single_sync_train(out / "generated_train.py")
            training.train = generated
            (out / "gradient_guard_backend.json").write_text(json.dumps(guard_proof, indent=2))
        backend_files = [Path(__file__)]
        if args.cgc_checkpoint:
            backend_files.append(ROOT / "GNN_pilot/P2/src/gnn_p2/cgc_checkpointing.py")
        if guard_proof is not None:
            backend_files.append(ROOT / "GNN_pilot/P2/src/gnn_p2/gradient_guard.py")
        if official_cgc_optimizer:
            backend_files.append(ROOT / "GNN_pilot/P1/src/gnn_p1/cgc_native_optimizer.py")
        backend_files.append(Path(args.script))
        (out / "execution_backend.json").write_text(json.dumps({"backend": "bounded_cuda",
            "activation_checkpointing": args.cgc_checkpoint,
            "single_sync_gradient_guard": guard_proof is not None,
            "official_cgc_optimizer_backend": "cgc_official_optimizer_v1" if official_cgc_optimizer else None,
            "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in backend_files},
            "core_training_and_runtime_unchanged": True, "allocator_fraction": args.fraction}, indent=2))
        sys.argv = [args.script, *target_args]
        runpy.run_path(args.script, run_name="__main__")
        torch.cuda.synchronize()
        info.update(status="training_returned", peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
    except BaseException as error:
        info.update(status="failed", error=repr(error))
        raise
    finally:
        stop.set()
        watcher.join(timeout=5)
        save()


if __name__ == "__main__":
    main()
