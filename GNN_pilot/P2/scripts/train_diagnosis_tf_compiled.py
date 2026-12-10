#!/usr/bin/env python3
"""Run unchanged P2 scGAE training with only its encoder call graph-compiled.

The training module, optimizer, diagnosis loss, donor sampler, checkpoint format,
and frozen-input replay remain unchanged. This wrapper records its own execution
backend provenance and prevents accidentally relabelling an eager run/resume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(PROJECT / "Common/src"), str(PROJECT / "GNN_pilot/P2/src")]
BACKEND = "tensorflow_function_encoder_only_v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def install_encoder_compilation():
    import tensorflow as tf
    from gnn_p2.runtime import TensorFlowEncoder

    original = TensorFlowEncoder.__call__
    if getattr(original, "_gnn_encoder_compilation_wrapper", False):
        return original._original_encoder_call

    def compiled_call(self, x, training=False):
        function = getattr(self, "_gnn_compiled_encoder_call", None)
        if function is None:
            # self is a plain runtime object; the keras encoder/checkpoint object
            # is not replaced or reconstructed by this call-site optimization.
            function = tf.function(
                lambda value, training=False: original(self, value, training=training),
                autograph=False, reduce_retracing=True,
            )
            self._gnn_compiled_encoder_call = function
        return function(x, training=bool(training))

    compiled_call._gnn_encoder_compilation_wrapper = True
    compiled_call._original_encoder_call = original
    TensorFlowEncoder.__call__ = compiled_call
    return original


def validate_and_benchmark(prepared, split_id, seed, config, original, repeats=3):
    """Same weights, same train bags, dropout-off loss and parameter gradients.

    Timing includes forward and backward with dropout enabled, but no optimizer
    update. A graph's random masks need not be bitwise equal to eager masks.
    """
    import numpy as np
    import tensorflow as tf
    from asd_ndd.gnn_benchmark.execution import load_execution_data
    from asd_ndd.gnn_benchmark.encoders import configuration
    from gnn_p2.runtime import TensorFlowEncoder
    from gnn_p2.training import split_sampler, tf_common_loss

    tf.keras.utils.set_random_seed(seed)
    data = load_execution_data(prepared)
    c = configuration(config)
    _, _, _, y, _, _, sample = split_sampler(data, split_id, seed, int(c.get("loss_bag_size", 8)))
    bags = sample()
    encoder = TensorFlowEncoder(data, c)
    head = tf.keras.layers.Dense(1)
    head(tf.zeros((1, encoder.output_dim)))
    variables = encoder.encoder.trainable_variables + head.trainable_variables
    x = tf.constant(np.asarray(data["x"]), dtype=tf.float32)

    def objective(compiled, training=False):
        with tf.GradientTape() as tape:
            z = encoder(x, training=training) if compiled else original(encoder, x, training=training)
            # Keep the core trainer's donor means and its exact eager head/loss.
            bank = tf.stack([tf.stack([tf.reduce_mean(tf.gather(z, ids), axis=0) for ids in row]) for row in bags])
            scores = tf.squeeze(head(bank), axis=-1)
            parts = tf_common_loss(tf, scores, y)
        gradients = tape.gradient(parts[0], variables)
        return parts, gradients

    start = time.monotonic()
    eager_parts, eager_gradients = objective(False, False)
    eager_initial = time.monotonic() - start
    start = time.monotonic()
    compiled_parts, compiled_gradients = objective(True, False)
    trace = time.monotonic() - start
    per_variable = []
    for variable, eager, compiled in zip(variables, eager_gradients, compiled_gradients):
        if eager is None or compiled is None:
            good = eager is None and compiled is None
            error = None
        else:
            a, b = tf.convert_to_tensor(eager).numpy(), tf.convert_to_tensor(compiled).numpy()
            error = float(np.max(np.abs(a - b)))
            good = bool(np.allclose(a, b, atol=1e-5, rtol=1e-4))
        per_variable.append({"variable": variable.name, "max_abs_error": error, "passed": good})
    a = np.array([float(v) for v in eager_parts])
    b = np.array([float(v) for v in compiled_parts])
    objective_match = bool(np.allclose(a, b, atol=1e-6, rtol=1e-5))
    passed = objective_match and all(v["passed"] for v in per_variable)
    if not passed:
        raise AssertionError(f"Encoder-only compilation changed evaluation loss/gradients: {a}, {b}, {per_variable}")
    # Warm the separate training=True trace before measuring steady-state cost.
    objective(True, True)
    timing = []
    for compiled in [False, True, False, True]:
        start = time.monotonic()
        for _ in range(repeats):
            parts, gradients = objective(compiled, True)
            # Materialize gradients so timings cannot end before CPU work finishes.
            _ = sum(float(tf.reduce_sum(tf.abs(g))) for g in gradients if g is not None)
        timing.append({"mode": "compiled_encoder" if compiled else "eager_encoder",
                       "forward_backward_seconds_per_call": (time.monotonic() - start) / repeats})
    eager_seconds = np.mean([t["forward_backward_seconds_per_call"] for t in timing if t["mode"] == "eager_encoder"])
    compiled_seconds = np.mean([t["forward_backward_seconds_per_call"] for t in timing if t["mode"] == "compiled_encoder"])
    return {
        "status": "passed", "backend": BACKEND, "dataset": data["manifest"]["dataset"],
        "split_id": split_id, "seed": seed, "cells": len(data["obs"]),
        "dropout_off_eager_loss_components": a.tolist(),
        "dropout_off_compiled_encoder_loss_components": b.tolist(),
        "loss_equivalent": objective_match, "parameter_gradients": per_variable,
        "max_abs_gradient_error": max([r["max_abs_error"] for r in per_variable if r["max_abs_error"] is not None], default=0),
        "eager_first_seconds": eager_initial, "evaluation_trace_seconds": trace,
        "timings": timing, "estimated_backbone_speedup": float(eager_seconds / compiled_seconds),
        "benchmark_optimizer_updates": 0,
        "scope": "Same weights/bags/diagnosis loss. Only encoder __call__ is compiled; head, loss, optimizer and training loop are eager.",
        "stochastic_scope": "Dropout semantics retained, but eager and compiled executions need not use bitwise identical random-mask sequences.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--model", choices=["scgae"], default="scgae")
    parser.add_argument("--split-id", required=True)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--updates", type=int, default=3000)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--config")
    parser.add_argument("--validate", action="store_true", help="Compare loss/gradients and benchmark before training.")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--benchmark-repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    os.environ["TF_NUM_INTRAOP_THREADS"] = str(args.threads)
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    import tensorflow as tf
    from asd_ndd.gnn_benchmark.data import write_json
    from gnn_p2 import training
    import gnn_p2.runtime as runtime_module
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    config = {}
    if args.config:
        import yaml
        config = yaml.safe_load(Path(args.config).read_text())
        config = config.get("model_config", config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    backend_path = out / "execution_backend.json"
    identity = {
        "backend": BACKEND, "wrapper_sha256": sha(Path(__file__)),
        "trainer_sha256": sha(Path(training.__file__)),
        "runtime_sha256": sha(Path(runtime_module.__file__)),
        "tensorflow_version": tf.__version__, "tf_function": {"autograph": False, "reduce_retracing": True},
        "model": args.model, "prepared": str(Path(args.prepared).resolve()),
        "split_id": args.split_id, "seed": args.seed, "requested_updates": args.updates,
        "device": args.device, "threads": args.threads, "config": config,
    }
    if backend_path.exists():
        previous = json.loads(backend_path.read_text())
        for key, value in identity.items():
            if previous.get(key) != value:
                raise ValueError(f"Execution backend/resume identity changed at {key}; preserve the old run and choose a new output directory.")
    elif (out / "manifest.json").exists() or (out / "resume.json").exists():
        raise ValueError("Existing P2 artifacts have no matching encoder-compilation provenance; choose a new output directory.")
    original = install_encoder_compilation()
    provenance = {**identity, "status": "starting", "core_sources_modified": False,
        "compiled_scope": "TensorFlowEncoder.__call__ only; existing train() called without changing its file or runtime.py",
        "checkpoint_format_changed": False, "created_at_unix": time.time(),
        "training_rng_note": "tf.function changes random-op execution order; bitwise eager/dropout or resumed trajectory identity is not claimed."}
    write_json(backend_path, provenance)
    try:
        if args.validate or args.validate_only:
            validation = validate_and_benchmark(args.prepared, args.split_id, args.seed, config, original, args.benchmark_repeats)
            write_json(out / "tf_encoder_compilation_validation.json", validation)
            print(json.dumps(validation, ensure_ascii=False), flush=True)
        if args.validate_only:
            provenance.update(status="validation_complete")
            write_json(backend_path, provenance)
            return
        result = training.train(args.prepared, args.model, args.split_id, args.seed,
                                args.updates, args.out, args.device, args.threads, config)
        if sha(Path(training.__file__)) != identity["trainer_sha256"] or sha(Path(runtime_module.__file__)) != identity["runtime_sha256"]:
            raise RuntimeError("A core source changed during this wrapper run; investigate the concurrent modification.")
        predictor = training.load_predictor(out, args.prepared)
        replay = runtime_module.validate_frozen_predictor(predictor)
        write_json(out / "tf_compiled_checkpoint_reload_validation.json", replay)
        if not replay["passed"]:
            raise ValueError("Compiled encoder checkpoint does not reproduce original-count frozen input paths.")
        provenance.update(status="completed", completed_updates=result["completed_updates"],
                          finished_at_unix=time.time(), reload_validation_passed=True)
        write_json(backend_path, provenance)
        print(json.dumps({key: result[key] for key in ["status", "model", "dataset", "split_id", "completed_updates", "elapsed_seconds"]}), flush=True)
    except Exception as error:
        write_json(backend_path, {**provenance, "status": "failed", "error": repr(error),
                                 "traceback": traceback.format_exc(), "failed_at_unix": time.time()})
        raise


if __name__ == "__main__":
    main()
