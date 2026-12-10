"""Synthetic proof that early E1 caches are reused by the frozen comparison."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_text_encoder_controls_embeddings as controls
import compare_text_encoder_embeddings as geometry
import precompute_text_control_E1_umaps as helper


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def pending_design(tmp_path, monkeypatch):
    root = tmp_path / "v0"
    runs = root / "results" / controls.STUDY
    prepared = root / "results/prepared_20261126"
    prepared.mkdir(parents=True)
    save(prepared / "preparation_manifest.json", {"cells": 64, "cell_order_sha256": "synthetic"})
    panel = pd.DataFrame({"master_row": np.arange(64),
        "donor_id": [f"person-{i // 2}" for i in range(64)],
        "cell_id": [f"cell-{i}" for i in range(64)],
        "broad_cell_type": ["Ast" if i % 3 else "Exc" for i in range(64)],
        "class_label": ["Case" if (i // 2) % 2 else "Control" for i in range(64)],
        "model_split": ["train"] * 32 + ["test"] * 32,
        "is_query": np.arange(64) % 8 == 0})
    panel.drop(columns="is_query").to_csv(prepared / "metadata.tsv.gz", sep="\t", index=False)
    panel_path = root / "results/additional_validation_20261130/representation/sampled_cell_panel.tsv.gz"
    panel_path.parent.mkdir(parents=True)
    panel.to_csv(panel_path, sep="\t", index=False)
    rng = np.random.default_rng(29)
    records = {}
    for arm in controls.ARMS:
        folder = runs / arm
        folder.mkdir(parents=True)
        values = rng.normal(size=(64, 4)).astype(np.float32)
        if arm == "no_text_constant":
            values.fill(1)
        np.save(folder / "readouts.npy", values)
        records[arm] = {"readouts.npy": geometry.stat_identity(folder / "readouts.npy")}
    marker = runs / "readouts_manifest.json"
    save(marker, {"complete": True, "cells": 64, "all_cells_encoded": True,
                  "variants": list(controls.ARMS), "output_files": records})
    actual_loader = geometry.load_panel
    monkeypatch.setattr(geometry, "load_panel", lambda path: actual_loader(path, expected_cells=64, expected_queries=8))
    actual_umap = geometry.umap_coordinates
    calls = []

    def tiny_umap(vectors, seed):
        calls.append(vectors.copy())
        if np.all(vectors == vectors[0]):
            return actual_umap(vectors, seed)  # Constant skip never imports UMAP.
        return vectors[:, :2].copy(), np.full(len(vectors), "fitted", dtype=object), {
            "status": "fitted", "seed": seed, "fitted_cells": len(vectors), "test_fixture": True}

    monkeypatch.setattr(geometry, "umap_coordinates", tiny_umap)
    return SimpleNamespace(root=root, runs=runs, panel=panel_path, marker=marker,
                           output=runs / "comparison", calls=calls)


def test_early_precompute_never_asserts_overall_or_training_completion(pending_design):
    run = pending_design
    manifest = helper.precompute(run.root, progress=lambda *a, **kw: None)
    assert manifest["complete"] and manifest["overall_geometry_complete"] is False
    assert manifest["training_completion_asserted"] is False
    assert len(manifest["artifacts"]) == len(run.calls) == 5
    assert manifest["artifacts"]["no_text_constant"]["umap"]["status"] == "constant_nonzero_representation"
    assert not (run.runs / "training_manifest.json").exists()
    assert not (run.output / "geometry_manifest.json").exists()
    status = json.loads((run.output / "precompute_E1_status.json").read_text())
    assert status["stage"] == "complete" and status["overall_geometry_complete"] is False
    helper.precompute(run.root, progress=lambda *a, **kw: None)
    assert len(run.calls) == 5  # Second helper invocation reuses all five UMAPs.


def test_frozen_final_comparison_reuses_exact_early_alignment_samples_and_umaps(pending_design, monkeypatch):
    run = pending_design
    early = helper.precompute(run.root, progress=lambda *a, **kw: None)
    early_bytes = {path: path.read_bytes() for path in run.output.glob("*_E1_*") if path.suffix in (".npy", ".npz", ".json")}
    rng = np.random.default_rng(41)
    for arm in controls.ARMS:
        for seed in controls.EXPECTED_SEEDS:
            folder = run.runs / arm / f"seed_{seed}"
            save(folder / "run_manifest.json", {"complete": True, "seed": seed,
                "updates_completed": 2580, "all_master_cells_in_readout": 64})
            if seed == controls.EXPECTED_SEEDS[0]:
                np.save(folder / "cell_embeddings.npy", rng.normal(size=(64, 4)).astype(np.float32))
    save(run.runs / "training_manifest.json", {"complete": True, "runs_completed": 15,
        "arms": list(controls.ARMS), "seeds": list(controls.EXPECTED_SEEDS)})
    sampled = []
    actual_sample = geometry.sample_array

    def require_E2_only(path, *args, **kwargs):
        assert Path(path).name == "cell_embeddings.npy", "E1 must reuse the exact existing sample cache"
        sampled.append(str(path))
        return actual_sample(path, *args, **kwargs)

    monkeypatch.setattr(geometry, "sample_array", require_E2_only)
    monkeypatch.setattr(geometry, "validate_panel_alignment", lambda *a, **kw: pytest.fail("alignment should be reused"))
    monkeypatch.setattr(geometry, "plot_knn", lambda *a, **kw: [])
    monkeypatch.setattr(geometry, "plot_umaps", lambda *a, **kw: [])
    run.calls.clear()
    final = controls.compare_controls(run.root, progress=lambda *a, **kw: None)
    assert final["complete"] and len(sampled) == len(run.calls) == 5
    assert final["implementation_sha256"] == early["shared_geometry_implementation_sha256"]
    for path, original in early_bytes.items():
        assert path.read_bytes() == original
    for arm in controls.ARMS:
        assert final["umap"][f"{arm}_E1"] == early["artifacts"][arm]["umap"]


def test_watch_waits_for_readout_completion_without_requiring_training(pending_design, monkeypatch):
    run = pending_design
    completed = json.loads(run.marker.read_text())
    save(run.marker, dict(completed, complete=False))
    sleeps, stages = [], []

    def finish_readouts(seconds):
        sleeps.append(seconds)
        save(run.marker, completed)

    monkeypatch.setattr(helper.time, "sleep", finish_readouts)
    result = helper.precompute(run.root, watch=True, progress=lambda stage, **kw: stages.append(stage))
    assert sleeps == [10] and stages[0] == "waiting_for_completed_five_arm_readouts"
    assert result["complete"] and not (run.runs / "training_manifest.json").exists()


def test_not_ready_without_watch_has_separate_failure_status(pending_design):
    run = pending_design
    run.marker.unlink()
    with pytest.raises(RuntimeError, match="use --watch"):
        helper.precompute(run.root, progress=lambda *a, **kw: None)
    status = json.loads((run.output / "precompute_E1_status.json").read_text())
    assert status["stage"] == "failed" and not status["complete"]
    assert not (run.output / "geometry_manifest.json").exists()
    assert not run.calls


def test_corrupt_early_sample_cache_is_rejected(pending_design):
    run = pending_design
    helper.precompute(run.root, progress=lambda *a, **kw: None)
    path = run.output / "biobert_E1_sample.npy"
    vectors = np.load(path)
    vectors[0, 0] += 1
    np.save(path, vectors)
    with pytest.raises(ValueError, match="checksum changed"):
        helper.precompute(run.root, progress=lambda *a, **kw: None)


def test_exclusive_precompute_lock_refuses_a_second_writer(pending_design):
    run = pending_design
    run.output.mkdir(parents=True)
    with helper.precompute_lock(run.output / "precompute_E1.lock"):
        with pytest.raises(RuntimeError, match="Another E1"):
            helper.precompute(run.root, progress=lambda *a, **kw: None)
    assert not run.calls


def test_watch_detach_passes_paths_and_two_cpu_threads_without_launching_a_job(tmp_path, monkeypatch):
    calls = []

    def pretend_spawn(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(pid=12345)

    monkeypatch.setattr(helper.subprocess, "Popen", pretend_spawn)
    result = helper.main(["--root", str(tmp_path), "--watch", "--detach"])
    command, options = calls[0]
    assert "--watch" in command and options["start_new_session"] is True
    assert options["env"]["NUMBA_NUM_THREADS"] == options["env"]["OMP_NUM_THREADS"] == "2"
    assert result["pid"] == 12345
    assert result["status"].endswith("comparison/precompute_E1_status.json")
    assert result["manifest"].endswith("comparison/precompute_E1_manifest.json")
    assert not (tmp_path / "results" / controls.STUDY / "training_manifest.json").exists()
