"""CPU-only five-condition design, isolation, and collapsed-geometry tests."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_text_encoder_controls_embeddings as controls
import compare_text_encoder_embeddings as geometry


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def small_design(tmp_path):
    root = tmp_path / "v0"
    runs = root / "results" / controls.STUDY
    prepared = root / "results/prepared_20261126"
    prepared.mkdir(parents=True)
    save_json(prepared / "preparation_manifest.json", {"cells": 64, "cell_order_sha256": "synthetic"})
    save_json(runs / "training_manifest.json", {"complete": True, "runs_completed": 15,
        "arms": list(controls.ARMS), "seeds": list(controls.EXPECTED_SEEDS)})
    save_json(runs / "readouts_manifest.json", {"complete": True, "cells": 64,
        "all_cells_encoded": True, "variants": list(controls.ARMS)})
    panel = pd.DataFrame({"master_row": np.arange(64),
        "donor_id": [f"donor-{i // 2}" for i in range(64)],
        "cell_id": [f"cell-{i}" for i in range(64)],
        "broad_cell_type": ["Exc" if i % 3 else "Ast" for i in range(64)],
        "class_label": ["Case" if (i // 2) % 2 else "Control" for i in range(64)],
        "model_split": ["train"] * 32 + ["test"] * 32,
        "is_query": np.arange(64) % 8 == 0})
    panel.drop(columns="is_query").to_csv(prepared / "metadata.tsv.gz", sep="\t", index=False)
    panel_path = root / "results/additional_validation_20261130/representation/sampled_cell_panel.tsv.gz"
    panel_path.parent.mkdir(parents=True)
    panel.to_csv(panel_path, sep="\t", index=False)
    rng = np.random.default_rng(19)
    for arm in controls.ARMS:
        folder = runs / arm
        folder.mkdir()
        first = rng.normal(size=(64, 4)).astype(np.float32)
        second = rng.normal(size=(64, 4)).astype(np.float32)
        if arm == "no_text_constant":
            first.fill(1)
            second.fill(1)
        np.save(folder / "readouts.npy", first)
        for seed in controls.EXPECTED_SEEDS:
            destination = folder / f"seed_{seed}"
            save_json(destination / "run_manifest.json", {"complete": True, "seed": seed,
                "updates_completed": 2580, "all_master_cells_in_readout": 64})
            if seed == controls.EXPECTED_SEEDS[0]:
                np.save(destination / "cell_embeddings.npy", second)
    return root, runs, panel_path


def test_five_condition_design_requires_all_fifteen_completed_fits(small_design):
    root, runs, _ = small_design
    verified = controls.validate_completed_design(root, runs)
    assert verified["training_runs"] == 15
    assert verified["arms"] == list(controls.ARMS)
    assert len(verified["completed_manifests"]) == 17
    path = runs / "training_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["runs_completed"] = 9
    save_json(path, manifest)
    with pytest.raises(ValueError, match="all 15"):
        controls.validate_completed_design(root, runs)


@pytest.mark.parametrize("invalid", ["missing_control", "wrong_budget", "wrong_full_count"])
def test_design_rejects_incomplete_control_or_different_training_budget(small_design, invalid):
    root, runs, _ = small_design
    if invalid == "missing_control":
        path = runs / "readouts_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["variants"].remove("no_text_constant")
        expected = "same completed full-cohort"
    else:
        path = runs / "no_text_random/seed_20261128/run_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["updates_completed" if invalid == "wrong_budget" else "all_master_cells_in_readout"] = 1
        expected = "2580-update full-cohort"
    save_json(path, manifest)
    with pytest.raises(ValueError, match=expected):
        controls.validate_completed_design(root, runs)


def test_constant_cosine_geometry_is_undefined_instead_of_arbitrary_tie_purity():
    panel = pd.DataFrame({"master_row": np.arange(6), "donor_id": list("abcdef"),
        "broad_cell_type": ["Exc", "Exc", "Ast", "Ast", "Exc", "Ast"],
        "class_label": ["Case", "Case", "Control", "Control", "Case", "Control"],
        "model_split": ["train"] * 4 + ["test"] * 2,
        "is_query": [False, False, False, False, True, True]})
    values = np.arange(1, 7, dtype=np.float32)[:, None] * np.ones((1, 3), dtype=np.float32)
    detail, zeros = geometry.query_metrics(panel, values, arm="no_text_constant", representation="E1", k_values=(1, 3))
    assert detail.status.eq("constant_reference_cosine_geometry").all()
    assert detail.cell_type_purity.isna().all()
    assert detail.diagnosis_purity.isna().all()
    assert zeros.reference_cosine_constant.all()
    summary = geometry.summarize_queries(detail)
    assert summary.evaluated_query_cells.eq(0).all()
    assert summary.degenerate_reference_query_cells.eq(2).all()
    assert summary.donor_macro_cell_type_purity.isna().all()


def test_small_end_to_end_analysis_keeps_new_scope_and_all_five_arms(small_design, monkeypatch):
    root, runs, panel_path = small_design
    actual_loader = geometry.load_panel
    monkeypatch.setattr(geometry, "load_panel", lambda path: actual_loader(path, expected_cells=64, expected_queries=8))
    monkeypatch.setattr(geometry, "plot_knn", lambda summary, figures, *, arms: [])
    manifest = controls.compare_controls(root, panel_path=panel_path, skip_umap=True, progress=lambda *a, **kw: None)
    output = runs / "comparison"
    assert manifest["complete"] and manifest["arms"] == list(controls.ARMS)
    assert manifest["study_name"] == controls.STUDY
    assert manifest["training_runs_required"] == 15
    assert manifest["completed_five_condition_design"]["training_runs"] == 15
    assert manifest["sampled_panel_cells"] == 64 and manifest["query_cells"] == 8
    assert manifest["test_query_cells"] == 4 and manifest["train_reference_cells"] == 32
    assert set(manifest["implementation_sources"]) == {"geometry_driver", "five_condition_wrapper"}
    assert not (root / "results/text_encoder_ablation_20261130").exists()
    assert not (root / "reports/text_encoder_ablation_20261130").exists()
    assert geometry.ARMS == ("biobert", "langcell", "word2vec")
    summary = pd.read_csv(output / "knn_summary.tsv", sep="\t")
    assert len(summary) == 5 * 2 * 3 * 3
    assert set(summary.arm) == set(controls.ARMS)
    constant = summary[summary.arm.eq("no_text_constant")]
    assert constant.evaluated_query_cells.eq(0).all()
    assert constant.cell_type_donor_macro_cell_type_purity.isna().all()
    # Resuming reuses only the same checksummed small sampled arrays.
    again = controls.compare_controls(root, panel_path=panel_path, skip_umap=True, progress=lambda *a, **kw: None)
    assert again["input_arrays"] == manifest["input_arrays"]


def test_five_condition_umap_plot_layout_and_filenames(tmp_path, monkeypatch):
    panel = pd.DataFrame({"broad_cell_type": ["Exc", "Ast"], "class_label": ["Case", "Control"]})
    coordinates = {arm: np.array([[0, 0], [1, 1]], dtype=np.float32) for arm in controls.ARMS}
    saved = []

    def record(figure, stem):
        saved.append((len(figure.axes), stem.name))
        geometry.plt.close(figure)
        return [str(stem.with_suffix(".png")), str(stem.with_suffix(".pdf"))]

    monkeypatch.setattr(geometry, "_save_figure", record)
    for representation in ("E1", "E2"):
        paths = geometry.plot_umaps(panel, coordinates, representation, tmp_path,
                                    arms=controls.ARMS, filename_suffix="five_conditions")
        assert paths[0].endswith(f"umap_{representation}_five_conditions.png")
    assert saved == [(10, "umap_E1_five_conditions"), (10, "umap_E2_five_conditions")]


def test_changed_run_during_analysis_cannot_publish_five_condition_completion(small_design, monkeypatch):
    root, runs, _ = small_design

    def changed_compare(*args, **options):
        path = runs / "no_text_constant/seed_20261128/run_manifest.json"
        with path.open("a") as handle:
            handle.write("\n")
        return options["finalize_manifest"]({"complete": True})

    monkeypatch.setattr(geometry, "compare", changed_compare)
    with pytest.raises(ValueError, match="changed during geometry"):
        controls.compare_controls(root, skip_umap=True)
    assert not (runs / "comparison/geometry_manifest.json").exists()
