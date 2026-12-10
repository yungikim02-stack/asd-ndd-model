"""CPU-only scientific adapter tests; no real RNA matrices or training jobs."""
import importlib.util
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("sysvi_workflow_data", ROOT / "scripts/06_02_sysvi_prior_workflow.py")
workflow = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(workflow)


@pytest.fixture(scope="module")
def deps():
    return workflow.dependencies(ROOT, {"v0_root": str(ROOT.parent / "v0")})


@pytest.fixture
def toy():
    obs, splits = [], []
    for label, diagnosis in enumerate(workflow.CLASSES):
        for j, split in enumerate(("train", "train", "val", "test")):
            donor = f"donor_{label}_{j}"
            splits.append({"donor": donor, "diagnosis": diagnosis, "split": split})
            for cell in range(24 if split == "train" else 6):
                original = "ASD" if diagnosis == "Dup15q" and j == 0 and cell < 12 else diagnosis
                obs.append({"donor": donor, "dataset": f"dataset{label}", "cell_type": "Neuron",
                            "region": "PFC", "diagnosis": original, "split": split})
    frame = pd.DataFrame(obs, index=[f"cell{i}" for i in range(len(obs))])
    return frame, pd.DataFrame(splits)


def test_metadata_preserves_cells_and_explicit_original_donor_diagnosis(toy):
    obs, split = toy
    metadata, audit = workflow.adapt_metadata(obs, split)
    assert metadata.cell_id.tolist() == obs.index.tolist()
    assert metadata.master_row.tolist() == list(range(len(obs)))
    assert metadata.cell_diagnosis_original.tolist() == obs.diagnosis.tolist()
    selected = metadata.loc[metadata.donor_id.eq("donor_2_0")]
    assert set(selected.diagnosis) == {"Dup15q"}
    assert set(selected.class_index) == {2}
    assert len(audit) == 1 and audit.iloc[0].cells_differing_from_donor_diagnosis == 12
    assert metadata.supervised_eligible.all()
    assert metadata.loc[metadata.model_split.eq("train"), "supcon_eligible"].all()


def test_split_leakage_or_mismatch_is_rejected(toy):
    obs, split = toy
    obs.loc[obs.index[0], "split"] = "test"
    with pytest.raises(ValueError, match="split"):
        workflow.adapt_metadata(obs, split)


def test_missing_donor_or_missing_labels_rejected(toy):
    obs, split = toy
    with pytest.raises(ValueError, match="donor sets"):
        workflow.adapt_metadata(obs, split.iloc[:-1])
    obs.loc[obs.index[0], "region"] = np.nan
    with pytest.raises(ValueError, match="Missing source labels"):
        workflow.adapt_metadata(obs, split)


def test_duplicate_donor_split_and_unknown_diagnosis_rejected(toy):
    obs, split = toy
    with pytest.raises(ValueError, match="Duplicate donor"):
        workflow.adapt_metadata(obs, pd.concat([split, split.iloc[:1]]))
    split.loc[0, "diagnosis"] = "Unknown"
    with pytest.raises(ValueError, match="Unknown donor diagnosis"):
        workflow.adapt_metadata(obs, split)


def test_latent_cell_id_order_and_values_are_bound():
    cells = ["a", "b", "c"]
    latent = np.arange(9, dtype=np.float32).reshape(3, 3)
    workflow.verify_latent_alignment(cells, latent, cells, latent.copy())
    with pytest.raises(ValueError, match="cell IDs/order"):
        workflow.verify_latent_alignment(cells, latent, list(reversed(cells)), latent)
    with pytest.raises(ValueError, match="embedding array"):
        workflow.verify_latent_alignment(cells, latent, cells, latent[::-1])


def test_gene_mapping_is_ordered_and_never_silently_drops():
    assert workflow.map_gene_positions(["g3", "g1"], ["g1", "g2", "g3"]).tolist() == [2, 0]
    with pytest.raises(ValueError, match="absent from E1"):
        workflow.map_gene_positions(["missing"], ["g1"])
    with pytest.raises(ValueError, match="Duplicate"):
        workflow.map_gene_positions(["g1", "g1"], ["g1"])


@pytest.mark.parametrize("values", [[-1.], [np.nan], [np.inf], [2.000001]])
def test_fractional_or_nonfinite_raw_counts_are_never_rounded_silently(values):
    with pytest.raises(ValueError, match="exact finite nonnegative integer"):
        workflow.validate_raw_count_values(np.asarray(values))


def test_official_sparse_weighted_readout_matches_full_gene_numpy_formula(deps):
    import torch
    expression_readout = deps[5]
    counts = np.array([[1, 2, 0, 7], [0, 4, 5, 1]], dtype=np.float32)
    vectors = np.random.default_rng(9).normal(size=(4, 128)).astype(np.float32)
    result, totals = expression_readout(sparse.csr_matrix(counts), torch.as_tensor(vectors), device="cpu")
    log_expression = np.log1p(counts / counts.sum(1, keepdims=True) * 10000)
    expected = log_expression @ vectors / log_expression.sum(1, keepdims=True)
    np.testing.assert_allclose(result, expected, rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(totals, counts.sum(1))


def test_scaler_equal_donors_equal_groups_and_no_heldout_contribution(deps):
    base = deps[4]
    meta = pd.DataFrame({"master_row": range(6), "donor_id": ["A", "A", "A", "B", "C", "D"],
        "broad_cell_type": ["T", "T", "U", "T", "T", "T"], "coarse_region": "PFC",
        "model_split": ["train"] * 4 + ["val", "test"]})
    x = np.array([[0], [0], [12], [20], [1000], [-1000]], dtype=np.float32)
    mean, std = workflow.fit_train_scaler(x, meta, base)
    np.testing.assert_allclose(mean, [13])
    np.testing.assert_allclose(std, [np.sqrt(67)], rtol=1e-6)
    x[4:] = 1e20
    mean2, std2 = workflow.fit_train_scaler(x, meta, base)
    np.testing.assert_array_equal(mean, mean2)
    np.testing.assert_array_equal(std, std2)


def test_online_moments_match_single_chunk_scaler(deps):
    base = deps[4]
    values = np.random.default_rng(2).normal(size=(12, 5))
    metadata = pd.DataFrame({"master_row": range(12), "donor_id": np.repeat(["A", "B", "C"], 4),
        "broad_cell_type": "Neuron", "coarse_region": "PFC", "model_split": ["train"] * 8 + ["test"] * 4})
    weights = base.train_weights(metadata, 12)
    state = None
    for start, stop in ((0, 3), (3, 9), (9, 12)):
        state = base.weighted_moments_update(state, values[start:stop], weights[start:stop])
    streamed = workflow.scaler_from_moments(state)
    one_chunk = workflow.fit_train_scaler(values, metadata, base)
    for first, second in zip(streamed, one_chunk):
        np.testing.assert_allclose(first, second, atol=1e-7)


def test_paired_sampling_trajectory_and_resume_state(toy, deps):
    training = deps[3]
    metadata, _ = workflow.adapt_metadata(*toy)
    view = training.training_view(metadata, 3)
    settings = {"cells_per_bag": 8, "classification_min_cells": 3, "contrastive_min_cells": 20,
                "donors_per_class": 2, "max_updates": 8}
    first = workflow.sampler_trajectory(training, view, 12, settings)
    second = workflow.sampler_trajectory(training, view, 12, settings)
    assert first == second
    sentinel = np.arange(len(view), dtype=np.float32)[:, None]
    sampler = training.DonorBagSampler(sentinel, view, num_classes=3, seed=12, cells_per_bag=8,
        classification_min_cells=3, contrastive_min_cells=20, donors_per_class=2)
    for _ in range(4):
        sampler.classification_batch(); sampler.contrastive_batch()
    resumed = training.DonorBagSampler(sentinel, view, num_classes=3, seed=12, cells_per_bag=8,
        classification_min_cells=3, contrastive_min_cells=20, donors_per_class=2)
    resumed.load_state_dict(sampler.state_dict())
    for _ in range(4):
        resumed.classification_batch(); resumed.contrastive_batch()
    assert workflow.digest(resumed.state_dict()) == workflow.digest(first["final_state"])


def test_cache_identity_binds_seed_budget_and_source(tmp_path):
    path = tmp_path / "identity.json"
    identity = {"seed": 1, "max_updates": 2580, "source_sha256": "source_A"}
    assert workflow.bind(path, identity) == workflow.bind(path, dict(identity))
    for changed in ({**identity, "seed": 2}, {**identity, "max_updates": 258},
                    {**identity, "source_sha256": "source_B"}):
        with pytest.raises(ValueError, match="another protocol"):
            workflow.bind(path, changed)


def test_original_prior_gene_and_disease_order_are_cryptographically_bound(tmp_path):
    source = tmp_path / "source" / "arm"
    source.mkdir(parents=True)
    disease_path = tmp_path / "disease_nodes.tsv"
    disease_path.write_text("class_index\tclass_label\n1\tASD\n2\tDup15q\n")
    genes = ["g1", "g2", "g3"]
    protocol = {"canonical_gene_count": 3,
        "canonical_gene_order_sha256": hashlib.sha256(b"g1\ng2\ng3").hexdigest(),
        "external_assets": {"disease_nodes.tsv": {"sha256": workflow.sha(disease_path)}}}
    workflow.atomic_json(source.parent / "protocol_identity.json", protocol)
    binding = hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest = {"execution_binding": binding}
    workflow.verify_prior_binding(source, manifest, genes, disease_path)
    with pytest.raises(ValueError, match="Canonical gene order"):
        workflow.verify_prior_binding(source, manifest, genes[::-1], disease_path)
    with pytest.raises(ValueError, match="original completed protocol"):
        workflow.verify_prior_binding(source, {"execution_binding": "wrong"}, genes, disease_path)
    disease_path.write_text("tampered disease rows\n")
    with pytest.raises(ValueError, match="Disease node order"):
        workflow.verify_prior_binding(source, manifest, genes, disease_path)


def test_writes_cannot_escape_new_named_experiment(tmp_path):
    settings = {"name": workflow.NAME, "output": "results/old", "report": "reports/old", "logs": "logs/old"}
    with pytest.raises(ValueError, match="NEW v1 experiment"):
        workflow.destinations(tmp_path, settings)


def test_paired_interval_identical_probabilities_is_zero():
    labels = np.tile(np.arange(3), 3)
    probabilities = np.full((3, len(labels), 3), .05)
    for seed in range(3):
        probabilities[seed, np.arange(len(labels)), labels] = .9
    result = workflow.paired_auc_interval({"gnn_on": probabilities, "gnn_off": probabilities}, labels, replicates=9)
    assert result["difference_gnn_on_minus_off"] == result["ci_lower"] == result["ci_upper"] == 0
