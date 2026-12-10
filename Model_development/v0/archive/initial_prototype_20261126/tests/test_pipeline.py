"""Small, fully local CPU integration checks; no biological training run.

The text features and counts here are synthetic fixtures. No model download,
existing cohort, GPU, or remote service is used.
"""

import hashlib
import json
import shutil

import anndata
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import torch

from biobert_graph_contrastive import data, pipeline
from biobert_graph_contrastive.priors import save_feature_cache


@pytest.fixture(scope="module", autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def local_prior(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic_pipeline")
    genes = [f"G{index:02d}" for index in range(16)]
    features = np.random.default_rng(17).normal(size=(16, 768)).astype(np.float32)
    feature_path = root / "synthetic_features.npz"
    save_feature_cache(feature_path, genes, features, {
        "frozen": True,
        "fixture": "synthetic random features; not biological BioBERT output",
        "generated_text": False,
    })
    graph_path = root / "synthetic_ring.tsv"
    graph_path.write_text("source\ttarget\tweight\tevidence\n" + "".join(
        f"{genes[index]}\t{genes[(index + 1) % 16]}\t0.8\tsynthetic fixture\n"
        for index in range(16)
    ))
    checkpoint = pipeline.pretrain_prior(
        feature_path, graph_path, root / "pretraining", steps=3,
        hidden_dim=8, layers=1, dropout=0.1, seed=23, device="cpu",
    )
    return {"root": root, "genes": genes, "checkpoint": checkpoint}


@pytest.fixture(scope="module")
def local_cohort(local_prior):
    genes = local_prior["genes"]
    symbols = genes[::-1] + [genes[3], "UNMAPPED_GENE"]
    rows = [
        {"donor_id": f"D{donor}", "condition": "control" if donor < 4 else "ASD",
         "cell_type": cell_type, "brain_region": context,
         "cell_id": f"D{donor}_{cell_type}_{context}_{cell}"}
        for donor in range(8)
        for cell_type in ("type_A", "type_B")
        for context in ("context_A", "context_B")
        for cell in range(3)
    ]
    rng = np.random.default_rng(29)
    raw = rng.integers(0, 6, size=(len(rows), len(symbols)), dtype=np.int32)
    # Duplicate-symbol features must sum BEFORE the logarithm. The unmapped
    # feature still belongs in the full-gene library-size denominator.
    raw[:, symbols.index(genes[3])] = 1 + np.arange(len(rows)) % 3
    raw[:, -2] = 11 + np.arange(len(rows)) % 5
    raw[:, -1] = 1000 + np.arange(len(rows))
    permutation = rng.permutation(len(rows))
    raw = raw[permutation]
    obs = pd.DataFrame(rows).iloc[permutation].set_index("cell_id")
    for column in obs:
        obs[column] = pd.Categorical(obs[column])
    var = pd.DataFrame({"gene_symbol": symbols}, index=[f"feature_{i}" for i in range(len(symbols))])
    counts = sparse.csr_matrix(raw)
    adata = anndata.AnnData(X=counts.astype(np.float32) * 0.13, obs=obs, var=var)
    adata.layers["counts"] = counts
    path = local_prior["root"] / "synthetic_counts.h5ad"
    adata.write_h5ad(path)
    train = ["D0", "D1", "D2", "D4", "D5", "D6"]
    test = ["D3", "D7"]
    split_path = local_prior["root"] / "splits.json"
    split_path.write_text(json.dumps({
        "train_donors": train, "val_donors": [], "test_donors": test,
    }))
    return {"path": path, "obs": obs, "raw": raw, "symbols": symbols,
            "train": train, "test": test, "splits": split_path}


@pytest.fixture(scope="module")
def prepared(local_prior, local_cohort):
    return pipeline.prepare_h5ad_readouts(
        local_cohort["path"], local_prior["checkpoint"],
        local_prior["root"] / "prepared", counts_layer="counts",
        gene_key="gene_symbol", chunk_size=7,
    )


def test_first_stage_checkpoint_roundtrip_is_safe_finite_and_frozen(local_prior):
    checkpoint = local_prior["checkpoint"]
    # A real restricted unpickler load catches unsafe NumPy/path provenance.
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["updates"] == 3
    assert state["gene_ids"] == local_prior["genes"]
    prior, genes, restored = pipeline.load_prior(checkpoint, device="cpu")
    assert genes == local_prior["genes"]
    assert restored["updates"] == 3
    assert prior().shape == (16, 8)
    assert prior().device.type == "cpu"
    assert torch.isfinite(prior()).all()
    assert not prior().requires_grad
    assert all(not parameter.requires_grad for parameter in prior.parameters())
    prior.train(True)
    assert all(not module.training for module in prior.modules())
    log = pd.read_csv(checkpoint.parent / "training.tsv", sep="\t")
    assert log["update"].tolist() == [1, 2, 3]
    assert np.isfinite(log[["loss", "relation_loss", "description_loss"]]).all().all()
    graph_audit = json.loads((checkpoint.parent / "graph_evidence.json").read_text())
    assert graph_audit["output_edges"] == 16


def test_streamed_h5ad_readouts_match_independent_duplicate_aggregation(local_prior, local_cohort, prepared):
    raw = local_cohort["raw"]
    genes = local_prior["genes"]
    selected = np.zeros((len(raw), len(genes)), dtype=np.float64)
    for column, gene in enumerate(local_cohort["symbols"]):
        if gene in genes:
            selected[:, genes.index(gene)] += raw[:, column]
    libraries = raw.sum(axis=1).astype(np.float64)
    weights = np.log1p(selected * (10000.0 / libraries[:, None]))
    weights /= weights.sum(axis=1, keepdims=True)
    prior, _, _ = pipeline.load_prior(local_prior["checkpoint"])
    expected = weights @ prior().numpy()
    actual = np.load(prepared / "readouts.npy", mmap_mode="r", allow_pickle=False)
    actual_libraries = np.load(prepared / "library_sizes.npy", allow_pickle=False)
    assert isinstance(actual, np.memmap)
    assert actual.shape == (96, 8)
    assert actual.dtype == np.float32
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
    np.testing.assert_array_equal(actual_libraries, libraries)
    metadata = pd.read_csv(prepared / "metadata.tsv", sep="\t")
    assert metadata["cell_id"].tolist() == local_cohort["obs"].index.tolist()
    assert metadata["donor_id"].tolist() == local_cohort["obs"]["donor_id"].astype(str).tolist()
    assert metadata.groupby("donor_id")["diagnosis"].first().to_dict() == {
        f"D{donor}": int(donor >= 4) for donor in range(8)
    }
    manifest = json.loads((prepared / "manifest.json").read_text())
    assert manifest["complete"] is True
    assert manifest["cells"] == 96
    assert manifest["prior_genes"] == 16
    assert manifest["original_features"] == 18
    assert manifest["mapped_original_features"] == 17
    assert manifest["chunk_size"] == 7
    assert manifest["label_used_to_construct_embeddings"] is False
    assert manifest["cohort_expression_fit"] is False
    assert manifest["cell_order_sha256"] == hashlib.sha256(
        "\n".join(metadata["cell_id"]).encode()
    ).hexdigest()
    for name, key in (("readouts.npy", "readouts_sha256"),
                      ("metadata.tsv", "metadata_sha256"),
                      ("library_sizes.npy", "library_sizes_sha256")):
        assert hashlib.sha256((prepared / name).read_bytes()).hexdigest() == manifest[key]


def test_joint_training_roundtrip_keeps_held_out_donors_out_of_every_update(local_prior, local_cohort, prepared, monkeypatch):
    batches = []
    real_sampler = data.DonorBagSampler

    class ObservedSampler(real_sampler):
        def sample(self):
            batch = super().sample()
            batches.append({key: batch[key] for key in (
                "donor_ids", "cell_ids", "labels", "cell_types", "contexts",
            )})
            return batch

    monkeypatch.setattr(data, "DonorBagSampler", ObservedSampler)
    output = pipeline.train_disease(
        local_prior["checkpoint"], prepared, local_cohort["splits"],
        local_prior["root"] / "disease", steps=2, seed=31,
        cells_per_bag=2, min_cells=2, donors_per_class=2,
        disease_dim=8, projection_dim=4, device="cpu",
    )
    assert len(batches) == 2
    for batch in batches:
        assert len(batch["donor_ids"]) == len(set(batch["donor_ids"])) == 4
        assert set(batch["donor_ids"]).issubset(local_cohort["train"])
        assert set(batch["donor_ids"]).isdisjoint(local_cohort["test"])
        assert sorted(batch["labels"].tolist()) == [0, 0, 1, 1]
        assert len(set(batch["cell_types"])) == len(set(batch["contexts"])) == 1
        for donor, cells in zip(batch["donor_ids"], batch["cell_ids"]):
            assert len(cells) == 2
            assert all(cell.startswith(donor + "_") for cell in cells)
    losses = pd.read_csv(output / "training.tsv", sep="\t")
    assert losses["update"].tolist() == [1, 2]
    assert losses["valid_anchors"].tolist() == [4, 4]
    assert np.isfinite(losses.select_dtypes(include="number")).all().all()
    np.testing.assert_allclose(
        losses["loss"], losses["classification_loss"] + 0.1 * losses["contrastive_loss"],
        rtol=1e-6,
    )
    predictions = pd.read_csv(output / "donor_predictions.tsv", sep="\t")
    assert len(predictions) == 8 * 2 * 2
    assert set(predictions.loc[predictions["split"].eq("train"), "donor_id"]) == set(local_cohort["train"])
    assert set(predictions.loc[predictions["split"].eq("test"), "donor_id"]) == set(local_cohort["test"])
    assert np.isfinite(predictions["probability"]).all()
    assert predictions["probability"].between(0, 1).all()
    assert predictions["cells"].eq(3).all()
    checkpoint = torch.load(output / "disease_model.pt", map_location="cpu", weights_only=True)
    assert checkpoint["stage"] == "disease_joint_training"
    assert checkpoint["updates"] == 2
    prior, _, _ = pipeline.load_prior(local_prior["checkpoint"])
    for name, value in prior.state_dict().items():
        torch.testing.assert_close(checkpoint["state_dict"]["prior." + name], value, rtol=0, atol=0)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["complete"] is True
    assert manifest["frozen_prior_unchanged"] is True
    assert manifest["first_encoder_updates_during_disease"] == 0
    assert manifest["test_used_for_training_or_selection"] is False
    assert set(manifest["contrastive_sampler"]["train_donors"]) == set(local_cohort["train"])
    assert set(manifest["classification_sampler"]["train_donors"]) == set(local_cohort["train"])
    assert set(manifest["classification_donors_seen"]) == set(local_cohort["train"])
    assert manifest["all_train_donors_used_for_classification"] is True


@pytest.mark.parametrize("filename", ["metadata.tsv", "readouts.npy"])
def test_disease_training_rejects_mutated_prepared_files(local_prior, local_cohort, prepared, tmp_path, filename):
    changed = tmp_path / "changed"
    shutil.copytree(prepared, changed)
    path = changed / filename
    if filename == "metadata.tsv":
        frame = pd.read_csv(path, sep="\t")
        frame.iloc[::-1].to_csv(path, sep="\t", index=False)
    else:
        values = np.load(path, allow_pickle=False)
        values[0, 0] += 1
        np.save(path, values, allow_pickle=False)
    with pytest.raises(ValueError, match="modified or reordered prepared cache"):
        pipeline.train_disease(
            local_prior["checkpoint"], changed, local_cohort["splits"],
            tmp_path / "rejected_training", steps=1, min_cells=2,
        )
    assert not (tmp_path / "rejected_training").exists()


@pytest.mark.parametrize("problem", ["negative_counts", "missing_gene"])
def test_h5ad_preparation_rejects_incompatible_counts_or_gene_mapping(local_prior, local_cohort, tmp_path, problem):
    altered = tmp_path / "invalid.h5ad"
    adata = anndata.read_h5ad(local_cohort["path"])
    if problem == "negative_counts":
        adata.layers["counts"].data[0] = -1
        message = "nonnegative finite raw counts"
    else:
        adata.var["gene_symbol"] = adata.var["gene_symbol"].astype(str)
        adata.var.loc[adata.var["gene_symbol"].eq(local_prior["genes"][0]), "gene_symbol"] = "ABSENT"
        message = "prior gene IDs absent from input"
    adata.write_h5ad(altered)
    with pytest.raises(ValueError, match=message):
        pipeline.prepare_h5ad_readouts(
            altered, local_prior["checkpoint"], tmp_path / "rejected_preparation",
            chunk_size=7,
        )


@pytest.fixture(scope="module")
def three_class_cohort(local_prior):
    labels = ["Control", "ASD", "Dup15q"]
    excluded = ["D_EXAMPLE001", "D_EXAMPLE002", "D_EXAMPLE003"]
    rows = [
        {"donor_id": f"class{label}_donor{donor}", "condition": condition,
         "cell_type": cell_type, "brain_region": context,
         "dataset": "synthetic_HJL",
         "cell_id": f"class{label}_donor{donor}_{cell_type}_{context}_{cell}"}
        for label, condition in enumerate(labels)
        for donor in range(3)
        for cell_type in ("type_A", "type_B")
        for context in ("context_A", "context_B")
        for cell in range(3)
    ]
    mixed_rows = [
        {"donor_id": donor, "condition": condition, "cell_type": "type_A",
         "brain_region": "context_A", "dataset": "synthetic_HJL",
         "cell_id": f"{donor}_mixed_{condition}_{cell}"}
        for donor in excluded
        for condition in labels[:2]
        for cell in range(3)
    ]
    # A four-row chunk is completely excluded; later chunks mix both roles.
    rng = np.random.default_rng(67)
    remaining = rows + mixed_rows[6:]
    order = rng.permutation(len(remaining))
    rows = mixed_rows[:6] + [remaining[index] for index in order]
    obs = pd.DataFrame(rows).set_index("cell_id")
    symbols = local_prior["genes"][::-1] + [local_prior["genes"][3], "UNMAPPED_GENE"]
    raw = rng.integers(0, 6, size=(len(obs), len(symbols)), dtype=np.int32)
    raw[:, 0] = np.arange(1, len(obs) + 1)
    raw[:, -2] = 7 + np.arange(len(obs)) % 5
    raw[:, -1] = 2000 + 13 * np.arange(len(obs))
    for column in obs:
        obs[column] = pd.Categorical(obs[column])
    var = pd.DataFrame({"gene_symbol": symbols}, index=[f"feature_{i}" for i in range(len(symbols))])
    counts = sparse.csr_matrix(raw)
    adata = anndata.AnnData(X=counts.astype(np.float32) * 0.13, obs=obs, var=var)
    adata.layers["counts"] = counts
    path = local_prior["root"] / "three_class_synthetic.h5ad"
    adata.write_h5ad(path)
    train = [f"class{label}_donor{donor}" for label in range(3) for donor in range(2)]
    test = [f"class{label}_donor2" for label in range(3)]
    splits = local_prior["root"] / "three_class_splits.json"
    splits.write_text(json.dumps({"train_donors": train, "val_donors": [], "test_donors": test}))
    return {"path": path, "obs": obs, "raw": raw, "symbols": symbols,
            "labels": labels, "excluded": excluded, "train": train, "test": test,
            "splits": splits}


@pytest.fixture(scope="module")
def prepared_three_class(local_prior, three_class_cohort):
    return pipeline.prepare_h5ad_readouts(
        three_class_cohort["path"], local_prior["checkpoint"],
        local_prior["root"] / "three_class_prepared", class_labels=three_class_cohort["labels"],
        exclude_donors=three_class_cohort["excluded"], chunk_size=4,
    )


def test_three_class_preparation_rejects_unresolved_mixed_label_donors(local_prior, three_class_cohort, tmp_path):
    output = tmp_path / "mixed_donors_rejected"
    with pytest.raises(ValueError, match="conflicting diagnoses"):
        pipeline.prepare_h5ad_readouts(
            three_class_cohort["path"], local_prior["checkpoint"], output,
            class_labels=three_class_cohort["labels"], chunk_size=4,
        )
    assert not output.exists()


def test_three_class_exclusion_preserves_source_row_mapping_and_libraries(local_prior, three_class_cohort, prepared_three_class):
    cohort = three_class_cohort
    keep = ~cohort["obs"]["donor_id"].astype(str).isin(cohort["excluded"]).to_numpy()
    assert not keep[:4].any()
    assert keep[4:8].any() and not keep[4:8].all()
    expected_obs = cohort["obs"].loc[keep]
    raw = cohort["raw"][keep]
    genes = local_prior["genes"]
    selected = np.zeros((len(raw), len(genes)), dtype=np.float64)
    for column, gene in enumerate(cohort["symbols"]):
        if gene in genes:
            selected[:, genes.index(gene)] += raw[:, column]
    library = raw.sum(axis=1).astype(np.float64)
    weights = np.log1p(selected * (10000.0 / library[:, None]))
    weights /= weights.sum(axis=1, keepdims=True)
    prior, _, _ = pipeline.load_prior(local_prior["checkpoint"])
    actual = np.load(prepared_three_class / "readouts.npy", allow_pickle=False)
    np.testing.assert_allclose(actual, weights @ prior().numpy(), rtol=2e-5, atol=2e-6)
    np.testing.assert_array_equal(
        np.load(prepared_three_class / "library_sizes.npy", allow_pickle=False), library,
    )
    metadata = pd.read_csv(prepared_three_class / "metadata.tsv", sep="\t")
    assert metadata["cell_id"].tolist() == expected_obs.index.tolist()
    assert metadata["donor_id"].tolist() == expected_obs["donor_id"].astype(str).tolist()
    assert set(metadata["donor_id"]).isdisjoint(cohort["excluded"])
    label_map = {label: index for index, label in enumerate(cohort["labels"])}
    assert metadata["diagnosis"].tolist() == expected_obs["condition"].astype(str).map(label_map).tolist()
    assert metadata["source_diagnosis"].tolist() == expected_obs["condition"].astype(str).tolist()
    assert metadata["source_dataset"].eq("synthetic_HJL").all()
    manifest = json.loads((prepared_three_class / "manifest.json").read_text())
    assert manifest["class_labels"] == cohort["labels"]
    assert manifest["class_mapping"] == label_map
    assert manifest["num_classes"] == 3
    assert manifest["excluded_donors"] == sorted(cohort["excluded"])
    assert manifest["original_cells"] == 126
    assert manifest["excluded_cells"] == 18
    assert manifest["cells"] == 108
    assert manifest["cell_order_sha256"] == hashlib.sha256(
        "\n".join(expected_obs.index).encode()
    ).hexdigest()


def test_three_class_joint_training_has_three_logits_and_frozen_prior(local_prior, three_class_cohort, prepared_three_class, monkeypatch):
    cohort = three_class_cohort
    batches, logit_shapes = [], []
    real_sampler = data.DonorBagSampler
    real_forward = pipeline.TextGraphDiseaseModel.forward_readout_bags

    class ObservedThreeClassSampler(real_sampler):
        def sample(self):
            batch = super().sample()
            batches.append({"donors": batch["donor_ids"], "labels": batch["labels"].tolist()})
            return batch

    def observe_logits(model, *args, **kwargs):
        result = real_forward(model, *args, **kwargs)
        logit_shapes.append(tuple(result["logits"].shape))
        return result

    monkeypatch.setattr(data, "DonorBagSampler", ObservedThreeClassSampler)
    monkeypatch.setattr(pipeline.TextGraphDiseaseModel, "forward_readout_bags", observe_logits)
    output = pipeline.train_disease(
        local_prior["checkpoint"], prepared_three_class, cohort["splits"],
        local_prior["root"] / "three_class_disease", steps=2, seed=71,
        cells_per_bag=2, min_cells=2, donors_per_class=2,
        disease_dim=8, projection_dim=4, device="cpu",
    )
    assert logit_shapes == [(6, 3)] * 4
    assert len(batches) == 2
    for batch in batches:
        assert len(batch["donors"]) == len(set(batch["donors"])) == 6
        assert set(batch["donors"]) == set(cohort["train"])
        assert set(batch["donors"]).isdisjoint(cohort["test"] + cohort["excluded"])
        assert sorted(batch["labels"]) == [0, 0, 1, 1, 2, 2]
    losses = pd.read_csv(output / "training.tsv", sep="\t")
    assert losses["update"].tolist() == [1, 2]
    assert losses["valid_anchors"].tolist() == [6, 6]
    assert np.isfinite(losses.select_dtypes(include="number")).all().all()
    np.testing.assert_allclose(
        losses["loss"], losses["classification_loss"] + 0.1 * losses["contrastive_loss"],
        rtol=1e-6,
    )
    predictions = pd.read_csv(output / "donor_predictions.tsv", sep="\t")
    assert len(predictions) == 9 * 2 * 2
    probability = predictions[[f"probability_class_{index}" for index in range(3)]].to_numpy()
    assert np.isfinite(probability).all()
    assert ((probability >= 0) & (probability <= 1)).all()
    np.testing.assert_allclose(probability.sum(axis=1), 1.0, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(predictions["predicted_class"], probability.argmax(axis=1))
    assert set(predictions["donor_id"]).isdisjoint(cohort["excluded"])
    assert set(predictions.loc[predictions["split"].eq("train"), "donor_id"]) == set(cohort["train"])
    assert set(predictions.loc[predictions["split"].eq("test"), "donor_id"]) == set(cohort["test"])
    assert predictions["cells"].eq(3).all()
    checkpoint = torch.load(output / "disease_model.pt", map_location="cpu", weights_only=True)
    assert checkpoint["model_kwargs"]["num_classes"] == 3
    assert checkpoint["state_dict"]["diagnosis_decoder.2.weight"].shape[0] == 3
    prior, _, _ = pipeline.load_prior(local_prior["checkpoint"])
    for name, value in prior.state_dict().items():
        torch.testing.assert_close(checkpoint["state_dict"]["prior." + name], value, rtol=0, atol=0)
    restored_model = pipeline.TextGraphDiseaseModel(prior, **checkpoint["model_kwargs"])
    restored_model.load_state_dict(checkpoint["state_dict"], strict=True)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["class_labels"] == cohort["labels"]
    assert manifest["num_classes"] == 3
    assert manifest["frozen_prior_unchanged"] is True
    assert manifest["first_encoder_updates_during_disease"] == 0
    assert manifest["test_used_for_training_or_selection"] is False
    assert set(manifest["contrastive_sampler"]["train_donors"]) == set(cohort["train"])
    assert set(manifest["classification_sampler"]["train_donors"]) == set(cohort["train"])
    assert set(manifest["classification_donors_seen"]) == set(cohort["train"])
    assert manifest["all_train_donors_used_for_classification"] is True
    assert set(manifest["split"]["test_donors"]) == set(cohort["test"])


def test_unsupported_contrastive_donor_participates_in_classification_end_to_end(local_prior, three_class_cohort, tmp_path, monkeypatch):
    """An extra unpaired donor must contribute CE while never forming CL bags."""
    cohort = three_class_cohort
    extra_donor = "Dup15q_unpaired_train"
    original = anndata.read_h5ad(cohort["path"])
    extra_obs = pd.DataFrame({
        "donor_id": [extra_donor] * 3,
        "condition": ["Dup15q"] * 3,
        "cell_type": ["unique_type"] * 3,
        "brain_region": ["unique_context"] * 3,
        "dataset": ["synthetic_HJL"] * 3,
    }, index=[f"{extra_donor}_cell{index}" for index in range(3)])
    extra_counts = np.full((3, original.n_vars), 2, dtype=np.int32)
    extra_counts[:, -1] = [1000, 3000, 5000]
    combined_counts = sparse.vstack((original.layers["counts"], sparse.csr_matrix(extra_counts)), format="csr")
    adata = anndata.AnnData(
        X=combined_counts.astype(np.float32) * 0.13,
        obs=pd.concat((original.obs, extra_obs)), var=original.var.copy(),
    )
    adata.layers["counts"] = combined_counts
    source = tmp_path / "extra_unpaired_donor.h5ad"
    adata.write_h5ad(source)
    prepared = pipeline.prepare_h5ad_readouts(
        source, local_prior["checkpoint"], tmp_path / "extra_prepared",
        class_labels=cohort["labels"], exclude_donors=cohort["excluded"], chunk_size=5,
    )
    train = cohort["train"] + [extra_donor]
    splits = tmp_path / "extra_splits.json"
    splits.write_text(json.dumps({"train_donors": train, "val_donors": [], "test_donors": cohort["test"]}))
    observed = {"classification": [], "contrastive": []}
    classification_sampler = data.ClassificationDonorSampler
    contrastive_sampler = data.DonorBagSampler

    class ObservedClassificationSampler(classification_sampler):
        def sample(self):
            batch = super().sample()
            observed["classification"].append({
                "donors": list(batch["donor_ids"]), "labels": batch["labels"].tolist(),
                "types": list(batch["cell_types"]), "contexts": list(batch["contexts"]),
            })
            return batch

    class ObservedContrastiveSampler(contrastive_sampler):
        def sample(self):
            batch = super().sample()
            observed["contrastive"].append({
                "donors": list(batch["donor_ids"]), "labels": batch["labels"].tolist(),
                "types": list(batch["cell_types"]), "contexts": list(batch["contexts"]),
            })
            return batch

    monkeypatch.setattr(data, "ClassificationDonorSampler", ObservedClassificationSampler)
    monkeypatch.setattr(data, "DonorBagSampler", ObservedContrastiveSampler)
    output = pipeline.train_disease(
        local_prior["checkpoint"], prepared, splits, tmp_path / "extra_disease",
        steps=2, seed=83, cells_per_bag=2, min_cells=2, donors_per_class=2,
        disease_dim=8, projection_dim=4, device="cpu",
    )
    seen = {}
    for role, batches in observed.items():
        assert len(batches) == 2
        seen[role] = set()
        for batch in batches:
            assert len(batch["donors"]) == len(set(batch["donors"])) == 6
            assert sorted(batch["labels"]) == [0, 0, 1, 1, 2, 2]
            assert set(batch["donors"]).issubset(train)
            assert set(batch["donors"]).isdisjoint(cohort["test"] + cohort["excluded"])
            seen[role].update(batch["donors"])
            if extra_donor in batch["donors"]:
                index = batch["donors"].index(extra_donor)
                assert role == "classification"
                assert batch["labels"][index] == 2
                assert batch["types"][index] == "unique_type"
                assert batch["contexts"][index] == "unique_context"
    assert seen["classification"] == set(train)
    assert extra_donor in seen["classification"]
    assert seen["contrastive"] == set(cohort["train"])
    assert extra_donor not in seen["contrastive"]
    manifest = json.loads((output / "manifest.json").read_text())
    assert set(manifest["classification_donors_seen"]) == seen["classification"]
    assert set(manifest["contrastive_donors_seen"]) == seen["contrastive"]
    assert manifest["classification_sampler"]["initial_full_donor_coverage_within_batches"] == 2
    assert manifest["classification_sampler"]["all_requested_train_donors_represented"] is True
    assert manifest["all_train_donors_used_for_classification"] is True
    rare = [entry for entry in manifest["contrastive_sampler"]["strata"]
            if entry["cell_type"] == "unique_type" and entry["context"] == "unique_context"]
    assert len(rare) == 1 and rare[0]["eligible"] is False
    assert rare[0]["donors_by_label"]["2"] == 1
    assert 2 in rare[0]["omitted_classes"]
    assert manifest["frozen_prior_unchanged"] is True
    assert manifest["first_encoder_updates_during_disease"] == 0
    assert manifest["test_used_for_training_or_selection"] is False
    checkpoint = torch.load(output / "disease_model.pt", map_location="cpu", weights_only=True)
    prior, _, _ = pipeline.load_prior(local_prior["checkpoint"])
    for name, value in prior.state_dict().items():
        torch.testing.assert_close(checkpoint["state_dict"]["prior." + name], value, rtol=0, atol=0)
    losses = pd.read_csv(output / "training.tsv", sep="\t")
    assert np.isfinite(losses.select_dtypes(include="number")).all().all()
    predictions = pd.read_csv(output / "donor_predictions.tsv", sep="\t")
    extra_predictions = predictions.loc[predictions["donor_id"].eq(extra_donor)]
    assert len(extra_predictions) == 1
    assert extra_predictions["split"].eq("train").all()
    assert extra_predictions["diagnosis"].eq(2).all()
    assert extra_predictions["cells"].eq(3).all()
    probabilities = predictions[[f"probability_class_{index}" for index in range(3)]].to_numpy()
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-6)


def test_validation_loss_balances_groups_then_donors_then_classes():
    # Unequal numbers of groups and donors make a flat group mean incorrect.
    values = {"A": (0, [0., 4.]), "B": (0, [8.]),
              "C": (1, [2.]), "D": (1, [2.]), "E": (1, [2.]),
              "F": (2, [12.])}
    records = [
        {"donor_id": donor, "diagnosis": label, "cell_type": f"type_{i}",
         "context": "region", "classification_nll": value,
         "cells": 1000000 if donor == "A" else 3}
        for donor, (label, losses) in values.items()
        for i, value in enumerate(losses)
    ]
    result = pipeline.donor_balanced_validation_loss(records, list(values), 3)
    assert result["loss"] == pytest.approx((5. + 2. + 12.) / 3.)
    assert result["per_class_loss"] == {"0": 5., "1": 2., "2": 12.}
    assert result["donor_counts"] == {"0": 2, "1": 3, "2": 1}
    assert result["donors"] == 6 and result["groups"] == 7
    assert result["loss"] != pytest.approx(np.mean([row["classification_nll"] for row in records]))


@pytest.mark.parametrize("problem,match", [
    ("missing_donor", "every declared validation donor"),
    ("missing_class", "every diagnosis class"),
    ("duplicate_group", "duplicate validation"),
    ("nonfinite", "nonfinite validation"),
    ("conflicting_labels", "conflicting validation"),
])
def test_validation_loss_rejects_incomplete_or_ambiguous_groups(problem, match):
    records = [{"donor_id": f"D{i}", "diagnosis": i, "cell_type": "type",
                "context": "region", "classification_nll": float(i + 1)}
               for i in range(3)]
    expected = ["D0", "D1", "D2"]
    if problem == "missing_donor":
        expected.append("absent_donor")
    elif problem == "missing_class":
        records[-1]["diagnosis"] = 1
    elif problem == "duplicate_group":
        records.append(dict(records[0]))
    elif problem == "nonfinite":
        records[-1]["classification_nll"] = float("nan")
    else:
        records.append({**records[0], "context": "other_region", "diagnosis": 1})
    with pytest.raises(ValueError, match=match):
        pipeline.donor_balanced_validation_loss(records, expected, 3)


def test_validation_prediction_uses_all_cells_and_restores_training_mode(local_prior, monkeypatch):
    prior, _, _ = pipeline.load_prior(local_prior["checkpoint"])
    model = pipeline.TextGraphDiseaseModel(prior, disease_dim=8, projection_dim=4, num_classes=3)
    model.train()
    # 512 + 93 cells exercises the unequal final chunk.
    readouts = np.random.default_rng(97).normal(size=(605, 8)).astype(np.float32)
    metadata = pd.DataFrame({"cell_id": [f"cell_{i}" for i in range(605)],
        "donor_id": "validation_donor", "diagnosis": 2,
        "cell_type": "type", "context": "region"})
    observed = []
    original = model.forward_readout_cells
    def checked_forward(values):
        observed.append(len(values))
        assert not torch.is_grad_enabled()
        assert not model.training
        assert all(not module.training for module in model.prior.modules())
        return original(values)
    monkeypatch.setattr(model, "forward_readout_cells", checked_forward)
    records, embeddings, _ = pipeline.predict_donor_groups(model, readouts, metadata,
        ["validation_donor"], min_cells=3, num_classes=3, device="cpu")
    assert observed == [512, 93]
    assert model.training
    assert all(not module.training for module in model.prior.modules())
    assert all(parameter.grad is None for parameter in model.parameters())
    model.eval()
    with torch.no_grad():
        expected = model.disease_encoder(torch.from_numpy(readouts)).mean(0)
        logits = model.diagnosis_decoder(expected.unsqueeze(0))[0]
        nll = torch.nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([2]))
    np.testing.assert_allclose(embeddings[0], expected.numpy(), rtol=1e-5, atol=1e-6)
    assert records[0]["classification_nll"] == pytest.approx(float(nll), abs=1e-6)


@pytest.fixture
def prepared_with_validation(prepared_three_class, three_class_cohort, tmp_path):
    """Add independent synthetic validation IDs without changing shared fixtures."""
    source = prepared_three_class
    output = tmp_path / "selection_prepared"
    shutil.copytree(source, output)
    metadata = pd.read_csv(source / "metadata.tsv", sep="\t")
    readouts = np.load(source / "readouts.npy", allow_pickle=False)
    libraries = np.load(source / "library_sizes.npy", allow_pickle=False)
    selection = metadata.donor_id.isin(three_class_cohort["test"]).to_numpy()
    validation = metadata.loc[selection].copy()
    validation["donor_id"] = "validation_" + validation["donor_id"]
    validation["cell_id"] = "validation_" + validation["cell_id"]
    combined = pd.concat([metadata, validation], ignore_index=True)
    combined.to_csv(output / "metadata.tsv", sep="\t", index=False)
    np.save(output / "readouts.npy", np.concatenate([readouts, readouts[selection]]), allow_pickle=False)
    np.save(output / "library_sizes.npy", np.concatenate([libraries, libraries[selection]]), allow_pickle=False)
    manifest = json.loads((output / "manifest.json").read_text())
    manifest.update(cells=len(combined), cell_order_sha256=hashlib.sha256(
        "\n".join(combined.cell_id).encode()).hexdigest())
    for filename, key in [("readouts.npy", "readouts_sha256"),
                          ("metadata.tsv", "metadata_sha256"),
                          ("library_sizes.npy", "library_sizes_sha256")]:
        manifest[key] = pipeline.file_sha(output / filename)
    (output / "manifest.json").write_text(json.dumps(manifest))
    validation_donors = validation.donor_id.drop_duplicates().tolist()
    splits = tmp_path / "selection_split.json"
    splits.write_text(json.dumps({"train_donors": three_class_cohort["train"],
        "val_donors": validation_donors, "test_donors": three_class_cohort["test"]}))
    return {"prepared": output, "splits": splits, "metadata": combined,
            "validation_donors": validation_donors}


def test_selection_restores_early_best_state_before_test_and_embedding_export(
        local_prior, three_class_cohort, prepared_with_validation, tmp_path, monkeypatch):
    cohort = prepared_with_validation
    validation_ids = set(cohort["validation_donors"])
    test_ids = set(three_class_cohort["test"])
    progress_steps, selected_states, validation_calls, test_calls = [], {}, [], []
    observed_model = []
    true_predict = pipeline.predict_donor_groups
    validation_losses = [.8, .2, .2, .9]  # Earlier best must survive a later tie.

    def copy_trainable(model):
        return {key: value.detach().cpu().clone()
                for key, value in model.state_dict().items() if not key.startswith("prior.")}

    def assert_state(model, expected):
        for key, value in copy_trainable(model).items():
            torch.testing.assert_close(value, expected[key], rtol=0, atol=0)

    def observed_predict(model, readouts, metadata, donors, **kwargs):
        if not observed_model:
            observed_model.append(model)
        during_training = len(progress_steps) < 4
        if during_training:
            assert set(donors) == validation_ids
            assert model.training
            update = len(progress_steps) + 1
            selected_states[update] = copy_trainable(model)
            validation_calls.append(update)
        else:
            assert_state(model, selected_states[2])
            if set(donors) == test_ids:
                test_calls.append(list(donors))
        result = true_predict(model, readouts, metadata, donors, **kwargs)
        if during_training:
            assert model.training  # eval mode must not leak into later updates.
            records, embeddings, projections = result
            records = [{**record, "classification_nll": validation_losses[update - 1]}
                       for record in records]
            result = records, embeddings, projections
        return result

    def progress(step, record):
        assert observed_model[0].training
        progress_steps.append(step)

    monkeypatch.setattr(pipeline, "predict_donor_groups", observed_predict)
    output = pipeline.train_disease(local_prior["checkpoint"], cohort["prepared"],
        cohort["splits"], tmp_path / "selection_disease", steps=4, seed=101,
        cells_per_bag=2, min_cells=2, classification_min_cells=2, donors_per_class=2,
        disease_dim=8, projection_dim=4, device="cpu",
        checkpoint_selection="best_validation_loss", validation_every=1, progress=progress)
    assert progress_steps == validation_calls == [1, 2, 3, 4]
    assert len(test_calls) == 1
    assert any(not torch.equal(selected_states[2][key], selected_states[4][key])
               for key in selected_states[2])
    checkpoint = torch.load(output / "disease_model.pt", map_location="cpu", weights_only=True)
    assert checkpoint["updates"] == checkpoint["selected_update"] == 2
    assert checkpoint["total_training_updates"] == 4
    for key, value in selected_states[2].items():
        torch.testing.assert_close(checkpoint["state_dict"][key], value, rtol=0, atol=0)
    prior, _, _ = pipeline.load_prior(local_prior["checkpoint"])
    for key, value in prior.state_dict().items():
        torch.testing.assert_close(checkpoint["state_dict"]["prior." + key], value, rtol=0, atol=0)
    model = pipeline.TextGraphDiseaseModel(prior, disease_dim=8, projection_dim=4, num_classes=3)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    readouts = np.load(cohort["prepared"] / "readouts.npy", allow_pickle=False)
    with torch.no_grad():
        expected_cells = model.disease_encoder(torch.from_numpy(readouts)).numpy()
    np.testing.assert_allclose(np.load(output / "cell_embeddings.npy"), expected_cells, rtol=1e-5, atol=1e-6)
    predictions = pd.read_csv(output / "donor_predictions.tsv", sep="\t")
    metadata = cohort["metadata"]
    with torch.no_grad():
        for row in predictions.itertuples(index=False):
            indices = np.flatnonzero((metadata.donor_id.eq(row.donor_id) &
                metadata.cell_type.eq(row.cell_type) & metadata.context.eq(row.context)).to_numpy())
            embedding = torch.from_numpy(expected_cells[indices]).mean(0)
            probabilities = torch.softmax(model.diagnosis_decoder(embedding.unsqueeze(0))[0], dim=-1).numpy()
            actual = [getattr(row, f"probability_class_{i}") for i in range(3)]
            np.testing.assert_allclose(actual, probabilities, rtol=1e-5, atol=1e-6)
    history = pd.read_csv(output / "validation_history.tsv", sep="\t")
    assert history.is_best.tolist() == [True, True, False, False]
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["updates"] == 4 and manifest["selected_update"] == 2
    assert manifest["validation_used_for_selection"] is True
    assert manifest["test_used_for_training_or_selection"] is False
    assert manifest["frozen_prior_unchanged"] is True
