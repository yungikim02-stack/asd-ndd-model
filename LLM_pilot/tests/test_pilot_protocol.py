"""Verify the scientific invariants of the opt-in preprocessing execution path."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Common/src"))
from asd_ndd.model_io import CountReader, normalize_counts
from asd_ndd.pilot_protocol import CommonGeneReader, ProtocolPlan
from asd_ndd.pilot_protocol_evaluation import fit_protocol_pca
from asd_ndd.protocol_runner import reuse_frozen_langcell
from asd_ndd.representations import run_gene_projection


@pytest.fixture
def protocol(tmp_path):
    spec = yaml.safe_load((ROOT / "Common/configs/pilot_protocol_v01.yaml").read_text())
    rng = np.random.default_rng(18)
    matrices = {}
    for dataset, n in [("velmeshev", 6), ("dup15q", 3)]:
        setting = spec["datasets"][dataset]
        records, counts = [], []
        types = [spec["anchors"][a][dataset] for a in spec["evaluation"]["primary_anchors"]]
        for y in [0, 1]:
            for i in range(n):
                group = f"{dataset}_{y}_{i}"
                for typ in types:
                    for j in range(3):
                        records.append({"donor_id": group, "cell_line_id": group,
                                        "condition": setting["disease_label"] if y else setting["control_label"],
                                        "cell_type": typ, setting["context_key"]: str(setting["primary_context"])})
                        counts.append([1 + i, 1 + j, rng.integers(1, 12) + 5*y, rng.integers(1, 8), 100 + i, 4])
        # A non-primary context and an incomplete group's cells must be excluded.
        records.append({**records[0], setting["context_key"]: "secondary"})
        counts.append([2, 3, 4, 5, 100, 1])
        for j in range(3):
            records.append({**records[0], "donor_id": "incomplete", "cell_line_id": "incomplete"})
            counts.append([2, 3, 4, 5, 100, 1])
        matrix = np.asarray(counts, np.float32)
        obs = pd.DataFrame(records, index=[f"{dataset}:cell_{i}" for i in range(len(records))])
        data = ad.AnnData(sparse.csr_matrix(matrix), obs=obs)
        data.var_names = [f"feature_{i}" for i in range(6)]
        data.var["gene_symbol"] = ["A", " A ", "B", "C", f"PRIVATE_{dataset}", ""]
        data.layers["counts"] = data.X.copy()
        path = tmp_path / f"{dataset}.h5ad"
        data.write_h5ad(path)
        setting["input"] = str(path)
        matrices[dataset] = matrix
    spec["metadata_directory"] = str(tmp_path / "frozen")
    spec["preprocessing"]["min_cells_per_group_celltype_context"] = 3
    spec["evaluation"]["velmeshev_splits"]["sensitivity_seeds"] = [20261106]
    spec["reference_models"]["pca"]["hvg"]["n"] = 3
    spec["reference_models"]["pca"]["components"] = 2
    config = tmp_path / "protocol.yaml"
    config.write_text(yaml.safe_dump(spec, sort_keys=False))
    asset = tmp_path / "gene vectors.npz"
    np.savez(asset, genes=np.array(["A", "B"]), embeddings=np.array([[1, .2], [.1, 1]], dtype=np.float32))
    return config, asset, matrices


def cli(script, *args):
    return subprocess.run([sys.executable, str(ROOT / {"07_prepare_pilot_protocol.py": "Common/scripts/02_data/prepare_pilot_protocol.py", "20_run_model.py": "LLM_pilot/scripts/02_embedding/run_model.py", "30_run_analysis.py": "LLM_pilot/scripts/02_embedding/run_analysis.py"}[script]), *map(str, args)],
                          cwd=ROOT, text=True, capture_output=True, timeout=120)


def test_frozen_cohort_and_original_library_after_gene_aggregation(protocol):
    config, _, matrices = protocol
    plan = ProtocolPlan(config, "velmeshev")
    assert plan.symbols == ["A", "B", "C"]
    assert len(plan.rows) == 108 and len(plan.groups) == 12
    assert "incomplete" not in set(plan.groups.group_id)
    reader = CommonGeneReader(CountReader(plan.input_path), plan.symbols, "gene_symbol")
    try:
        actual, library = reader.block_with_library(plan.rows[:4])
    finally:
        reader.close()
    original = matrices["velmeshev"][:4]
    expected = np.column_stack([original[:, :2].sum(1), original[:, 2], original[:, 3]])
    np.testing.assert_array_equal(actual.toarray(), expected)
    np.testing.assert_array_equal(library, original.sum(1))
    transformed = normalize_counts(actual, library_sizes=library).toarray()
    np.testing.assert_allclose(transformed, np.log1p(expected * 10000 / original.sum(1)[:, None]), rtol=1e-6)
    assert not np.allclose(transformed, normalize_counts(actual).toarray())


@pytest.mark.parametrize("condition", ["PP0", "PP1", "PP2"])
def test_projection_conditions_match_original_library_formula(protocol, condition):
    config, asset, matrices = protocol
    plan = ProtocolPlan(config, "velmeshev")
    _, transform = plan.projection_condition("genept", condition)
    source = CountReader(plan.input_path)
    before = hashlib.sha256(plan.input_path.read_bytes()).hexdigest()
    reader = CommonGeneReader(source, plan.symbols, "gene_symbol")
    try:
        result, genes, _ = run_gene_projection(reader, plan.rows[:4], asset, "genept", "gene_symbol",
                                              transform["pooling"], transform["normalization"], 2, 10000,
                                              cell_l2=transform["cell_l2"])
    finally:
        reader.close()
    original = matrices["velmeshev"][:4]
    common = np.column_stack([original[:, :2].sum(1), original[:, 2], original[:, 3]])
    expression = np.log1p(common * 10000 / original.sum(1)[:, None])
    expected = expression @ np.array([[1, .2], [.1, 1], [0, 0]])
    expected /= 3 if condition == "PP0" else expression.sum(1)[:, None]
    if condition == "PP2":
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(result, expected, rtol=2e-6)
    assert genes.supported_by_asset.tolist() == [True, True, False]
    assert hashlib.sha256(plan.input_path.read_bytes()).hexdigest() == before


def test_pca_test_cells_cannot_change_hvg_or_loading(protocol, tmp_path):
    config, _, _ = protocol
    plan = ProtocolPlan(config, "velmeshev")
    reader = CommonGeneReader(CountReader(plan.input_path), plan.symbols, "gene_symbol")
    try:
        raw, library = reader.block_with_library(plan.rows)
    finally:
        reader.close()
    x = normalize_counts(raw, library_sizes=library)
    split = plan.splits[0]
    fit_protocol_pca(x, plan.selected_meta, split, plan.spec, tmp_path / "first")
    changed = x.tolil()
    test = plan.selected_meta.group_id.isin(split["test"]).to_numpy()
    changed[test, 0] = 100000
    fit_protocol_pca(changed.tocsr(), plan.selected_meta, split, plan.spec, tmp_path / "second")
    with np.load(tmp_path / "first/transform.npz") as first, np.load(tmp_path / "second/transform.npz") as second:
        for key in first.files:
            np.testing.assert_allclose(first[key], second[key], atol=1e-7)
    fit = json.loads((tmp_path / "first/fit.json").read_text())
    assert not set(fit["train_groups"]) & set(fit["test_groups"])


def test_changed_config_and_frozen_artifacts_are_rejected(protocol):
    config, _, _ = protocol
    plan = ProtocolPlan(config, "velmeshev")
    genes = plan.metadata / "common_gene_symbols.tsv"
    genes.write_text(genes.read_text().replace("A", "WRONG"))
    with pytest.raises(ValueError, match="artifact changed"):
        ProtocolPlan(config, "velmeshev")
    config.write_text(config.read_text() + "\n# changed\n")
    with pytest.raises(ValueError, match="YAML differs"):
        ProtocolPlan(config, "velmeshev")


def test_overlapping_split_rejected_even_after_artifact_hash_update(protocol):
    config, _, _ = protocol
    plan = ProtocolPlan(config, "velmeshev")
    path = plan.metadata / "velmeshev_primary_splits.json"
    data = json.loads(path.read_text())
    data["splits"][0]["train"].append(data["splits"][0]["test"][0])
    path.write_text(json.dumps(data))
    manifest_path = plan.metadata / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifact_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="overlapping"):
        ProtocolPlan(config, "velmeshev")


def test_model_cli_and_primary_perez_pair_evaluation(protocol, tmp_path):
    config, asset, _ = protocol
    embedding = tmp_path / "PP2.h5ad"
    run = cli("20_run_model.py", "--protocol", config, "--dataset", "velmeshev", "--model", "genept",
              "--preprocessing-condition", "PP2", "--asset", asset, "--output", embedding)
    assert run.returncode == 0, run.stderr
    data = ad.read_h5ad(embedding)
    assert data.n_obs == 108
    np.testing.assert_allclose(np.linalg.norm(data.X, axis=1), 1, atol=1e-6)
    output = tmp_path / "pair analysis"
    run = cli("30_run_analysis.py", "--protocol", config, "--dataset", "dup15q", "--model", "genept", "--asset", asset, "--output", output)
    assert run.returncode == 0, run.stdout + run.stderr + ((output / 'logs/error.txt').read_text() if (output / 'logs/error.txt').exists() else "")
    metrics = pd.read_csv(output / "tables/within_split_metrics.tsv", sep="\t")
    assert len(metrics) == 27 and metrics.test_groups.eq(2).all()
    summary = json.loads((output / "metrics/evaluation.json").read_text())
    assert summary["primary_macro_within_split_auroc"] == pytest.approx(metrics.auroc.mean())
    assert summary["full_protocol_implemented"] is False
    assert (output / "report.md").is_file()


def test_pca_runner_fits_each_training_split(protocol, tmp_path):
    config, _, _ = protocol
    output = tmp_path / "pca analysis"
    run = cli("30_run_analysis.py", "--protocol", config, "--dataset", "velmeshev", "--model", "pca", "--output", output)
    assert run.returncode == 0, run.stdout + run.stderr + ((output / 'logs/error.txt').read_text() if (output / 'logs/error.txt').exists() else "")
    fits = list((output / "artifacts").glob("*/fit.json"))
    assert len(fits) == 6
    for path in fits:
        data = json.loads(path.read_text())
        assert not set(data["train_groups"]) & set(data["test_groups"])
    assert not (output / "embeddings/pca.h5ad").exists()


@pytest.mark.parametrize("extra", [["--pooling", "aa"], ["--max-cells", "4"], ["--seed=3"]])
def test_protocol_refuses_silent_cli_overrides(protocol, extra):
    config, _, _ = protocol
    run = cli("20_run_model.py", "--protocol", config, "--dataset", "velmeshev", "--model", "genept", "--plan-only", *extra)
    assert run.returncode != 0 and "Protocol owns" in run.stderr


def test_frozen_langcell_reuse_verifies_inputs_weights_and_selected_cells(protocol, tmp_path):
    config, _, _ = protocol
    plan = ProtocolPlan(config, "velmeshev")
    checkpoint = tmp_path / "checkpoint"
    hashes = {}
    for name in ["cell_bert/config.json", "cell_bert/pytorch_model.bin", "cell_proj.bin"]:
        path = checkpoint / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    source = tmp_path / "source.h5ad"
    values = np.random.default_rng(5).normal(size=(len(plan.obs), 256)).astype(np.float32)
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    data = ad.AnnData(values, obs=plan.obs.copy())
    data.obsm["X_langcell"] = values
    data.write_h5ad(source)
    pd.DataFrame({"ensembl_id": ["gene"], "in_vocabulary": [True]}).to_csv(source.with_suffix('.genes.tsv'),sep='\t',index=False)
    record = {"model": "langcell", "fit_scope": "frozen_no_target_training", "disease_labels_used": False,
              "normalization": "official_library_size_and_pretrained_gene_median_rank_tokenization",
              "max_tokens_including_CLS": 2048, "representation_output": "L2_normalized_projected_CLS",
              "embedding_dimension": 256, "checkpoint_sha256": hashes, "obsm_key": "X_langcell",
              "prepared_input_sha256": hashlib.sha256(plan.input_path.read_bytes()).hexdigest()}
    source.with_suffix('.run.json').write_text(json.dumps(record))
    target = tmp_path / 'reused.h5ad'
    actual, provenance = reuse_frozen_langcell(plan, source, target, checkpoint)
    np.testing.assert_array_equal(actual.X, values[plan.rows])
    assert actual.obs_names.equals(plan.selected_obs.index)
    assert provenance['encoder_reexecuted'] is False
    (checkpoint / 'cell_proj.bin').write_bytes(b'changed checkpoint')
    with pytest.raises(ValueError,match='checkpoint differs'):
        reuse_frozen_langcell(plan,source,tmp_path/'invalid.h5ad',checkpoint)
    assert not (tmp_path/'invalid.h5ad').exists()
