"""External-evidence-only gene selection; no patient matrices or labels."""
from importlib import util
from pathlib import Path
import hashlib
import json

import pandas as pd
import pytest


@pytest.fixture
def module():
    path = Path(__file__).resolve().parents[1] / "scripts/select_sysvi_disease_genes.py"
    spec = util.spec_from_file_location("external_disease_selector_test", path)
    result = util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def candidate_frame():
    return pd.DataFrame([
        {"class_label": "ASD", "class_index": 1, "gene_id": "g0", "weight": .9},
        {"class_label": "ASD", "class_index": 1, "gene_id": "g1", "weight": .8},
        {"class_label": "AD", "class_index": 3, "gene_id": "g0", "weight": .95},
        {"class_label": "AD", "class_index": 3, "gene_id": "g2", "weight": .7},
    ])


def snapshot(tmp_path, module):
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "raw").mkdir()
    raw = assets / "raw/example.json"
    raw.write_text("{}")
    nodes = pd.DataFrame([{"class_label": label, "class_index": i + 1,
                           "disease_id": f"D{i + 1}", "mapping_status": "fixture_exact"}
                          for i, label in enumerate(module.DISEASES)])
    edges = candidate_frame()
    edges["disease_id"] = edges.class_index.map(lambda i: f"D{i}")
    edges["relation"] = "external association"
    edges["datasource_scores"] = edges.weight.map(lambda x: json.dumps([{"id": "eva", "score": x}]))
    edges["raw_response"] = "raw/example.json"
    evidence = edges[["class_label", "class_index", "disease_id", "gene_id", "raw_response"]].copy()
    evidence["symbol"] = evidence.gene_id
    evidence["datasource_id"] = "eva"
    evidence["datasource_score"] = edges.weight
    evidence["evidence_type"] = "fixture human genetics"
    evidence["association_scope"] = "direct_only"
    nodes.to_csv(assets / "disease_nodes.tsv", sep="\t", index=False)
    edges.to_csv(assets / "disease_gene_edges.tsv", sep="\t", index=False)
    evidence.to_csv(assets / "disease_gene_evidence.tsv", sep="\t", index=False)
    common = tmp_path / "common.tsv"
    pd.DataFrame({"gene_id": ["g0", "g1", "g2"], "gene_index": [5, 2, 9]}).to_csv(common, sep="\t", index=False)
    manifest = {"complete": True, "source": "Open Targets Platform GraphQL",
                "patient_expression_read": False, "patient_differential_expression_read": False,
                "validation_or_test_data_used": False, "allowed_datasources": {"eva": "human genetics"},
                "files": {p.name: {"sha256": module._sha(p)} for p in assets.glob("*.tsv")},
                "raw_response_files": {"raw/example.json": {"sha256": module._sha(raw), "bytes": raw.stat().st_size}}}
    (assets / "manifest.json").write_text(json.dumps(manifest))
    return assets, common


def reseal(assets, module):
    p = assets / "manifest.json"
    manifest = json.loads(p.read_text())
    manifest["files"] = {p.name: {"sha256": module._sha(p)} for p in assets.glob("*.tsv")}
    p.write_text(json.dumps(manifest))


def test_round_robin_balances_diseases_and_deduplicates_overlap(module):
    result = module._balanced_round_robin(candidate_frame(), ["ASD", "MS", "AD"], 3)
    assert result.gene_id.tolist() == ["g0", "g2", "g1"]
    assert result.selection_class_label.tolist() == ["ASD", "AD", "ASD"]
    assert result.selection_disease_rank.tolist() == [1, 2, 2]
    assert result.selection_rank.tolist() == [1, 2, 3]


def test_order_is_input_order_independent_and_ties_use_gene_id(module):
    frame = candidate_frame()
    frame.weight = .5
    first = module._balanced_round_robin(frame, ["ASD", "AD"], 3)
    second = module._balanced_round_robin(frame.sample(frac=1, random_state=4), ["ASD", "AD"], 3)
    pd.testing.assert_frame_equal(first, second)
    assert first.gene_id.tolist() == ["g0", "g2", "g1"]


def test_insufficient_candidates_never_fill_with_hvg_or_unsupported_genes(module):
    with pytest.raises(ValueError, match="unsupported filling"):
        module._balanced_round_robin(candidate_frame(), ["ASD", "AD"], 4)


def test_public_selector_preserves_original_indices_evidence_and_cache(module, tmp_path):
    assets, common = snapshot(tmp_path, module)
    out = tmp_path / "selected"
    manifest = module.select_disease_genes(common, assets / "disease_gene_edges.tsv",
                                          assets / "disease_nodes.tsv", out, n_genes=3)
    frame = pd.read_csv(out / "disease_genes.tsv", sep="\t")
    assert frame.gene_id.tolist() == ["g0", "g2", "g1"]
    assert frame.gene_index.tolist() == [5, 9, 2]
    assert frame.source_gene_index.tolist() == [5, 9, 2]
    assert manifest["selected_genes"] == 3 and manifest["HVG_fill_used"] is False
    assert "MS" in manifest["unsupported_disease_classes"]
    assert manifest["patient_expression_read"] is False
    assert manifest["patient_differential_expression_read"] is False
    assert module.select_disease_genes(common, assets / "disease_gene_edges.tsv",
                                       assets / "disease_nodes.tsv", out, n_genes=3) == manifest
    with (out / "disease_genes.tsv").open("a") as stream:
        stream.write("changed")
    with pytest.raises(ValueError, match="artifact changed"):
        module.select_disease_genes(common, assets / "disease_gene_edges.tsv",
                                    assets / "disease_nodes.tsv", out, n_genes=3)


def test_indirect_associations_are_rejected_even_with_valid_file_hash(module, tmp_path):
    assets, _ = snapshot(tmp_path, module)
    path = assets / "disease_gene_evidence.tsv"
    frame = pd.read_csv(path, sep="\t")
    frame.loc[0, "association_scope"] = "indirect"
    frame.to_csv(path, sep="\t", index=False)
    reseal(assets, module)
    with pytest.raises(ValueError, match="Indirect disease"):
        module._validated_assets(assets / "disease_gene_edges.tsv", assets / "disease_nodes.tsv")


def test_edge_scores_must_match_original_allowed_datasource_evidence(module, tmp_path):
    assets, _ = snapshot(tmp_path, module)
    path = assets / "disease_gene_edges.tsv"
    frame = pd.read_csv(path, sep="\t")
    frame.loc[0, "weight"] = .91
    frame.to_csv(path, sep="\t", index=False)
    reseal(assets, module)
    with pytest.raises(ValueError, match="maximum original allowed source score"):
        module._validated_assets(assets / "disease_gene_edges.tsv", assets / "disease_nodes.tsv")


def test_patient_expression_snapshot_is_rejected(module, tmp_path):
    assets, _ = snapshot(tmp_path, module)
    path = assets / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["patient_expression_read"] = True
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="patient-derived"):
        module._validated_assets(assets / "disease_gene_edges.tsv", assets / "disease_nodes.tsv")
