"""Corrected RNA identity, gene matching and frozen-prior safeguards."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scvi3000_comparison.data import prepare, align_gene_indices, normalize_metadata


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value))


def fixture(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    canonical = ("C", "A", "D", "B")
    wanted = ("A", "B", "C")
    v4_genes = ("B", "C", "A", "D")
    x = np.arange(36, dtype=np.float32).reshape(12, 3) / 10 + .1
    np.save(source / "x.npy", x)
    labels = np.tile([0, 1, 2], 4)
    split = ["train"] * 6 + ["val"] * 3 + ["test"] * 3
    metadata = pd.DataFrame(dict(cell_id=[f"cell{i}" for i in range(12)],
        donor_id=[f"D{i}" for i in range(12)], dataset=["one"] * 12,
        broad_cell_type=["IT"] * 12, coarse_region=["PFC"] * 12,
        model_split=split, class_index=labels, diagnosis=labels,
        diagnosis_label=np.asarray(["Control", "ASD", "Dup15q"])[labels],
        corrected_source_row=np.arange(12) + 10,
        source_row=np.arange(12) + 10, supervised_eligible=True, supcon_eligible=True))
    metadata.to_csv(source / "metadata.tsv", sep="\t", index=False)
    pd.DataFrame({"gene_id": wanted}).to_csv(source / "genes.tsv", sep="\t", index=False)
    (source / "original_genes.txt").write_text("\n".join(wanted) + "\n")
    pd.DataFrame({"gene_id": canonical}).to_csv(source / "nodes.tsv", sep="\t", index=False)
    pd.DataFrame({"gene_id": v4_genes}).to_csv(source / "v4_genes.tsv", sep="\t", index=False)
    pd.DataFrame({"class_label": ["Other", "Dup15q", "ASD"], "class_index": [1, 2, 3]}).to_csv(
        source / "disease_table.tsv", sep="\t", index=False)
    original_outputs = {}
    for filename in ("x.npy", "metadata.tsv", "genes.tsv"):
        path = source / filename
        stat = path.stat()
        original_outputs[filename] = dict(path=str(path.resolve()), bytes=stat.st_size,
            mtime_ns=stat.st_mtime_ns, inode=stat.st_ino, sha256=_sha(path))
    _write_json(source / "prepared_manifest.json", dict(complete=True, input_mode="hjl_scvi_corrected",
        cells=12, selected_genes=3, outputs=original_outputs,
        corrected_input_audit=dict(retained_cell_ids_explicitly_mapped=True,
                                   additional_normalization=False, source_rows=22),
        sysvi_coordinates_used=False, raw_rna_used_for_model_input=False))
    _write_json(source / "correction_meta.json", {"method": "scvi"})
    (source / "correction_code.py").write_text("# fixture: precomputed corrected log expression\n")
    sources = dict(x=source / "x.npy", metadata=source / "metadata.tsv",
        genes=source / "genes.tsv", prepared_manifest=source / "prepared_manifest.json",
        original_genes=source / "original_genes.txt", correction_metadata=source / "correction_meta.json",
        correction_code=source / "correction_code.py", canonical_genes=source / "nodes.tsv",
        disease_table=source / "disease_table.tsv", v4_genes=source / "v4_genes.tsv")
    for v in range(5):
        key = f"v{v}"
        full = np.arange(4 * 128, dtype=np.float32).reshape(4, 128) + v
        if v == 0:
            path = source / "v0_prior.npz"
            np.savez(path, gene_ids=np.asarray(canonical), embeddings=full)
            sources["v0_prior"] = path
            hashes = {path.name: _sha(path)}
        else:
            gene = source / f"{key}_gene.npy"
            disease = source / f"{key}_disease.npy"
            np.save(gene, full)
            np.save(disease, np.arange((2 if v == 4 else 3) * 128,
                                      dtype=np.float32).reshape(-1, 128) + 100 * v)
            sources[f"{key}_gene"] = gene
            sources[f"{key}_disease"] = disease
            hashes = {gene.name: _sha(gene), disease.name: _sha(disease)}
        manifest = source / f"{key}_manifest.json"
        _write_json(manifest, dict(complete=True, patient_diagnoses_used=False,
            patient_expression_used=False, outputs_sha256=hashes))
        sources[f"{key}_manifest"] = manifest
    config = dict(expected_cells=12, expected_donors=12, n_genes=3,
        expected_split_donors={"train": 6, "val": 3, "test": 3},
        sources={key: str(path) for key, path in sources.items()})
    return config, sources, x


def test_exact_corrected_values_gene_mapping_and_disease_rows(tmp_path):
    config, sources, x = fixture(tmp_path)
    result = prepare(tmp_path, tmp_path / "study", config)
    np.testing.assert_array_equal(result["x"], x)
    assert not result["x"].flags.writeable
    assert result["genes"] == ("A", "B", "C")
    assert result["metadata"].diagnosis.iloc[:3].tolist() == ["Control", "ASD", "Dup15q"]
    np.testing.assert_array_equal(result["metadata"].master_row, np.arange(12))
    for version in ["v0", "v1", "v2", "v3"]:
        assert result["priors"][version]["source_gene_indices"].tolist() == [1, 3, 0]
    assert result["priors"]["v4"]["source_gene_indices"].tolist() == [2, 0, 1]
    assert result["priors"]["v0"]["disease"] is None
    np.testing.assert_array_equal(result["priors"]["v1"]["disease"],
                                  np.load(sources["v1_disease"])[[2, 1]])
    assert result["provenance"]["sysvi_coordinates_used"] is False
    assert result["provenance"]["old_standardized_readouts_used"] is False
    assert "no_additional_log_or_library_normalization" in result["provenance"]
    again = prepare(tmp_path, tmp_path / "study", config)
    assert result["binding"] == again["binding"]


def test_source_mutation_and_prepared_snapshot_mutation_rejected(tmp_path):
    config, sources, x = fixture(tmp_path)
    result = prepare(tmp_path, tmp_path / "study", config)
    target = result["output"] / "priors/v1/gene_embeddings.npy"
    changed = np.load(target)
    changed[0, 0] += 1
    np.save(target, changed)
    with pytest.raises(ValueError, match="snapshot changed"):
        prepare(tmp_path, tmp_path / "study", config)


def test_changed_prior_hash_and_missing_gene_rejected(tmp_path):
    config, sources, _ = fixture(tmp_path)
    gene = np.load(sources["v2_gene"])
    gene[0, 0] += 1
    np.save(sources["v2_gene"], gene)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        prepare(tmp_path, tmp_path / "study", config)
    with pytest.raises(ValueError, match="Missing exact"):
        align_gene_indices(["absent"], ["A", "B"])
    with pytest.raises(ValueError, match="unique"):
        align_gene_indices(["A", "A"], ["A", "B"])


def test_original_gene_order_and_nonnegative_corrected_input_required(tmp_path):
    config, sources, x = fixture(tmp_path)
    Path(sources["original_genes"]).write_text("B\nA\nC\n")
    with pytest.raises(ValueError, match="gene order changed"):
        prepare(tmp_path, tmp_path / "study", config)
    Path(sources["original_genes"]).write_text("A\nB\nC\n")
    x[0, 0] = -1
    np.save(sources["x"], x)
    record = json.loads(Path(sources["prepared_manifest"]).read_text())
    path = Path(sources["x"])
    stat = path.stat()
    record["outputs"]["x.npy"] = dict(path=str(path.resolve()), bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns, inode=stat.st_ino, sha256=_sha(path))
    _write_json(sources["prepared_manifest"], record)
    with pytest.raises(ValueError, match="nonnegative"):
        prepare(tmp_path, tmp_path / "study", config)


def test_donor_leakage_and_inconsistent_diagnosis_rejected(tmp_path):
    config, sources, _ = fixture(tmp_path)
    metadata = pd.read_csv(sources["metadata"], sep="\t")
    metadata.loc[6, "donor_id"] = metadata.donor_id.iloc[0]
    with pytest.raises(ValueError, match="Donor split leakage"):
        normalize_metadata(metadata, config)
    metadata = pd.read_csv(sources["metadata"], sep="\t")
    metadata.loc[0, "diagnosis_label"] = "ASD"
    with pytest.raises(ValueError, match="label and class"):
        normalize_metadata(metadata, config)


def test_prior_using_patient_expression_is_rejected(tmp_path):
    config, sources, _ = fixture(tmp_path)
    record = json.loads(Path(sources["v4_manifest"]).read_text())
    record["patient_expression_used"] = True
    _write_json(sources["v4_manifest"], record)
    with pytest.raises(ValueError, match="must not use patient"):
        prepare(tmp_path, tmp_path / "study", config)
