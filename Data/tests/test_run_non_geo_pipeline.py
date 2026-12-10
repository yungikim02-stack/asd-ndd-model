from pathlib import Path
import sys
import gzip
import zipfile
import json
import hashlib
import pytest

import anndata
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_non_geo_pipeline as run
from prepare_non_geo_sources import CSRCountWriter, standardize_obs
from gene_harmonization import load_reference_maps
from common_qc import QCConfig


def converted(tmp_path, parent="test", libraries=None):
    libraries = libraries or ["a", "b", "a"]
    meta = pd.DataFrame({"cell": ["c0", "c1", "c2"], "library": libraries})
    obs, _ = standardize_obs(meta, meta.cell.tolist(), parent, cell_column="cell", library_column="library")
    var = pd.DataFrame({"gene_symbol": ["A", "B"]}, index=["ENSG00000000001", "ENSG00000000002"])
    path = tmp_path / "converted.h5ad"
    writer = CSRCountWriter(path, obs, var, {"source_paths": ["synthetic"]})
    from scipy import sparse
    writer.append(sparse.csr_matrix([[1, 0], [0, 2], [3, 0]])); writer.finish()
    return {"source_id": parent, "parent_source_id": parent, "path": str(path)}


def test_standardized_qc_preserves_noncontiguous_count_rows_unknown_clinical(tmp_path):
    entry = converted(tmp_path); seen = []
    def processor(library, members, cache, reference, output, config):
        source, positions = members[0]; obs = cache[source][1]
        seen.append((library, positions.tolist(), obs.iloc[positions].source_row.tolist(), obs.iloc[positions].cell_id.tolist()))
        return {"status": "passed", "input_cells": len(positions), "kept_cells": len(positions), "library_id": library}
    disposition, rows = run.qc_converted_entry(entry, load_reference_maps(), QCConfig(), tmp_path / "qc", {}, processor=processor)
    assert seen[0][1:3] == ([0, 2], [0, 2])
    assert seen[1][1:3] == ([1], [1])
    assert disposition["source_input_rows"] == disposition["QC_source_rows"] == 3
    assert disposition["kept_cells"] == 3 and len(rows) == 2


def test_macnair_partial_origin_exclusion_accounts_every_original_row(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    entry = converted(tmp_path, "macnair2025_ms_validation", ["s2019_C1", "roche_sample1", "s2019_MS1"])
    def processor(library, members, cache, reference, output, config):
        assert "s2019_" not in library
        return {"status": "passed", "input_cells": len(members[0][1]), "kept_cells": 1}
    policy = {"macnair_validation_s2019": "prefer_original_schirmer_raw", "macnair_s2019_evidence": "synthetic capture audit"}
    result, _ = run.qc_converted_entry(entry, load_reference_maps(), QCConfig(), tmp_path / "qc", policy, processor=processor)
    assert result["source_input_rows"] == 3 and result["origin_excluded_rows"] == 2 and result["QC_source_rows"] == 1
    assert result["origin_audit_status"] == "resolved"
    audit = tmp_path / "metadata/non_geo_origin_exclusions_20261126/macnair2025_ms_validation.s2019.tsv.gz"
    assert len(pd.read_csv(audit, sep="\t")) == 2


def test_brainscope_origin_and_user_policy_gates_before_qc(tmp_path):
    folder = tmp_path / "brainscope"; folder.mkdir()
    entry_name = "snrna_expr_matrices/Velmeshev_et_al/sample-annotated_matrix.txt.gz"
    other = "snrna_expr_matrices/CMC/sample-annotated_matrix.txt.gz"
    with zipfile.ZipFile(folder / "snrna_expr_matrices.zip", "w") as archive:
        for name in [entry_name, other]:
            archive.writestr(name, gzip.compress(b"featurekey\tAstro\tAstro\nG0\t0\t1\n"))
    entry = {"source_id": "B", "parent_source_id": "brainscope", "path": str(tmp_path / "missing.h5ad"), "cohort": "Velmeshev_et_al", "entry": entry_name}
    policy = run.default_policy()
    result = run.origin_disposition(entry, policy, tmp_path)
    assert result["status"] == "excluded_duplicate_source" and result["origin_excluded_rows"] == 2
    entry.update(cohort="CMC", entry=other)
    policy["brainscope_qc_mode"] = "pending_user_decision"
    result = run.origin_disposition(entry, policy, tmp_path)
    assert result["status"] == "pending_user_capture_policy" and result["pending_rows"] == 2
    policy["brainscope_qc_mode"] = "raw_reference"
    result = run.origin_disposition(entry, policy, tmp_path)
    assert result["status"] == "excluded_source_scope" and result["reference_only_rows"] == 2
    policy["brainscope_qc_mode"] = "file_level_qc"
    assert run.origin_disposition(entry, policy, tmp_path) is None


def test_scrublet_failure_is_unresolved_not_success(tmp_path):
    entry = converted(tmp_path)
    def processor(library, members, cache, reference, output, config):
        return {"status": "excluded_scrublet_failure", "input_cells": len(members[0][1]), "kept_cells": 0}
    result, _ = run.qc_converted_entry(entry, load_reference_maps(), QCConfig(), tmp_path / "qc", {}, processor=processor)
    assert result["status"] == "unresolved_QC_failure" and result["QC_failed_libraries"] == 2


def test_hwang_reference_requires_physical_archive_hash_and_axis(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    raw = tmp_path / "raw"; folder = raw / "hwang2025_ptsd_mdd_zenodo"; folder.mkdir(parents=True)
    native = folder / "snRNA-seq.zip"
    with zipfile.ZipFile(native, "w") as archive:
        archive.writestr("RNA_cellnames.txt", "MS1-AAA\nMS2-CCC\n")
        archive.writestr("RNA_count_mat.npz", b"native-author-count-bytes")
    metadata = tmp_path / "metadata"; (metadata / "hwang_public_metadata").mkdir(parents=True)
    for name in ["hwang_public_metadata/Supp_Data_Table_1_Sample_metadata.txt", "hwang_complete_author_sample_aliases_20261126.tsv", "non_geo_capture_identity_audit_20261126.json"]:
        (metadata / name).write_text("test evidence\n")
    (metadata / "hwang_complete_clinical_join_20261126.json").write_text(json.dumps({"RNA_cells": 2, "RNA_cells_clinical_match": 2}))
    entry = {"source_id": "hwang2025_snrna", "parent_source_id": "hwang2025_snrna", "path": str(tmp_path / "never-converted.h5ad")}
    policy = run.default_policy()
    with pytest.raises(ValueError, match="completed physical reference"):
        run.origin_disposition(entry, policy, raw)
    proof = run.preserve_hwang_snrna_reference(raw, tmp_path / "reference/hwang_snrna")
    assert proof["complete"] and not proof["common_QC_applied"] and proof["RNA_cells"] == 2
    assert Path(proof["files"][0]["path"]).read_bytes() == native.read_bytes()
    assert proof["files"][0]["sha256_of_copied_bytes"] == hashlib.sha256(native.read_bytes()).hexdigest()
    result = run.origin_disposition(entry, policy, raw)
    assert result["status"] == "excluded_source_scope" and result["origin_audit_status"] == "resolved"
    assert result["source_input_rows"] == result["reference_only_rows"] == 2
    assert result["QC_source_rows"] == result["pending_rows"] == 0
    assert not Path(entry["path"]).exists()
    assert run.preserve_hwang_snrna_reference(raw, tmp_path / "reference/hwang_snrna") == proof
    Path(proof["files"][0]["path"]).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="no longer matches"):
        run.preserve_hwang_snrna_reference(raw, tmp_path / "reference/hwang_snrna")
