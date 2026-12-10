import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gene_harmonization import load_reference_maps, harmonize_counts


def test_unique_ambiguous_unknown_version_ids_preserve_exact_counts(tmp_path):
    path = tmp_path / "map.tsv"
    path.write_text("gene_symbol\tensembl_id\thow\nA\tENSG00000000001\toriginal\nB\tENSG00000000002\toriginal\nAMB\tENSG00000000003\toriginal\nAMB\tENSG00000000004\toriginal\nMT-ND1\tENSG00000000005\toriginal\n")
    reference = load_reference_maps([path])
    var = pd.DataFrame({"feature_name": ["A", "A", "AMB", "NOVEL", "MT-ND1"]}, index=["ENSG00000000001.7", "A", "AMB", "NOVEL", "ENSG00000000005"])
    raw = sparse.csr_matrix([[1, 2, 3, 4, 5], [0, 6, 0, 7, 1]])
    counts, standard, mapping = harmonize_counts(raw, var, "test", reference)
    assert standard.index.tolist() == ["ENSG00000000001", "SYMBOL::AMB", "SYMBOL::NOVEL", "ENSG00000000005"]
    np.testing.assert_array_equal(counts.toarray(), [[3, 3, 4, 5], [6, 0, 7, 1]])
    assert mapping.id_mapping_status.tolist() == ["ensembl_version_stripped", "unique_symbol_reference", "ambiguous_symbol", "unmapped_symbol", "ensembl_id"]
    assert standard.mito.tolist() == [False, False, False, True]
    assert int(raw.sum()) == int(counts.sum())
    assert mapping.source_feature_index.tolist() == list(range(5))


def test_cellxgene_reference_and_case_sensitive_unknown(tmp_path):
    frame = pd.DataFrame({"feature_name": ["A", "MT-ND2"]}, index=["ENSG00000000001.2", "ENSG00000000006"])
    ref = load_reference_maps(feature_frames=frame)
    counts, var, _ = harmonize_counts(sparse.csr_matrix([[1, 2, 3]]), pd.DataFrame(index=["A", "a", "ENSG00000000006.1"]), "s", ref)
    assert var.index.tolist() == ["ENSG00000000001", "SYMBOL::a", "ENSG00000000006"]
    assert var.loc["ENSG00000000006", "symbol"] == "MT-ND2"
    assert var.loc["ENSG00000000006", "mito"]
    np.testing.assert_array_equal(counts.toarray(), [[1, 2, 3]])


def test_empty_reference_keeps_unknown_and_direct_gene_distinct():
    ref = load_reference_maps()
    raw = sparse.csr_matrix([[2, 3]])
    var = pd.DataFrame({"symbol": ["A", "A"]}, index=["ENSG00000000001", "ENSG00000000002"])
    result, standard, _ = harmonize_counts(raw, var, "s", ref)
    assert standard.index.tolist() == var.index.tolist()
    np.testing.assert_array_equal(result.toarray(), raw.toarray())


def test_conflicting_explicit_gene_ids_fail():
    var = pd.DataFrame({"gene_id": ["ENSG00000000002"]}, index=["ENSG00000000001"])
    with pytest.raises(ValueError, match="conflicting direct"):
        harmonize_counts(sparse.csr_matrix([[1]]), var, "s", load_reference_maps())


def test_source_symbol_index_preserved_with_explicit_id_and_empty_reference():
    var = pd.DataFrame({"gene_id": ["ENSG00000000001"]}, index=["SOURCE_SYMBOL"])
    _, standard, mapping = harmonize_counts(sparse.csr_matrix([[2]]), var, "s", load_reference_maps())
    assert standard.index.tolist() == ["ENSG00000000001"]
    assert standard.symbol.tolist() == ["SOURCE_SYMBOL"]
    assert mapping.source_feature_id.tolist() == ["SOURCE_SYMBOL"]


def test_fractional_data_fails_before_aggregation():
    with pytest.raises(ValueError, match="non-integer"):
        harmonize_counts(sparse.csr_matrix([[.5, .5]]), pd.DataFrame(index=["A", "A"]), "s", load_reference_maps())
