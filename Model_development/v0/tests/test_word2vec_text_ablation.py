"""Small binary fixtures verify classic Word2Vec pooling and cache integrity."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest


MODULE = Path(__file__).resolve().parents[1] / "src/text_encoder_ablation/word2vec_features.py"
SPEC = importlib.util.spec_from_file_location("word2vec_text_ablation_fixture", MODULE)
word2vec = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = word2vec
SPEC.loader.exec_module(word2vec)


def binary_checkpoint(path, entries, newline=True):
    dim = len(entries[0][1])
    with path.open("wb") as handle:
        handle.write(f"{len(entries)} {dim}\n".encode())
        for token, vector in entries:
            handle.write(token.encode("utf-8") + b" ")
            handle.write(np.asarray(vector, dtype="<f4").tobytes())
            if newline:
                handle.write(b"\n")
    return path


def checkpoint(tmp_path, newline=True):
    return binary_checkpoint(tmp_path / "fixture.bin", [
        ("gene", [1, 0]), ("protein", [0, 2]), ("IL-6", [4, 0]),
        ("unused", [-1, 3]), ("β-catenin", [2, 2])], newline=newline)


def nodes(path, descriptions, available):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["gene_id", "description", "description_available"])
        for i, (text, flag) in enumerate(zip(descriptions, available)):
            writer.writerow([f"g{i}", text, flag])
    return path


def test_exact_then_lowercase_mean_keeps_occurrence_weights_and_reports_oov(tmp_path):
    path = checkpoint(tmp_path)
    features, metadata = word2vec.encode_word2vec_descriptions(
        ["gA", "gB", "gC"], ["  Gene protein protein MISSING  ", "ENSG99999999999", "IL-6 β-catenin"],
        path, description_available=[True, False, True], expected_dimension=2)
    np.testing.assert_allclose(features, [[1 / 3, 4 / 3], [1, 0], [3, 1]])
    assert features.dtype == np.float32
    assert metadata["gene_count"] == 3 and metadata["all_genes_retained"]
    assert metadata["descriptions_sha256"] == word2vec._object_sha256(
        ["  Gene protein protein MISSING  ", "ENSG99999999999", "IL-6 β-catenin"])
    total = metadata["coverage"]["all_genes"]
    assert total["total_token_occurrences"] == 7
    assert total["matched_token_occurrences"] == 5
    assert total["oov_token_occurrences"] == 2
    assert total["unique_tokens"] == 6 and total["unique_matched_tokens"] == 4
    assert total["lowercase_fallback_occurrences"] == 1
    assert total["all_oov_gene_count"] == 1
    assert metadata["coverage"]["identifier_only"]["all_oov_gene_count"] == 1
    assert metadata["coverage"]["functional_description"]["gene_count"] == 2
    assert metadata["per_gene_coverage"][0]["exact_case_match_count"] == 2
    assert metadata["per_gene_coverage"][1]["all_oov_fallback"] is True
    assert metadata["padding"] == "none_native_dimensions"
    assert metadata["random_gene_id_embeddings"] is False


def test_shared_gene_fallback_is_same_for_unknown_ids_and_punctuation(tmp_path):
    values, metadata = word2vec.encode_word2vec_descriptions(
        ["g1", "g2", "g3"], ["ENSG99999999999", "ANOTHERUNKNOWN", "!!!"], checkpoint(tmp_path))
    np.testing.assert_array_equal(values, [[1, 0], [1, 0], [1, 0]])
    assert metadata["coverage"]["all_genes"]["all_oov_gene_count"] == 3
    assert metadata["coverage"]["all_genes"]["empty_token_gene_count"] == 1


@pytest.mark.parametrize("newline", [False, True])
def test_full_vocabulary_scan_retains_only_requested_words(tmp_path, newline):
    selected, metadata = word2vec.load_required_word2vec_vectors(
        checkpoint(tmp_path, newline), {"gene", "absent"}, expected_dimension=2)
    assert list(selected) == ["gene"]
    assert metadata["vocabulary_size"] == 5
    assert metadata["retained_vocabulary_size"] == 1
    assert metadata["full_vocabulary_scanned"] and not metadata["vocabulary_truncated"]


def test_exact_case_beats_lowercase_and_lowercase_can_be_disabled(tmp_path):
    path = binary_checkpoint(tmp_path / "cases.bin", [("gene", [1, 0]), ("Gene", [0, 1])])
    result, _ = word2vec.encode_word2vec_descriptions(["a", "b"], ["Gene", "GENE"], path)
    np.testing.assert_array_equal(result, [[0, 1], [1, 0]])
    _, metadata = word2vec.encode_word2vec_descriptions(["a"], ["GENE"], path, lowercase_fallback=False)
    assert metadata["coverage"]["all_genes"]["matched_token_occurrences"] == 0
    assert metadata["coverage"]["all_genes"]["all_oov_gene_count"] == 1


def test_tokenization_preserves_biomedical_internal_punctuation():
    assert word2vec.tokenize_description("IL-6 (β-catenin), alpha/beta 3.14 Gene_ID") == [
        "IL-6", "β-catenin", "alpha/beta", "3.14", "Gene_ID"]


@pytest.mark.parametrize("kind", ["truncated", "trailing", "wrong_dimension", "nonfinite", "duplicate", "missing_gene"])
def test_invalid_checkpoints_raise_without_silent_replacements(tmp_path, kind):
    path = checkpoint(tmp_path)
    kwargs = {}
    if kind == "truncated":
        path.write_bytes(path.read_bytes()[:-5])
        error = "Truncated"
    elif kind == "trailing":
        path.write_bytes(path.read_bytes() + b"junk")
        error = "Unexpected bytes"
    elif kind == "wrong_dimension":
        kwargs["expected_dimension"] = 200
        error = "Expected 200"
    elif kind == "nonfinite":
        binary_checkpoint(path, [("gene", [np.nan, 0])])
        error = "Nonfinite"
    elif kind == "duplicate":
        binary_checkpoint(path, [("gene", [1, 0]), ("gene", [2, 0])])
        error = "Duplicate required"
    else:
        binary_checkpoint(path, [("protein", [0, 2])])
        error = "pretrained 'gene'"
    with pytest.raises(ValueError, match=error):
        word2vec.encode_word2vec_descriptions(["g"], ["gene"], path, **kwargs)


def test_checksum_mismatch_is_checked_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(word2vec, "load_required_word2vec_vectors", lambda *a, **k: pytest.fail("must not load"))
    with pytest.raises(ValueError, match="sha256 mismatch"):
        word2vec.encode_word2vec_descriptions(["g"], ["gene"], checkpoint(tmp_path), checkpoint_sha256="bad")


def test_native_cache_resumes_exact_inputs_and_checks_audit_integrity(tmp_path, monkeypatch):
    source = nodes(tmp_path / "nodes.tsv", ["  gene protein  ", "UNKNOWN"], [True, False])
    model = checkpoint(tmp_path)
    output = tmp_path / "cache"
    genes, first, metadata = word2vec.prepare_word2vec_features(
        source, output, model, expected_gene_count=2, expected_dimension=2)
    assert genes == ["g0", "g1"]
    np.testing.assert_array_equal(first, [[.5, 1], [1, 0]])
    marker = json.loads((output / "manifest.json").read_text())
    assert marker["complete"] is True
    assert marker["features_sha256"] == hashlib.sha256((output / "native_features.npy").read_bytes()).hexdigest()
    assert metadata["descriptions_sha256"] == word2vec._object_sha256(["  gene protein  ", "UNKNOWN"])
    with (output / "token_coverage.tsv").open() as handle:
        audit = list(csv.DictReader(handle, delimiter="\t"))
    assert [row["gene_id"] for row in audit] == genes
    assert audit[1]["all_oov_fallback"] == "True"
    monkeypatch.setattr(word2vec, "encode_word2vec_descriptions", lambda *a, **k: pytest.fail("must resume"))
    _, second, again = word2vec.prepare_word2vec_features(
        source, output, model, expected_gene_count=2, expected_dimension=2)
    np.testing.assert_array_equal(second, first)
    assert isinstance(second, np.memmap) and again == metadata
    (output / "token_coverage.tsv").write_text("tampered")
    with pytest.raises(ValueError, match="output changed"):
        word2vec.prepare_word2vec_features(source, output, model, expected_gene_count=2, expected_dimension=2)


def test_cache_binding_rejects_source_edits_and_reordered_genes(tmp_path):
    source = nodes(tmp_path / "nodes.tsv", ["gene", "protein"], [True, False])
    model, output = checkpoint(tmp_path), tmp_path / "cache"
    word2vec.prepare_word2vec_features(source, output, model, expected_gene_count=2, expected_dimension=2)
    source.write_text(source.read_text().replace("g0\tgene", "g0\tGene"))
    with pytest.raises(ValueError, match="binding changed"):
        word2vec.prepare_word2vec_features(source, output, model, expected_gene_count=2, expected_dimension=2)


def test_duplicate_ids_and_misaligned_groups_rejected(tmp_path):
    with pytest.raises(ValueError, match="Duplicate gene"):
        word2vec.encode_word2vec_descriptions(["same", "same"], ["gene", "protein"], checkpoint(tmp_path))
    with pytest.raises(ValueError, match="one boolean"):
        word2vec.encode_word2vec_descriptions(["g"], ["gene"], checkpoint(tmp_path), description_available=["False"])
    source = nodes(tmp_path / "nodes.tsv", ["gene"], [True])
    with pytest.raises(ValueError, match="Expected 78414 genes"):
        word2vec.prepare_word2vec_features(source, tmp_path / "cache", checkpoint(tmp_path))
