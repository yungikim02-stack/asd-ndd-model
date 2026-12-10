"""Offline checks for description provenance, graph identity, and cache integrity."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from biobert_graph_contrastive.priors import (
    encode_descriptions,
    load_curated_edges,
    load_feature_cache,
    load_node_tsv,
    save_feature_cache,
)


def write_tsv(tmp_path, text, name="input.tsv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_node_table_preserves_gene_order_and_supplied_text(tmp_path):
    path = write_tsv(
        tmp_path,
        "\ufeffgene_id\tdescription\tcurator\n"
        "G2\tReceptor in a synapse.\tA\nG1\t Kinase protein. \tB\n",
    )
    assert load_node_tsv(path) == (
        ["G2", "G1"], ["Receptor in a synapse.", "Kinase protein."],
    )


@pytest.mark.parametrize("content, message", [
    ("gene_id\tdescription\nG1\ttext\nG1\tother\n", "Duplicate gene ID"),
    ("gene_id\tdescription\nG1\t \n", "nonempty"),
    ("gene_id\tdescription\n\ttext\n", "nonempty"),
    ("gene_id\tdescription\n", "must not be empty"),
    ("gene_id\twrong\nG1\ttext\n", "must contain columns"),
    ("gene_id\tdescription\tdescription\nG1\ta\tb\n", "duplicate TSV"),
    ("gene_id\tdescription\nG1\ta\textra\n", "malformed TSV"),
])
def test_node_table_rejects_ambiguous_or_missing_inputs(tmp_path, content, message):
    with pytest.raises(ValueError, match=message):
        load_node_tsv(write_tsv(tmp_path, content))


def test_curated_edges_canonicalize_by_node_order_and_preserve_evidence(tmp_path):
    path = write_tsv(tmp_path,
        "source\ttarget\tweight\tevidence\tsource_db\n"
        "G1\tG2\t0.4\tfirst record\tDB1\n"
        "G2\tG1\t0.8\tsecond record\tDB2\n"
        "G3\tG2\t0.9\tthird record\tDB3\n")
    edges, weights, audit = load_curated_edges(path, ["G2", "G1", "G3"])
    assert edges.dtype == torch.long
    assert edges.tolist() == [[0, 0], [1, 2]]
    assert weights.dtype == torch.float32
    torch.testing.assert_close(weights, torch.tensor([0.8, 0.9]))
    assert audit["input_rows"] == 3
    assert audit["output_edges"] == 2
    assert audit["duplicate_rows"] == 1
    assert audit["duplicate_policy"] == "maximum_weight"
    assert audit["evidence"][0]["source"] == "G2"
    assert audit["evidence"][0]["records"][0]["fields"]["evidence"] == "first record"
    assert audit["evidence"][0]["records"][1]["fields"]["source_db"] == "DB2"


def test_unweighted_and_empty_curated_graphs(tmp_path):
    path = write_tsv(tmp_path, "source\ttarget\nB\tA\n")
    edges, weights, _ = load_curated_edges(path, ["A", "B"])
    assert edges.tolist() == [[0], [1]]
    assert weights.tolist() == [1.0]
    path.write_text("source\ttarget\n")
    edges, weights, audit = load_curated_edges(path, ["A", "B"])
    assert tuple(edges.shape) == (2, 0)
    assert tuple(weights.shape) == (0,)
    assert audit["evidence"] == []


@pytest.mark.parametrize("row, message", [
    ("A\tUNKNOWN\t1", "unknown gene IDs"),
    ("\tB\t1", "unknown gene IDs"),
    ("A\tA\t1", "self edge"),
    ("A\tB\t-1", "positive and finite"),
    ("A\tB\t0", "positive and finite"),
    ("A\tB\tnan", "positive and finite"),
    ("A\tB\tinf", "positive and finite"),
    ("A\tB\t1e99", "positive and finite"),
    ("A\tB\t1e-99", "positive and finite"),
    ("A\tB\t", "invalid edge weight"),
    ("A\tB\tbad", "invalid edge weight"),
])
def test_curated_graph_rejects_invalid_rows(tmp_path, row, message):
    path = write_tsv(tmp_path, "source\ttarget\tweight\n" + row + "\n")
    with pytest.raises(ValueError, match=message):
        load_curated_edges(path, ["A", "B"])


def test_curated_graph_rejects_duplicate_node_universe(tmp_path):
    path = write_tsv(tmp_path, "source\ttarget\nA\tB\n")
    with pytest.raises(ValueError, match="Duplicate gene ID"):
        load_curated_edges(path, ["A", "A", "B"])


@pytest.fixture
def feature_cache(tmp_path):
    path = tmp_path / "features.npz"
    genes = ["B", "A", "C"]
    embeddings = np.arange(12, dtype=np.float32).reshape(3, 4)
    metadata = {"source": "supplied descriptions", "generated_text": False}
    save_feature_cache(path, genes, embeddings, metadata)
    return path, genes, embeddings, metadata


def test_feature_cache_roundtrip_is_ordered_float32_and_pickle_free(feature_cache):
    path, genes, embeddings, metadata = feature_cache
    loaded_genes, loaded_embeddings, loaded_metadata = load_feature_cache(path)
    assert loaded_genes == genes
    assert loaded_embeddings.dtype == np.float32
    np.testing.assert_array_equal(loaded_embeddings, embeddings)
    assert loaded_metadata == metadata
    with np.load(path, allow_pickle=False) as archive:
        assert archive["gene_ids"].dtype.kind == "U"
        assert archive["gene_ids"].tolist() == genes
    manifest = json.loads(path.with_suffix(".json").read_text())
    assert manifest["gene_ids"] == genes
    assert len(manifest["gene_order_sha256"]) == 64
    assert len(manifest["embeddings_sha256"]) == 64


@pytest.mark.parametrize("corruption, message", [
    ("order", "gene order/count mismatch"),
    ("values", "embedding checksum mismatch"),
    ("shape", "embedding shape/dtype mismatch"),
    ("gene_checksum", "gene order checksum mismatch"),
    ("metadata", "metadata checksum mismatch"),
    ("dtype", "stored as float32"),
])
def test_feature_cache_rejects_corruption(feature_cache, corruption, message):
    path, genes, embeddings, _ = feature_cache
    manifest_path = path.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text())
    if corruption == "order":
        np.savez(path, gene_ids=np.asarray(genes[::-1]), embeddings=embeddings)
    elif corruption == "values":
        np.savez(path, gene_ids=np.asarray(genes), embeddings=embeddings + 1)
    elif corruption == "shape":
        np.savez(path, gene_ids=np.asarray(genes), embeddings=embeddings[:, :2])
    elif corruption == "gene_checksum":
        manifest["gene_order_sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest))
    elif corruption == "metadata":
        manifest["metadata"]["source"] = "changed source"
        manifest_path.write_text(json.dumps(manifest))
    elif corruption == "dtype":
        np.savez(path, gene_ids=np.asarray(genes), embeddings=embeddings.astype(np.float64))
    with pytest.raises(ValueError, match=message):
        load_feature_cache(path)


def test_feature_cache_refuses_object_arrays(feature_cache):
    path, genes, embeddings, _ = feature_cache
    np.savez(path, gene_ids=np.asarray(genes, dtype=object), embeddings=embeddings)
    with pytest.raises(ValueError, match="Object arrays cannot be loaded"):
        load_feature_cache(path)


@pytest.mark.parametrize("genes, array, metadata, message", [
    (["A", "A"], np.zeros((2, 4)), {}, "Duplicate gene ID"),
    (["A", "B"], np.zeros((1, 4)), {}, "Embeddings must have shape"),
    (["A"], np.full((1, 4), np.nan), {}, "finite float32"),
    (["A"], np.full((1, 4), np.inf), {}, "finite float32"),
    (["A"], np.zeros((1, 4)), {"gene_order_sha256": "wrong"}, "Metadata gene order"),
    (["A"], np.zeros((1, 4)), {"gene_count": 2}, "Metadata gene_count"),
    (["A"], np.zeros((1, 4)), {"value": float("nan")}, "finite JSON"),
])
def test_feature_cache_rejects_invalid_inputs(tmp_path, genes, array, metadata, message):
    with pytest.raises(ValueError, match=message):
        save_feature_cache(tmp_path / "features.npz", genes, array, metadata)


def fake_encoder(monkeypatch, nonfinite=False):
    import transformers

    class Tokenizer:
        def __call__(self, texts, **options):
            assert options == {
                "padding": True, "truncation": True,
                "max_length": 16, "return_tensors": "pt",
            }
            sequences = [{"short text": [1, 3], "long text": [2, 6, 10]}[text] for text in texts]
            width = max(map(len, sequences))
            ids = [tokens + [999] * (width - len(tokens)) for tokens in sequences]
            masks = [[1] * len(tokens) + [0] * (width - len(tokens)) for tokens in sequences]
            return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(masks)}

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))
            self.config = SimpleNamespace(hidden_size=768, _commit_hash="local-test")

        def forward(self, input_ids, attention_mask):
            assert not self.training
            assert not any(parameter.requires_grad for parameter in self.parameters())
            assert torch.is_inference_mode_enabled()
            hidden = input_ids.float().unsqueeze(-1).expand(-1, -1, 768) * self.scale
            if nonfinite:
                hidden = hidden * float("inf")
            return SimpleNamespace(last_hidden_state=hidden)

    encoder = Encoder()
    loads = []

    def load_tokenizer(location, **options):
        loads.append(("tokenizer", location, options))
        return Tokenizer()

    def load_model(location, **options):
        loads.append(("model", location, options))
        return encoder

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", load_model)
    return encoder, loads


def test_encoder_freezes_model_masks_padding_and_keeps_gene_order(monkeypatch):
    encoder, loads = fake_encoder(monkeypatch)
    embeddings, provenance = encode_descriptions(
        ["Z", "A"], ["short text", "long text"], "fake-local-model",
        revision="pinned", batch_size=2, max_length=16, local_files_only=True,
    )
    assert embeddings.shape == (2, 768)
    assert embeddings.dtype == np.float32
    np.testing.assert_array_equal(embeddings[0], np.full(768, 2, dtype=np.float32))
    np.testing.assert_array_equal(embeddings[1], np.full(768, 6, dtype=np.float32))
    assert loads == [
        ("tokenizer", "fake-local-model", {"do_lower_case": False, "revision": "pinned", "local_files_only": True}),
        ("model", "fake-local-model", {"revision": "pinned", "local_files_only": True}),
    ]
    assert provenance["frozen"] and provenance["eval_mode"]
    assert not provenance["generated_text"]
    assert provenance["revision"] == "pinned"
    assert provenance["resolved_revision"] == "local-test"
    assert not encoder.scale.requires_grad


def test_encoder_rejects_nonfinite_features(monkeypatch):
    fake_encoder(monkeypatch, nonfinite=True)
    with pytest.raises(ValueError, match="nonfinite node features"):
        encode_descriptions(["A"], ["short text"], max_length=16, local_files_only=True)


@pytest.mark.parametrize("genes, descriptions, options, message", [
    (["A", "A"], ["x", "y"], {}, "Duplicate gene ID"),
    (["A"], [" "], {}, "nonempty description"),
    (["A", "B"], ["x"], {}, "same length"),
    ([], [], {}, "must not be empty"),
    (["A"], ["x"], {"batch_size": 0}, "batch_size"),
    (["A"], ["x"], {"max_length": 1}, "max_length"),
])
def test_invalid_description_inputs_fail_before_loading(monkeypatch, genes, descriptions, options, message):
    _, loads = fake_encoder(monkeypatch)
    with pytest.raises(ValueError, match=message):
        encode_descriptions(genes, descriptions, local_files_only=True, **options)
    assert loads == []


def test_encoding_against_constructed_local_hf_model_without_network(tmp_path, monkeypatch):
    """An actual HF load/forward; random local weights are test fixtures only."""
    transformers = pytest.importorskip("transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    model_path = tmp_path / "local_bert"
    model_path.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "kinase", "protein", "synapse", "receptor"]
    (model_path / "vocab.txt").write_text("\n".join(vocab) + "\n")
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(model_path / "vocab.txt"), do_lower_case=False)
    tokenizer.save_pretrained(model_path)
    configuration = transformers.BertConfig(
        vocab_size=len(vocab), hidden_size=768, num_hidden_layers=1,
        num_attention_heads=12, intermediate_size=32, max_position_embeddings=32,
        hidden_dropout_prob=0.5, attention_probs_dropout_prob=0.5,
    )
    prior_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3)
            model = transformers.BertModel(configuration)
        model.save_pretrained(model_path, safe_serialization=False)
        descriptions = ["kinase protein", "receptor", "synapse receptor protein"]
        features, metadata = encode_descriptions(
            ["G2", "G1", "G3"], descriptions, model_path,
            batch_size=2, max_length=16, local_files_only=True,
        )
        model.eval()
        tokens = tokenizer(descriptions, padding=True, truncation=True, max_length=16, return_tensors="pt")
        with torch.inference_mode():
            mask = tokens["attention_mask"].unsqueeze(-1)
            expected = (model(**tokens).last_hidden_state * mask).sum(1) / mask.sum(1)
        np.testing.assert_allclose(features, expected.numpy(), rtol=1e-5, atol=1e-6)
        repeated, _ = encode_descriptions(
            ["G2", "G1", "G3"], descriptions, model_path,
            batch_size=1, max_length=16, local_files_only=True,
        )
        np.testing.assert_allclose(features, repeated, rtol=1e-5, atol=1e-6)
        assert features.shape == (3, 768)
        assert metadata["local_files_only"]
        assert metadata["model_class"] == "BertModel"
    finally:
        torch.set_num_threads(prior_threads)
