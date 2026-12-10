"""Small CPU-only tests; no real LangCell assets or model inference are used."""

from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biobert_graph_contrastive.priors import load_feature_cache
from text_encoder_ablation import langcell_features as module


class TinyTokenizer:
    def __init__(self):
        self.seen = []

    def __call__(self, texts, *, padding, truncation, max_length, return_tensors):
        assert padding and truncation and max_length == 256 and return_tensors == "pt"
        self.seen.extend(texts)
        ids = torch.tensor([[sum(t.encode("utf-8")) % 97 + 1, 2] for t in texts])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class TinyTextModel(nn.Module):
    def __init__(self, bad_output=False):
        super().__init__()
        self.unused = nn.Parameter(torch.ones(1))
        self.bad_output = bad_output
        self.calls = 0

    def forward(self, input_ids, attention_mask, *, mode, return_dict):
        assert mode == "text" and return_dict
        assert not self.training and not torch.is_grad_enabled()
        assert not any(p.requires_grad for p in self.parameters())
        self.calls += 1
        vectors = torch.zeros((len(input_ids), 256), dtype=torch.float32, device=input_ids.device)
        vectors[:, 0] = input_ids[:, 0]
        vectors[:, 1] = 1
        vectors = torch.nn.functional.normalize(vectors, dim=-1)
        if self.bad_output:
            vectors[0, 0] = float("nan")
        return types.SimpleNamespace(pooler_output=vectors)


@pytest.fixture
def tiny_run(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    (checkpoint / "text_bert").mkdir(parents=True)
    for name in ("text_bert/config.json", "text_bert/pytorch_model.bin", "text_proj.bin"):
        (checkpoint / name).write_bytes(name.encode())
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "vocab.txt").write_text("[PAD]\n[CLS]\n[SEP]\n")
    utils = tmp_path / "utils.py"
    utils.write_text("class BertModel: pass\n")
    genes = ["ENSG5", "SYMBOL::UNRESOLVED", "ENSG2", "ENSG8", "ENSG3"]
    texts = ["  preserve spaces  ", "Gene Symbol UNRESOLVED", "Café π", "four", "five"]
    models, tokenizers = [], []

    def load(*args):
        model, tokenizer = TinyTextModel(), TinyTokenizer()
        models.append(model)
        tokenizers.append(tokenizer)
        return model, tokenizer, {"test_model": True}

    monkeypatch.setattr(module, "_load_components", load)
    options = dict(checkpoint_dir=checkpoint, tokenizer_dir=tokenizer_dir,
                   official_utils_path=utils, nodes_tsv=None, expected_gene_count=None,
                   batch_size=2, device="cpu")
    return types.SimpleNamespace(output=tmp_path / "features.npz", genes=genes, texts=texts,
                                 options=options, models=models, tokenizers=tokenizers,
                                 checkpoint=checkpoint)


def test_official_pooler_uses_final_cls_then_pretrained_projection_and_l2():
    weights = torch.zeros(256, 768)
    weights[0, 0], weights[1, 1] = 2, 3
    state = {"weight": weights, "bias": torch.zeros(256)}
    pooler = module._OfficialTextPooler(state)
    hidden = torch.zeros(2, 3, 768)
    hidden[:, 0, :2] = torch.tensor([[3., 4.], [1., 2.]])
    hidden[:, 1:] = 10_000  # Other tokens must not enter CLS pooling.
    expected = torch.nn.functional.normalize(hidden[:, 0] @ weights.T, dim=-1)
    torch.testing.assert_close(pooler(hidden), expected)


def test_all_genes_exact_texts_frozen_eval_and_cache_compatible(tiny_run):
    run = tiny_run
    features, metadata = module.encode_langcell_features(run.genes, run.texts, run.output, **run.options)
    assert features.shape == (5, 768) and features.dtype == np.float32
    assert np.isfinite(features).all() and np.all(features[:, 256:] == 0)
    np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1, atol=1e-6)
    assert run.tokenizers[0].seen == run.texts
    assert run.models[0].calls == 3
    assert metadata["modality"] == "text" and metadata["native_feature_dim"] == 256
    assert metadata["dimension_adapter"] == "append_exact_zeros"
    assert metadata["all_genes_retained"] and metadata["gene_count"] == 5
    genes, saved, provenance = load_feature_cache(run.output)
    assert genes == run.genes and provenance == metadata
    np.testing.assert_array_equal(features, saved)
    # Complete cache hits must not load any model.
    again, again_meta = module.encode_langcell_features(run.genes, run.texts, run.output, **run.options)
    np.testing.assert_array_equal(again, features)
    assert again_meta == metadata and len(run.models) == 1


def test_atomic_batch_resume_does_not_reencode_completed_genes(tiny_run):
    run = tiny_run

    def interrupted(done, total):
        assert total == 5
        if done == 2:
            raise InterruptedError("simulated job interruption")

    with pytest.raises(InterruptedError):
        module.encode_langcell_features(run.genes, run.texts, run.output,
                                        progress=interrupted, **run.options)
    assert not run.output.exists()
    assert len(list(run.output.with_suffix(".parts").glob("batch_*.npz"))) == 1
    features, metadata = module.encode_langcell_features(run.genes, run.texts, run.output, **run.options)
    assert features.shape == (5, 768)
    assert metadata["resumed_gene_count"] == 2
    assert metadata["encoded_gene_count_this_invocation"] == 3
    assert run.tokenizers[1].seen == run.texts[2:]


@pytest.mark.parametrize("change", ["description", "order", "checkpoint", "batch_size"])
def test_resume_refuses_changed_scientific_identity(tiny_run, change):
    run = tiny_run
    module.encode_langcell_features(run.genes, run.texts, run.output, **run.options)
    genes, texts, options = run.genes[:], run.texts[:], dict(run.options)
    if change == "description":
        texts[0] += " "
    elif change == "order":
        genes.reverse()
        texts.reverse()
    elif change == "checkpoint":
        (run.checkpoint / "text_proj.bin").write_bytes(b"changed weights")
    else:
        options["batch_size"] = 3
    with pytest.raises(ValueError, match="differs"):
        module.encode_langcell_features(genes, texts, run.output, **options)


def test_corrupt_partial_chunk_is_rejected(tiny_run):
    run = tiny_run

    def interrupted(done, total):
        raise InterruptedError

    with pytest.raises(InterruptedError):
        module.encode_langcell_features(run.genes, run.texts, run.output,
                                        progress=interrupted, **run.options)
    chunk = next(run.output.with_suffix(".parts").glob("batch_*.npz"))
    with np.load(chunk, allow_pickle=False) as archive:
        payload = {key: archive[key] for key in archive.files}
    payload["embeddings"][0, 0] += .25
    np.savez_compressed(chunk, **payload)
    with pytest.raises(ValueError, match="checksum"):
        module.encode_langcell_features(run.genes, run.texts, run.output, **run.options)


def test_nonfinite_encoder_features_never_publish_final_cache(tiny_run, monkeypatch):
    run = tiny_run
    monkeypatch.setattr(module, "_load_components",
                        lambda *args: (TinyTextModel(bad_output=True), TinyTokenizer(), {}))
    with pytest.raises(ValueError, match="nonfinite"):
        module.encode_langcell_features(run.genes, run.texts, run.output, **run.options)
    assert not run.output.exists() and not run.output.with_suffix(".json").exists()


def test_reference_nodes_require_every_id_and_exact_description(tiny_run, tmp_path):
    run = tiny_run
    nodes = tmp_path / "nodes.tsv"
    nodes.write_text("gene_id\tdescription\n" + "".join(
        f"{gene}\t{text}\n" for gene, text in zip(run.genes, run.texts)), encoding="utf-8")
    genes, texts = module.load_exact_node_descriptions(nodes, expected_gene_count=5)
    assert genes == run.genes and texts == run.texts
    options = dict(run.options, nodes_tsv=nodes, expected_gene_count=5)
    changed = run.texts[:]
    changed[0] = changed[0].strip()
    with pytest.raises(ValueError, match="description strings differ"):
        module.encode_langcell_features(run.genes, changed, run.output, **options)
    with pytest.raises(ValueError, match="Expected all 78414"):
        module.encode_langcell_features(run.genes, run.texts, run.output,
                                        **dict(run.options, expected_gene_count=78_414))
    assert not run.models


def test_native_and_padded_features_have_identical_geometry(tiny_run):
    run = tiny_run
    padded, _ = module.encode_langcell_features(run.genes, run.texts, run.output, **run.options)
    native, _ = module.encode_langcell_features(run.genes, run.texts,
        run.output.with_name("native.npz"), common_dim=256, **run.options)
    np.testing.assert_array_equal(native, padded[:, :256])
    np.testing.assert_allclose(native @ native.T, padded @ padded.T, atol=2e-7)


def test_official_text_ast_selection_drops_only_unneeded_geneformer_code(tmp_path):
    source = tmp_path / "utils.py"
    source.write_text("from geneformer import NeverInstalled\n"
                      "token_dictionary['<cls>'] = len(token_dictionary)\n"
                      "class BertModel:\n    def forward(self): return 123\n"
                      "class LangCellDataCollatorForCellClassification(NeverInstalled): pass\n")
    official = module._load_official_text_classes(source)
    assert official.BertModel().forward() == 123
    assert not hasattr(official, "LangCellDataCollatorForCellClassification")
