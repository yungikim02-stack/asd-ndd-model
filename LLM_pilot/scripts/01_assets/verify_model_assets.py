#!/usr/bin/env python
"""Check official assets on a tiny real-data probe; do not run a benchmark."""
import argparse
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
import numpy as np
import scanpy as sc
from asd_ndd.model_assets import sample_counts, read_gene_dictionary, weighted_gene_probe, langcell_probe_input, digest_file


def save_report(name, result, elapsed):
    result.update(status="passed", real_data_probe=True, benchmark_completed=False,
                  elapsed_seconds=round(elapsed, 3), checked_at=datetime.now(ZoneInfo("Asia/Seoul")).isoformat())
    (ROOT / f"LLM_pilot/reports/readiness/ready_{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(name, json.dumps(result, ensure_ascii=False), flush=True)


def gene_model(name, adata, output):
    started = time.monotonic()
    registry = json.loads((ROOT / "LLM_pilot/configs/model_assets.json").read_text())
    if name == "scelmo":
        path = ROOT / registry["scELMo"]["path"]
        model = "scELMo"
    else:
        choices = list((ROOT / registry["GenePT"]["directory"]).glob("*gene_embedding_ada_text.pickle"))
        if len(choices) != 1:
            raise ValueError(f"Expected one GenePT-w ada dictionary, found {choices}")
        path, model = choices[0], "GenePT"
    keys, vectors = read_gene_dictionary(path)
    embedding, coverage = weighted_gene_probe(adata, keys, vectors, model)
    np.savez_compressed(output / f"{name}_probe.npz", cell_ids=np.array(adata.obs_names, dtype=str), embedding=embedding)
    save_report(name, {"source_file": str(path.relative_to(ROOT)), "source_sha256": digest_file(path),
                       "dictionary_entries": len(keys), "embedding_dim": vectors.shape[1],
                       "probe_shape": list(embedding.shape), "coverage": coverage,
                       "preprocessing": "probe counts -> library size 10000 -> log1p; scELMo wa / GenePT-w L2",
                       "note": "An execution check, not the finalized model comparison protocol. Dictionary keys may include aliases; entries are not distinct biological gene counts."}, time.monotonic() - started)


def load_langcell_utilities():
    path = ROOT / "LLM_pilot/models/LangCell/data_preprocess/utils.py"
    spec = importlib.util.spec_from_file_location("langcell_probe_utilities", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def langcell(adata, output, device):
    import torch
    from transformers import BertModel, BertTokenizer

    started = time.monotonic()
    utilities = load_langcell_utilities()
    tokenizer = utilities.LangCellTranscriptomeTokenizer({}, nproc=1)
    probe, coverage = langcell_probe_input(adata[:4].copy(), tokenizer)
    tokens, metadata = tokenizer.tokenize_anndata(probe)
    dataset = tokenizer.create_dataset(tokens, metadata)
    collator = utilities.LangCellDataCollatorForCellClassification()
    # The bundled collator requires a label field. It is removed before the
    # encoder call, so this dummy value conveys no phenotype information.
    batch = collator([{"input_ids": list(dataset[i]["input_ids"]), "label": 0} for i in range(len(dataset))])
    batch = {key: value.to(device) for key, value in batch.items() if key != "labels"}
    ckpt = ROOT / "LLM_pilot/assets/LangCell/ckpt"

    class Pooler(torch.nn.Module):
        def __init__(self, hidden, source):
            super().__init__()
            weights = torch.load(source, map_location="cpu", weights_only=True)
            self.proj = torch.nn.Linear(hidden, weights["weight"].shape[0])
            self.proj.load_state_dict(weights, strict=True)

        def forward(self, hidden):
            return torch.nn.functional.normalize(self.proj(hidden[:, 0]), dim=-1)

    cell_model, cell_info = BertModel.from_pretrained(ckpt / "cell_bert", local_files_only=True, output_loading_info=True)
    assert not [key for key in cell_info["missing_keys"] if not key.startswith("pooler.")], cell_info
    assert not [key for key in cell_info["unexpected_keys"] if not key.startswith("pooler.")], cell_info
    cell_model.pooler = Pooler(cell_model.config.hidden_size, ckpt / "cell_proj.bin")
    cell_model = cell_model.to(device).eval()
    with torch.no_grad():
        cell_result = cell_model(**batch)
    embeddings = cell_result.pooler_output.cpu().numpy()
    assert embeddings.shape == (len(probe), 256) and np.isfinite(embeddings).all()
    np.savez_compressed(output / "langcell_probe.npz", cell_ids=np.array(probe.obs_names, dtype=str), embedding=embeddings)

    # Also verify all text/cross-modal modules, without assigning diagnosis labels.
    text_model, text_info = utilities.BertModel.from_pretrained(ckpt / "text_bert", local_files_only=True, output_loading_info=True)
    assert not [key for key in text_info["missing_keys"] if not key.startswith("pooler.")], text_info
    assert not [key for key in text_info["unexpected_keys"] if not key.startswith("pooler.")], text_info
    text_model.pooler = Pooler(text_model.config.hidden_size, ckpt / "text_proj.bin")
    text_model = text_model.to(device).eval()
    text_tokenizer = BertTokenizer.from_pretrained(ROOT / "LLM_pilot/assets/LangCell/tokenizer", local_files_only=True)
    text = text_tokenizer(["cell type: astrocyte.", "cell type: excitatory neuron."], padding=True, return_tensors="pt").to(device)
    head = torch.nn.Linear(text_model.config.hidden_size, 2).to(device)
    head.load_state_dict(torch.load(ckpt / "ctm_head.bin", map_location=device, weights_only=True), strict=True)
    head.eval()
    with torch.no_grad():
        text_output = text_model(**text).pooler_output
        matched = text_model(**text, encoder_hidden_states=cell_result.last_hidden_state[:1].repeat(2, 1, 1),
                             encoder_attention_mask=batch["attention_mask"][:1].repeat(2, 1), return_dict=True, mode="multimodal")
        scores = head(matched.last_hidden_state[:, 0]).softmax(-1)[:, 1]
    assert text_output.shape == (2, 256) and torch.isfinite(text_output).all() and torch.isfinite(scores).all()
    save_report("langcell", {"checkpoint": "LLM_pilot/assets/LangCell/ckpt", "probe_shape": list(embeddings.shape),
                             "device": device, "coverage": coverage, "input_sequence_shape": list(batch["input_ids"].shape),
                             "modules_verified": ["cell_bert", "cell_proj", "text_bert", "text_proj", "ctm_head", "text_tokenizer"],
                             "cell_weight_sha256": digest_file(ckpt / "cell_bert/pytorch_model.bin"),
                             "note": "Text scores only check execution; they are not annotation accuracy."}, time.monotonic() - started)


def biolord_probe(adata, output):
    import biolord
    import scvi
    import torch

    started = time.monotonic()
    probe = adata.copy()
    sc.pp.normalize_total(probe, target_sum=10000)
    sc.pp.log1p(probe)
    # This choice serves only to keep the execution check small.
    means = np.asarray(probe.X.mean(axis=0)).ravel()
    squares = np.asarray(probe.X.power(2).mean(axis=0)).ravel()
    selected = np.argsort(squares - means**2)[-256:]
    probe = probe[:, selected].copy()
    n_train, n_valid = int(0.75 * len(probe)), max(2, int(0.125 * len(probe)))
    probe.obs["readiness_split"] = ["train"] * n_train + ["validation"] * n_valid + ["test"] * (len(probe) - n_train - n_valid)
    scvi.settings.seed = 20261106
    biolord.Biolord.setup_anndata(probe, categorical_attributes_keys=["cell_type"], ordered_attributes_keys=None)
    model = biolord.Biolord(probe, n_latent=8, model_name="real_data_readiness_only",
                           split_key="readiness_split", valid_split="validation", test_split="test",
                           module_params={"decoder_width": 32, "decoder_depth": 1, "attribute_nn_width": 32,
                                          "attribute_nn_depth": 1, "n_latent_attribute_categorical": 2,
                                          "gene_likelihood": "normal", "use_batch_norm": False,
                                          "use_layer_norm": False, "seed": 20261106})
    model.train(max_epochs=1, accelerator="cpu", device=1, batch_size=8, enable_progress_bar=False,
                logger=False, enable_checkpointing=False, default_root_dir=str(output / "biolord_logs"))
    unknown, full = model.get_latent_representation_adata()
    assert unknown.shape == (len(probe), 8) and np.isfinite(unknown.X).all()
    checkpoint = output / "biolord_execution_only"
    model.save(str(checkpoint), overwrite=True, save_anndata=True)
    restored = biolord.Biolord.load(str(checkpoint))
    restored_unknown, _ = restored.get_latent_representation_adata()
    assert np.allclose(restored_unknown.X, unknown.X)
    np.savez_compressed(output / "biolord_probe.npz", cell_ids=np.array(probe.obs_names, dtype=str), embedding=unknown.X)
    save_report("biolord", {"probe_shape": list(unknown.shape), "probe_genes": probe.n_vars, "epochs": 1,
                            "device": "cpu", "disease_as_known_attribute": False,
                            "known_attributes": ["cell_type"], "checkpoint_saved_and_reloaded": True,
                            "checkpoint": str(checkpoint.relative_to(ROOT)),
                            "note": "32-cell execution-only model; not suitable for the full cohort or donor-generalization claims."}, time.monotonic() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["all", "scelmo", "genept", "langcell", "biolord"], default="all")
    parser.add_argument("--input", type=Path, default=ROOT / "Common/data/processed/velmeshev2019_original_counts.h5ad")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(4)
    output = ROOT / "LLM_pilot/results/readiness"
    output.mkdir(parents=True, exist_ok=True)
    data = sample_counts(args.input, n_cells=32)
    for model in ["scelmo", "genept", "langcell", "biolord"] if args.only == "all" else [args.only]:
        print("Checking", model, "on a real-data execution probe", flush=True)
        if model in ["scelmo", "genept"]:
            gene_model(model, data, output)
        elif model == "langcell":
            langcell(data, output, args.device)
        else:
            biolord_probe(data, output)


if __name__ == "__main__":
    main()
