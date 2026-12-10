#!/usr/bin/env python
"""CPU-only installation checks; random/synthetic inputs, no pretrained inference."""
import argparse
_parser = argparse.ArgumentParser(description=__doc__)
_parser.parse_args()

import importlib.util
import json
from pathlib import Path

import anndata as ad
import biolord
import geneformer
import numpy as np
import pandas as pd
import scvi
import torch
from scipy import sparse
from transformers import BertConfig, BertModel

ROOT = Path(__file__).resolve().parents[3]
torch.set_num_threads(2)
torch.manual_seed(20261105)
rng = np.random.default_rng(20261105)

# Import LangCell's actual tokenizer and collator, without any network calls.
spec = importlib.util.spec_from_file_location("langcell_preprocessing", ROOT / "LLM_pilot/models/LangCell/data_preprocess/utils.py")
langcell = importlib.util.module_from_spec(spec)
spec.loader.exec_module(langcell)
tokenizer = langcell.LangCellTranscriptomeTokenizer({}, nproc=1)
genes = [gene for gene in tokenizer.gene_median_dict if tokenizer.genelist_dict.get(gene, False) and gene in tokenizer.gene_token_dict][:8]
token_input = ad.AnnData(sparse.csr_matrix(np.ones((2, len(genes)), dtype=np.float32)))
token_input.var["ensembl_id"] = genes
token_input.obs["n_counts"] = np.asarray(token_input.X.sum(axis=1)).ravel()
# The upstream helper catches AttributeError rather than KeyError for this
# optional column; supplying it explicitly avoids that upstream bug.
token_input.obs["filter_pass"] = 1
tokens, token_metadata = tokenizer.tokenize_anndata(token_input)
token_dataset = tokenizer.create_dataset(tokens, token_metadata)
assert len(token_dataset) == 2 and len(tokens[0]) > 0
# A small random BERT only verifies the encoder/projection tensor contract.
bert = BertModel(BertConfig(vocab_size=40000, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)).eval()
projection = torch.nn.Linear(32, 256).eval()
with torch.no_grad():
    encoded = bert(input_ids=torch.tensor([[2, 11, 12, 0]]), attention_mask=torch.tensor([[1, 1, 1, 0]])).last_hidden_state[:, 0]
    projected = torch.nn.functional.normalize(projection(encoded), dim=-1)
assert projected.shape == (1, 256) and torch.isfinite(projected).all()

# One CPU training epoch checks the installed biolord/scvi/Lightning interfaces.
# All cells are synthetic. This is NOT a donor-generalization experiment.
data = ad.AnnData(sparse.csr_matrix(rng.poisson(2, (64, 24)).astype(np.float32)))
data.obs["synthetic_attribute"] = pd.Categorical(["a", "b"] * 32)
data.obs["synthetic_split"] = ["train"] * 48 + ["validation"] * 8 + ["test"] * 8
biolord.Biolord.setup_anndata(data, ordered_attributes_keys=None, categorical_attributes_keys=["synthetic_attribute"])
model = biolord.Biolord(
    data,
    n_latent=4,
    split_key="synthetic_split",
    valid_split="validation",
    test_split="test",
    model_name="synthetic_environment_smoke",
    module_params={
        "decoder_width": 16,
        "decoder_depth": 1,
        "attribute_nn_width": 16,
        "attribute_nn_depth": 1,
        "n_latent_attribute_categorical": 2,
        "gene_likelihood": "normal",
        "use_batch_norm": False,
        "use_layer_norm": False,
        "seed": 20261105,
    },
)
model.train(max_epochs=1, accelerator="cpu", device=1, batch_size=16, train_size=0.75,
            validation_size=0.25, enable_progress_bar=False, logger=False,
            enable_checkpointing=False, default_root_dir=str(ROOT / "LLM_pilot/results/smoke/biolord"))
unknown, full = model.get_latent_representation_adata()
assert unknown.shape == (64, 4) and np.isfinite(unknown.X).all()
result = {
    "synthetic_only": True,
    "status": "passed",
    "torch": torch.__version__,
    "torch_cuda_build": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "scvi_tools": scvi.__version__,
    "checks": ["LangCell_bundled_geneformer_import", "LangCell_tokenization_and_dataset", "random_BERT_projected_CLS_shape", "biolord_CPU_training_epoch", "biolord_latent_extraction"],
    "pretrained_inference_tested": False,
    "biolord_latent_shape": list(unknown.shape),
    "real_data_model_execution_tested": False,
}
(ROOT / "LLM_pilot/reports/readiness/smoke_models.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
