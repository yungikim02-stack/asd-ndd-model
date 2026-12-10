"""Narrow adapters for frozen gene/cell embeddings and exploratory biolord."""
import hashlib
import importlib.util
from pathlib import Path
import pickle

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from .model_io import normalize_counts

ROOT = Path(__file__).resolve().parents[3]


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_gene(value):
    value = str(value).strip()
    if value.startswith(("ENSG", "ENSMUSG")):
        value = value.split(".", 1)[0]
    return value


def load_gene_embeddings(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Gene embedding asset is missing: {path}. Run LLM_pilot/scripts/05_download_model_assets.py first.")
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as stored:
            raw = dict(zip(stored["genes"].astype(str), stored["embeddings"]))
    else:
        # Only use author-provided/trusted pickle dictionaries. No API calls.
        with path.open("rb") as handle:
            raw = pickle.load(handle)
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Expected a nonempty gene-to-vector dictionary.")
    embeddings = {}
    dimension = None
    for gene, value in raw.items():
        vector = np.asarray(value, dtype=np.float32).reshape(-1)
        dimension = dimension or len(vector)
        if len(vector) != dimension or not np.isfinite(vector).all():
            raise ValueError(f"Invalid embedding vector for {gene}.")
        key = canonical_gene(gene)
        if key in embeddings and not np.array_equal(embeddings[key], vector):
            raise ValueError(f"Gene ID normalization creates ambiguous embeddings for {key}.")
        embeddings[key] = vector
    return embeddings


def gene_values(var, column):
    values = var.index.astype(str) if column == "var_names" else var[column].astype(str)
    return np.asarray([canonical_gene(value) for value in values], dtype=str)


def aggregation(keys):
    keys = np.asarray(keys, dtype=object).copy()
    for i, value in enumerate(keys):
        if not value or value.lower() in {"nan", "none"}:
            keys[i] = f"__unmapped_feature_{i}"
    # Preserve source feature order, including rank-tokenization tie ordering.
    inverse, unique = pd.factorize(keys, sort=False)
    projection = sparse.csr_matrix((np.ones(len(keys), dtype=np.float32), (np.arange(len(keys)), inverse)), shape=(len(keys), len(unique)))
    return unique, projection


def run_gene_projection(reader, rows, asset, model, gene_column, pooling, normalization, batch_size, target_sum, cell_l2=False):
    embeddings = load_gene_embeddings(asset)
    if gene_column == "auto":
        candidates = [key for key in ["gene_symbol", "ensembl_id", "feature_id"] if key in reader.var] + ["var_names"]
        gene_column = max(candidates, key=lambda key: sum(value in embeddings for value in gene_values(reader.var, key)))
    if gene_column != "var_names" and gene_column not in reader.var:
        raise ValueError(f"Missing gene column {gene_column!r}.")
    keys, transform = aggregation(gene_values(reader.var, gene_column))
    supported = np.asarray([key in embeddings for key in keys])
    if not supported.any():
        raise ValueError("No genes match this embedding asset. Check --gene-column and gene IDs.")
    vectors = np.stack([embeddings[key] for key in keys[supported]])
    result = np.empty((len(rows), vectors.shape[1]), dtype=np.float32)
    covered_fractions = []
    for start in range(0, len(rows), batch_size):
        raw, totals = reader.block_with_library(rows[start:start + batch_size])
        counts = raw.dot(transform).tocsr()
        matched = np.asarray(counts[:, supported].sum(axis=1)).ravel()
        covered_fractions.extend(np.divide(matched, totals, out=np.zeros_like(matched), where=totals != 0).tolist())
        values = normalize_counts(counts, normalization, target_sum, library_sizes=totals)
        embedded = np.asarray(values[:, supported].dot(vectors), dtype=np.float32)
        if pooling == "aa":
            embedded /= len(keys)
        else:
            denominator = np.asarray(values.sum(axis=1)).ravel()
            if (denominator <= 0).any():
                raise ValueError("A cell has no expression in the selected gene universe; no cells were dropped.")
            embedded /= denominator[:, None]
        if cell_l2:
            norms = np.linalg.norm(embedded, axis=1, keepdims=True)
            if (norms <= 0).any():
                raise ValueError("Cell L2 normalization requires nonzero supported-gene projections.")
            embedded /= norms
        result[start:start + len(embedded)] = embedded
        print(f"{model}: {start + len(embedded)}/{len(rows)} cells", flush=True)
    features = pd.DataFrame({"gene_key": keys, "supported_by_asset": supported})
    details = {
        "variant": "GenePT-w_frozen" if model == "genept" else "scELMo_frozen_no_adaptor",
        "fit_scope": "frozen_no_target_training", "disease_labels_used": False,
        "asset": str(Path(asset).resolve()), "asset_sha256": file_sha256(asset),
        "gene_column": gene_column, "gene_mapping": "exact strings; strip Ensembl version; sum duplicate IDs before normalization",
        "source_features": len(reader.var), "gene_universe_after_aggregation": len(keys),
        "supported_genes": int(supported.sum()), "gene_coverage": float(supported.mean()),
        "mean_raw_count_coverage": float(np.mean(covered_fractions)),
        "pooling": pooling, "normalization": normalization, "target_sum": target_sum,
        "cell_l2_before_group_centroid": cell_l2,
        "library_size_denominator": getattr(reader, "library_scope", "all_original_feature_counts"),
        "formula": "X_normalized @ G / n_gene_universe" if pooling == "aa" else "X_normalized @ G / sum(X_normalized, axis=1)",
        "preprocessing_note": "Explicit project input normalization; the upstream notebooks take a preprocessed AnnData.",
    }
    return result, features, details


def expression_data(reader, rows, batch_size, target_sum, n_top_genes):
    import scanpy as sc
    blocks, libraries = zip(*(reader.block_with_library(rows[start:start + batch_size]) for start in range(0, len(rows), batch_size)))
    data = ad.AnnData(normalize_counts(sparse.vstack(blocks).tocsr(), "log1p_cp10k", target_sum,
                                     library_sizes=np.concatenate(libraries)), obs=reader.obs.iloc[rows].copy(), var=reader.var.copy())
    if n_top_genes and n_top_genes < data.n_vars:
        sc.pp.highly_variable_genes(data, flavor="seurat", n_top_genes=n_top_genes, subset=True)
    return data


def run_pca(reader, rows, batch_size, target_sum, n_top_genes, n_components, seed):
    import scanpy as sc
    data = expression_data(reader, rows, batch_size, target_sum, n_top_genes)
    dimensions = min(n_components, data.n_obs - 1, data.n_vars - 1)
    if dimensions < 1:
        raise ValueError("PCA requires at least two cells and features.")
    sc.pp.pca(data, n_comps=dimensions, random_state=seed, svd_solver="arpack")
    return np.asarray(data.obsm["X_pca"], dtype=np.float32), data.var.copy(), {
        "fit_scope": "provided_cells_transductive", "disease_labels_used": False,
        "normalization": "log1p_cp10k", "target_sum": target_sum, "hvg_genes": data.n_vars,
        "note": "PCA/HVG are fit on supplied cells; this is not donor-holdout evaluation.",
    }


def run_biolord(reader, rows, batch_size, target_sum, n_top_genes, n_components, seed, device, epochs, known_attributes, checkpoint_dir):
    import biolord
    import scvi
    import torch
    scvi.settings.seed = seed
    data = expression_data(reader, rows, batch_size, target_sum, n_top_genes)
    for key in known_attributes:
        if key not in data.obs or data.obs[key].isna().any():
            raise ValueError(f"Missing known attribute or values: {key}")
    biolord.Biolord.setup_anndata(data, ordered_attributes_keys=None, categorical_attributes_keys=known_attributes)
    model = biolord.Biolord(data, n_latent=n_components, model_name=Path(checkpoint_dir).name,
        module_params={"decoder_width": 256, "decoder_depth": 2, "attribute_nn_width": 128,
                       "attribute_nn_depth": 1, "n_latent_attribute_categorical": 4,
                       "gene_likelihood": "normal", "use_batch_norm": False, "use_layer_norm": False, "seed": seed})
    use_gpu = device.startswith("cuda")
    if use_gpu and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu.")
    gpu_index = int(device.split(":")[1]) if ":" in device else 0
    model.train(max_epochs=epochs, accelerator="gpu" if use_gpu else "cpu", device=[gpu_index] if use_gpu else 1,
                batch_size=batch_size, train_size=1.0, validation_size=0.0, early_stopping=False,
                limit_val_batches=0, num_sanity_val_steps=0,
                enable_progress_bar=False, logger=False, enable_checkpointing=False,
                default_root_dir=str(Path(checkpoint_dir).parent))
    unknown, _ = model.get_latent_representation_adata()
    model.save(str(checkpoint_dir), overwrite=False, save_anndata=True)
    return np.asarray(unknown.X, dtype=np.float32), data.var.copy(), {
        "fit_scope": "provided_cells_transductive", "known_attributes": known_attributes,
        "latent_component": "unknown", "epochs": epochs, "hvg_genes": data.n_vars,
        "normalization": "log1p_cp10k", "target_sum": target_sum, "gene_likelihood": "normal",
        "checkpoint": str(Path(checkpoint_dir).resolve()),
        "note": "All supplied cells are trained. This is exploratory representation fitting, not unseen-donor inference.",
    }


def run_langcell(reader, rows, checkpoint, gene_column, batch_size, device):
    import torch
    from transformers import BertModel
    checkpoint = Path(checkpoint)
    for relative in ["cell_bert/config.json", "cell_bert/pytorch_model.bin", "cell_proj.bin"]:
        if not (checkpoint / relative).is_file():
            raise FileNotFoundError(f"Missing {checkpoint / relative}. Run LLM_pilot/scripts/05_download_model_assets.py --only langcell.")
    spec = importlib.util.spec_from_file_location("langcell_inference_utils", ROOT / "LLM_pilot/models/LangCell/data_preprocess/utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tokenizer = module.LangCellTranscriptomeTokenizer({}, nproc=1)
    collator = module.LangCellDataCollatorForCellClassification()
    gene_column = "ensembl_id" if gene_column == "auto" and "ensembl_id" in reader.var else ("var_names" if gene_column == "auto" else gene_column)
    keys, transform = aggregation(gene_values(reader.var, gene_column))
    supported = np.asarray([key in tokenizer.gene_median_dict for key in keys])
    if not supported.any():
        raise ValueError("No Ensembl IDs match the bundled LangCell vocabulary.")
    target = torch.device(device)
    model = BertModel.from_pretrained(checkpoint / "cell_bert", local_files_only=True, add_pooling_layer=False).to(target).eval()
    state = torch.load(checkpoint / "cell_proj.bin", map_location="cpu", weights_only=True)
    projection = torch.nn.Linear(state["weight"].shape[1], state["weight"].shape[0]).to(target)
    projection.load_state_dict(state)
    projection.eval()
    result = np.empty((len(rows), state["weight"].shape[0]), dtype=np.float32)
    for start in range(0, len(rows), batch_size):
        counts = reader.block(rows[start:start + batch_size]).dot(transform).tocsr()
        chunk = ad.AnnData(counts)
        chunk.var["ensembl_id"] = keys
        chunk.obs["n_counts"] = np.asarray(counts.sum(axis=1)).ravel()
        chunk.obs["filter_pass"] = 1
        tokens, _ = tokenizer.tokenize_anndata(chunk)
        if any(len(cell) == 0 for cell in tokens):
            raise ValueError("Some cells have no supported expressed genes; no cells were silently dropped.")
        # Match the official collator's CLS/truncation/padding without its
        # classification-label requirement. No diagnosis labels enter inference.
        sequences = [[int(collator.tokenizer.cls_token_id)] + list(map(int, cell[:2047])) for cell in tokens]
        width = max(map(len, sequences))
        input_ids = torch.full((len(sequences), width), int(collator.tokenizer.pad_token_id), dtype=torch.long, device=target)
        attention_mask = torch.zeros_like(input_ids)
        for i, sequence in enumerate(sequences):
            input_ids[i, :len(sequence)] = torch.tensor(sequence, dtype=torch.long, device=target)
            attention_mask[i, :len(sequence)] = 1
        with torch.no_grad():
            hidden = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
            embedded = torch.nn.functional.normalize(projection(hidden), dim=-1).cpu().numpy()
        result[start:start + len(embedded)] = embedded
        print(f"LangCell: {start + len(embedded)}/{len(rows)} cells", flush=True)
    return result, pd.DataFrame({"ensembl_id": keys, "in_vocabulary": supported}), {
        "fit_scope": "frozen_no_target_training", "disease_labels_used": False,
        "checkpoint": str(checkpoint.resolve()), "gene_column": gene_column,
        "supported_genes": int(supported.sum()), "gene_universe_after_aggregation": len(keys),
        "normalization": "official_library_size_and_pretrained_gene_median_rank_tokenization",
        "max_tokens_including_CLS": 2048, "representation_output": "L2_normalized_projected_CLS",
        "checkpoint_sha256": {name: file_sha256(checkpoint / name) for name in ["cell_bert/config.json", "cell_bert/pytorch_model.bin", "cell_proj.bin"]},
    }
