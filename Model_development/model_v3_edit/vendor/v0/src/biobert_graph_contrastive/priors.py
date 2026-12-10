"""Validated text features and curated gene graph inputs.

Importing this module never loads or downloads a language model. Descriptions
must come from the supplied node table; this module does not generate text.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence

import numpy as np
import torch


BIOBERT_DIM = 768
CACHE_SCHEMA_VERSION = 1


def _gene_ids(values: Sequence[str]) -> list[str]:
    if isinstance(values, (str, bytes)):
        raise ValueError("gene_ids must be an ordered sequence of gene ID strings")
    result = list(values)
    if not result:
        raise ValueError("gene_ids must not be empty")
    seen: set[str] = set()
    for value in result:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Every gene ID must be a nonempty string")
        if value != value.strip():
            raise ValueError(f"Gene ID has surrounding whitespace: {value!r}")
        if value in seen:
            raise ValueError(f"Duplicate gene ID: {value!r}")
        seen.add(value)
    return result


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _gene_order_sha256(gene_ids: list[str]) -> str:
    return _sha256(_json_bytes(gene_ids))


def _features(embeddings: np.ndarray, count: int) -> np.ndarray:
    source = np.asarray(embeddings)
    if source.dtype.kind not in "fiu":
        raise ValueError("Embeddings must be a real numeric array")
    if source.ndim != 2 or source.shape[0] != count or source.shape[1] == 0:
        raise ValueError("Embeddings must have shape [len(gene_ids), feature_dim > 0]")
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.ascontiguousarray(source, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError("Embeddings must contain only finite float32 values")
    return array


def _embedding_sha256(array: np.ndarray) -> str:
    return _sha256(array.astype("<f4", copy=False).tobytes(order="C"))


def _tsv_rows(path: str | Path, required: set[str]):
    """Yield validated TSV rows with the physical line where each record ends."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        headers = reader.fieldnames
        if headers is None or not required.issubset(headers):
            raise ValueError(f"{path}: TSV must contain columns {sorted(required)}")
        if len(headers) != len(set(headers)):
            raise ValueError(f"{path}: duplicate TSV column names")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{reader.line_num}: malformed TSV row")
            yield reader.line_num, {key: value.strip() for key, value in row.items()}


def load_node_tsv(path: str | Path) -> tuple[list[str], list[str]]:
    """Read ordered ``gene_id, description`` columns from an existing TSV."""
    genes, descriptions = [], []
    for line, row in _tsv_rows(path, {"gene_id", "description"}):
        if not row["gene_id"] or not row["description"]:
            raise ValueError(f"{path}:{line}: gene_id and description must be nonempty")
        genes.append(row["gene_id"])
        descriptions.append(row["description"])
    return _gene_ids(genes), descriptions


def encode_descriptions(
    gene_ids: Sequence[str],
    descriptions: Sequence[str],
    model_name_or_path: str | Path = "dmis-lab/biobert-base-cased-v1.2",
    revision: str | None = None,
    batch_size: int = 16,
    max_length: int = 256,
    device: str | torch.device = "cpu",
    local_files_only: bool = False,
    do_lower_case: bool = False,
    progress=None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Encode supplied descriptions with a frozen, evaluation-mode HF model.

    Pool the final hidden states over every token whose attention mask is one,
    including model-added special tokens. No padding tokens enter the mean.
    Returns float32 features in precisely the supplied gene order and provenance.
    Use ``local_files_only=True`` to prohibit model/tokenizer downloads.
    """
    genes = _gene_ids(gene_ids)
    if isinstance(descriptions, (str, bytes)):
        raise ValueError("descriptions must be an ordered sequence of strings")
    texts = list(descriptions)
    if len(texts) != len(genes):
        raise ValueError("Descriptions and gene_ids must have the same length")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Every gene must have a nonempty description")
    texts = [text.strip() for text in texts]
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 2:
        raise ValueError("max_length must be an integer of at least two")

    # Lazy imports keep all model discovery and network activity explicit.
    import transformers
    from transformers import AutoModel, AutoTokenizer

    location = str(model_name_or_path)
    options = {"revision": revision, "local_files_only": local_files_only}
    # Older official BioBERT revisions lack tokenizer_config.json. Explicitly
    # preserve case, as required by the chosen BioBERT BASE CASED checkpoint.
    tokenizer = AutoTokenizer.from_pretrained(location, do_lower_case=do_lower_case, **options)
    model = AutoModel.from_pretrained(location, **options)
    if getattr(model.config, "hidden_size", None) != BIOBERT_DIM:
        raise ValueError(f"Expected a {BIOBERT_DIM}-dimensional BioBERT encoder")
    model.requires_grad_(False)
    model.eval()
    selected_device = torch.device(device)
    model.to(selected_device)
    embeddings = np.empty((len(genes), BIOBERT_DIM), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(
                texts[start:start + batch_size], padding=True, truncation=True,
                max_length=max_length, return_tensors="pt",
            )
            encoded = {key: value.to(selected_device) for key, value in encoded.items()}
            if "attention_mask" not in encoded:
                raise ValueError("Tokenizer did not return an attention mask")
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            denominator = mask.sum(dim=1)
            if torch.any(denominator <= 0):
                raise ValueError("Tokenizer returned an empty attention mask")
            pooled = (hidden * mask).sum(dim=1) / denominator
            batch = pooled.to(device="cpu", dtype=torch.float32).numpy()
            expected_shape = (min(batch_size, len(genes) - start), BIOBERT_DIM)
            if batch.shape != expected_shape or not np.isfinite(batch).all():
                raise ValueError("Encoder returned invalid or nonfinite node features")
            embeddings[start:start + len(batch)] = batch
            if progress is not None:
                progress(start + len(batch), len(genes))

    provenance = {
        "encoder": "huggingface_transformers",
        "model_name_or_path": location,
        "revision": revision,
        "resolved_revision": getattr(model.config, "_commit_hash", None),
        "model_class": type(model).__name__,
        "tokenizer_class": type(tokenizer).__name__,
        "pooling": "attention_mask_mean_including_special_tokens",
        "hidden_size": BIOBERT_DIM,
        "batch_size": batch_size,
        "max_length": max_length,
        "device": str(selected_device),
        "local_files_only": local_files_only,
        "do_lower_case": bool(do_lower_case),
        "frozen": True,
        "eval_mode": True,
        "generated_text": False,
        "gene_count": len(genes),
        "gene_order_sha256": _gene_order_sha256(genes),
        "descriptions_sha256": _sha256(_json_bytes(texts)),
        "transformers_version": transformers.__version__,
        "torch_version": str(torch.__version__),
    }
    return embeddings, provenance


def load_curated_edges(
    path: str | Path, gene_ids: Sequence[str],
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Read positive weighted gene edges, canonicalized with ``u < v``.

    Unknown genes and self edges are errors. Reciprocal/duplicate records merge
    using their maximum weight, so repeated evidence cannot inflate a weight.
    The audit preserves every supplied record, including evidence and all extra
    TSV fields, under its canonical edge. An omitted weight defaults to one.
    """
    genes = _gene_ids(gene_ids)
    indices = {gene: index for index, gene in enumerate(genes)}
    weights: dict[tuple[int, int], float] = {}
    evidence: dict[tuple[int, int], list[dict[str, Any]]] = {}
    count = 0
    for line, row in _tsv_rows(path, {"source", "target"}):
        count += 1
        source, target = row["source"], row["target"]
        unknown = sorted({gene for gene in (source, target) if gene not in indices})
        if unknown:
            raise ValueError(f"{path}:{line}: unknown gene IDs: {unknown}")
        u, v = indices[source], indices[target]
        if u == v:
            raise ValueError(f"{path}:{line}: self edge for {source!r} is not allowed")
        raw_weight = row.get("weight", "1")
        try:
            weight = float(raw_weight)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{path}:{line}: invalid edge weight {raw_weight!r}") from error
        with np.errstate(over="ignore", invalid="ignore"):
            representable = np.float32(weight)
        if not np.isfinite(representable) or representable <= 0:
            raise ValueError(f"{path}:{line}: edge weight must be positive and finite float32")
        pair = (min(u, v), max(u, v))
        weights[pair] = max(weights.get(pair, 0.0), weight)
        evidence.setdefault(pair, []).append({"line": line, "fields": row})
    pairs = sorted(weights)
    edge_index = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous()
    edge_weight = torch.tensor([weights[pair] for pair in pairs], dtype=torch.float32)
    audit = {
        "schema_version": 1,
        "path": str(Path(path)),
        "gene_count": len(genes),
        "gene_order_sha256": _gene_order_sha256(genes),
        "undirected": True,
        "canonical_order": "u < v, lexicographically sorted",
        "duplicate_policy": "maximum_weight",
        "input_rows": count,
        "output_edges": len(pairs),
        "duplicate_rows": count - len(pairs),
        "evidence": [
            {"source": genes[u], "target": genes[v], "weight": weights[(u, v)],
             "records": evidence[(u, v)]}
            for u, v in pairs
        ],
    }
    return edge_index, edge_weight, audit


def _cache_paths(path: str | Path) -> tuple[Path, Path]:
    archive = Path(path)
    if archive.suffix != ".npz":
        raise ValueError("Feature cache path must end in .npz")
    return archive, archive.with_suffix(".json")


def _metadata(value: dict[str, Any], genes: list[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("Feature metadata must be a JSON object")
    try:
        # Round-trip to detach caller-owned mutable values and check JSON safety.
        result = json.loads(_json_bytes(value))
    except (TypeError, ValueError) as error:
        raise ValueError("Feature metadata must contain only finite JSON values") from error
    if ("gene_order_sha256" in result
            and result["gene_order_sha256"] != _gene_order_sha256(genes)):
        raise ValueError("Metadata gene order checksum does not match gene_ids")
    if "gene_count" in result and result["gene_count"] != len(genes):
        raise ValueError("Metadata gene_count does not match gene_ids")
    return result


def save_feature_cache(
    path: str | Path, gene_ids: Sequence[str], embeddings: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    """Write a pickle-free .npz and same-stem .json integrity manifest.

    Files are individually atomically replaced. A reader during replacement
    will reject an inconsistent pair rather than accepting a partial cache.
    """
    archive, manifest_path = _cache_paths(path)
    genes = _gene_ids(gene_ids)
    array = _features(embeddings, len(genes))
    provenance = _metadata(metadata, genes)
    manifest = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "gene_ids": genes,
        "gene_count": len(genes),
        "embedding_shape": list(array.shape),
        "embedding_dtype": "float32",
        "gene_order_sha256": _gene_order_sha256(genes),
        "embeddings_sha256": _embedding_sha256(array),
        "metadata_sha256": _sha256(_json_bytes(provenance)),
        "metadata": provenance,
    }
    payload = _json_bytes(manifest) + b"\n"
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary: list[Path] = []
    try:
        with tempfile.NamedTemporaryFile(dir=archive.parent, suffix=".npz", delete=False) as handle:
            temporary.append(Path(handle.name))
            np.savez_compressed(handle, gene_ids=np.asarray(genes, dtype=np.str_), embeddings=array)
        with tempfile.NamedTemporaryFile(dir=archive.parent, suffix=".json", delete=False) as handle:
            temporary.append(Path(handle.name))
            handle.write(payload)
        os.replace(temporary[0], archive)
        os.replace(temporary[1], manifest_path)
    finally:
        for temporary_path in temporary:
            temporary_path.unlink(missing_ok=True)


def load_feature_cache(path: str | Path) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    """Load features in saved gene order and verify both files completely."""
    archive, manifest_path = _cache_paths(path)
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != CACHE_SCHEMA_VERSION:
        raise ValueError("Unsupported feature cache manifest")
    required = {
        "gene_ids", "gene_count", "embedding_shape", "embedding_dtype",
        "gene_order_sha256", "embeddings_sha256", "metadata", "metadata_sha256",
    }
    if not required.issubset(manifest):
        raise ValueError("Feature cache manifest is missing integrity fields")
    with np.load(archive, allow_pickle=False) as saved:
        if set(saved.files) != {"gene_ids", "embeddings"}:
            raise ValueError("Feature cache must contain only gene_ids and embeddings")
        raw_genes, raw_array = saved["gene_ids"], saved["embeddings"]
        if raw_genes.ndim != 1 or raw_genes.dtype.kind != "U":
            raise ValueError("Feature cache gene_ids must be a one-dimensional Unicode array")
        genes = _gene_ids(raw_genes.tolist())
        if raw_array.dtype != np.dtype("float32"):
            raise ValueError("Feature cache embeddings must be stored as float32")
        array = _features(raw_array, len(genes))
    if manifest["gene_ids"] != genes or manifest["gene_count"] != len(genes):
        raise ValueError("Feature cache gene order/count mismatch")
    if (manifest["embedding_shape"] != list(array.shape)
            or manifest["embedding_dtype"] != "float32"):
        raise ValueError("Feature cache embedding shape/dtype mismatch")
    if manifest["gene_order_sha256"] != _gene_order_sha256(genes):
        raise ValueError("Feature cache gene order checksum mismatch")
    if manifest["embeddings_sha256"] != _embedding_sha256(array):
        raise ValueError("Feature cache embedding checksum mismatch")
    provenance = _metadata(manifest["metadata"], genes)
    if manifest["metadata_sha256"] != _sha256(_json_bytes(provenance)):
        raise ValueError("Feature cache metadata checksum mismatch")
    return genes, array, provenance
