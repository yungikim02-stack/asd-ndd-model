"""Frozen classic Word2Vec means over the original ordered gene descriptions.

This module reads the original word2vec binary format without gensim, and keeps
only tokens needed by the supplied texts.  A word2vec *file format* does not
establish the training algorithm: the recommended checkpoint is Pyysalo's
classic skip-gram PubMed model, not the similarly named FastText BioWordVec.
Dimensional padding and row normalization belong to the shared ablation runner.
"""
from __future__ import annotations

from collections import Counter
import csv
import fcntl
import hashlib
import json
import mmap
from pathlib import Path
import re
from typing import Any, Callable, Sequence

import numpy as np


PUBMED_WORD2VEC = {
    "model": "Pyysalo_2013_PubMed_word2vec_skipgram",
    "algorithm": "classic_word2vec_skipgram_hierarchical_softmax",
    "training_corpus": "PubMed abstracts",
    "dimensions": 200,
    "vocabulary_size": 2351706,
    "bytes": 1909156308,
    "md5": "345dfe57d77bbe3aebc6c956b64c6f7c",
    "source_url": "https://bio.nlplab.org/",
    "original_download_url": "http://evexdb.org/pmresources/vec-space-models/PubMed-w2v.bin",
    "download_url": "https://zenodo.org/records/5139998/files/PubMed-w2v.bin?download=1",
    "mirror_metadata_url": "https://zenodo.org/api/records/5139998",
    "license": "CC-BY-3.0",
    "license_url": "https://creativecommons.org/licenses/by/3.0/",
    "license_note": "Original data license from bio.nlplab.org; the containing RobotReviewer archive separately declares GPL-2.0.",
    "citation": "Pyysalo, Ginter, Moen, Salakoski and Ananiadou (2013). Distributional Semantics Resources for Biomedical Text Processing. LBM 2013.",
    "window": 5,
    "subsampling_threshold": 0.001,
}

# Retain internal biomedical punctuation, e.g. IL-6, alpha/beta and 3.14.
# Punctuation and surrounding whitespace are token boundaries; no stopwords,
# stemming, identifier augmentation, or generated descriptions are used.
TOKEN_PATTERN = r"[^\W_]+(?:[-_'’./][^\W_]+)*"
_TOKENIZER = re.compile(TOKEN_PATTERN, flags=re.UNICODE)
SCHEMA_VERSION = 1


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _object_sha256(value: Any) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _file_digests(path: Path) -> dict[str, Any]:
    sha, md5, size = hashlib.sha256(), hashlib.md5(), 0
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            sha.update(chunk)
            md5.update(chunk)
            size += len(chunk)
    return {"sha256": sha.hexdigest(), "md5": md5.hexdigest(), "bytes": size}


def _verify_checkpoint(path: Path, sha256: str | None, md5: str | None) -> dict[str, Any]:
    result = _file_digests(path)
    for name, expected in (("sha256", sha256), ("md5", md5)):
        if expected is not None and result[name] != expected.lower():
            raise ValueError(f"Checkpoint {name} mismatch: {path}")
    return result


def tokenize_description(text: str) -> list[str]:
    """Tokenize without modifying the original string or silently adding text."""
    if not isinstance(text, str):
        raise ValueError("Every description must be a string")
    return _TOKENIZER.findall(text)


def _inputs(gene_ids: Sequence[str], descriptions: Sequence[str],
            description_available: Sequence[bool] | None):
    if isinstance(gene_ids, (str, bytes)) or isinstance(descriptions, (str, bytes)):
        raise ValueError("gene_ids and descriptions must be ordered sequences")
    genes, texts = list(gene_ids), list(descriptions)
    if not genes or len(genes) != len(texts):
        raise ValueError("Nonempty gene_ids and descriptions must have the same length")
    if any(not isinstance(g, str) or not g or g != g.strip() for g in genes):
        raise ValueError("Every gene ID must be a nonempty string without surrounding whitespace")
    if len(set(genes)) != len(genes):
        raise ValueError("Duplicate gene IDs are not allowed")
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Every gene must have a nonempty description")
    if description_available is None:
        groups = [None] * len(genes)
    else:
        groups = list(description_available)
        if len(groups) != len(genes) or any(not isinstance(v, (bool, np.bool_)) for v in groups):
            raise ValueError("description_available must have one boolean per gene")
        groups = [bool(v) for v in groups]
    return genes, texts, groups


def load_required_word2vec_vectors(
    model_path: str | Path,
    required_tokens: set[str],
    *,
    expected_dimension: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Scan the full binary vocabulary; retain only requested pretrained rows.

    Mapping the file bounds Python memory to the requested vocabulary.  Every
    record boundary is validated, including the records whose vectors are not
    needed.  Only the original word2vec float32 little-endian format is accepted.
    """
    path = Path(model_path)
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty Word2Vec checkpoint: {path}")
    wanted = {token.encode("utf-8"): token for token in required_tokens}
    vectors: dict[str, np.ndarray] = {}
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        header_end = data.find(b"\n", 0, 128)
        if header_end < 0:
            raise ValueError("Missing word2vec binary header")
        try:
            fields = data[:header_end].split()
            if len(fields) != 2:
                raise ValueError
            vocabulary_size, dimension = map(int, fields)
        except ValueError as error:
            raise ValueError("Invalid word2vec binary header") from error
        if vocabulary_size < 1 or dimension < 1 or dimension > 100000:
            raise ValueError("Invalid Word2Vec vocabulary size or dimension")
        if expected_dimension is not None and dimension != expected_dimension:
            raise ValueError(f"Expected {expected_dimension} dimensions, found {dimension}")
        position, vector_bytes, file_size = header_end + 1, dimension * 4, len(data)
        for index in range(vocabulary_size):
            while position < file_size and data[position] in (10, 13):
                position += 1
            word_end = data.find(b" ", position, min(position + 1024 * 1024, file_size))
            if word_end <= position:
                raise ValueError(f"Malformed Word2Vec token at vocabulary row {index}")
            vector_start, vector_end = word_end + 1, word_end + 1 + vector_bytes
            if vector_end > file_size:
                raise ValueError(f"Truncated Word2Vec vector at vocabulary row {index}")
            token = wanted.get(data[position:word_end])
            if token is not None:
                if token in vectors:
                    raise ValueError(f"Duplicate required Word2Vec token: {token!r}")
                vector = np.frombuffer(data[vector_start:vector_end], dtype="<f4").copy()
                if not np.isfinite(vector).all():
                    raise ValueError(f"Nonfinite Word2Vec vector for token {token!r}")
                vectors[token] = vector
            position = vector_end
            if progress is not None and ((index + 1) % 100000 == 0 or index + 1 == vocabulary_size):
                progress(index + 1, vocabulary_size)
        if data[position:].strip(b"\r\n\t "):
            raise ValueError("Unexpected bytes after Word2Vec vocabulary")
    return vectors, {"vocabulary_size": vocabulary_size, "hidden_size": dimension,
                     "required_vocabulary_size": len(required_tokens),
                     "retained_vocabulary_size": len(vectors),
                     "full_vocabulary_scanned": True, "vocabulary_truncated": False,
                     "file_format": "original_word2vec_binary_float32_little_endian"}


def _coverage_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = sum(row["token_count"] for row in rows)
    matched = sum(row["matched_token_count"] for row in rows)
    unique = set().union(*(row["_tokens"] for row in rows)) if rows else set()
    known = set().union(*(row["_matched_tokens"] for row in rows)) if rows else set()
    return {"gene_count": len(rows), "total_token_occurrences": total,
            "matched_token_occurrences": matched, "oov_token_occurrences": total - matched,
            "token_coverage": matched / total if total else None,
            "unique_tokens": len(unique), "unique_matched_tokens": len(known),
            "unique_oov_tokens": len(unique - known),
            "unique_token_coverage": len(known) / len(unique) if unique else None,
            "genes_with_any_matched_token": sum(row["matched_token_count"] > 0 for row in rows),
            "all_oov_gene_count": sum(row["all_oov_fallback"] for row in rows),
            "empty_token_gene_count": sum(row["token_count"] == 0 for row in rows),
            "lowercase_fallback_occurrences": sum(row["lowercase_fallback_count"] for row in rows)}


def encode_word2vec_descriptions(
    gene_ids: Sequence[str],
    descriptions: Sequence[str],
    checkpoint_path: str | Path,
    *,
    checkpoint_sha256: str | None = None,
    checkpoint_md5: str | None = None,
    description_available: Sequence[bool] | None = None,
    lowercase_fallback: bool = True,
    missing_token: str = "gene",
    expected_dimension: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Mean matched pretrained word vectors, retaining every input gene.

    Lookup uses the exact token first, then its lowercase form if enabled. OOV
    tokens do not enter the mean. If no token matches, use one shared pretrained
    literal ``gene`` vector and mark the row; never invent per-gene ID vectors.
    The returned native-dimensional vectors are neither padded nor normalized.
    """
    genes, texts, groups = _inputs(gene_ids, descriptions, description_available)
    if missing_token != "gene":
        raise ValueError("The shared all-OOV fallback must be the pretrained literal 'gene'")
    if not isinstance(lowercase_fallback, bool):
        raise ValueError("lowercase_fallback must be boolean")
    checkpoint = Path(checkpoint_path)
    identity = _verify_checkpoint(checkpoint, checkpoint_sha256, checkpoint_md5)
    tokenized = [tokenize_description(text) for text in texts]
    unique = set(token for tokens in tokenized for token in tokens)
    required = unique | {missing_token}
    if lowercase_fallback:
        required |= {token.lower() for token in unique}
    vectors, loader_metadata = load_required_word2vec_vectors(
        checkpoint, required, expected_dimension=expected_dimension, progress=progress)
    fallback = vectors.get(missing_token)
    if fallback is None or not np.any(fallback):
        raise ValueError("Checkpoint must contain a finite nonzero pretrained 'gene' fallback vector")
    features = np.empty((len(genes), loader_metadata["hidden_size"]), dtype=np.float32)
    rows, oov_counts = [], Counter()
    for index, (gene, tokens, group) in enumerate(zip(genes, tokenized, groups)):
        matches, matched_tokens, exact_count, lowercase_count = [], set(), 0, 0
        for token in tokens:
            if token in vectors:
                matches.append(vectors[token])
                matched_tokens.add(token)
                exact_count += 1
            elif lowercase_fallback and token.lower() in vectors:
                matches.append(vectors[token.lower()])
                matched_tokens.add(token)
                lowercase_count += 1
            else:
                oov_counts[token] += 1
        features[index] = np.mean(matches, axis=0, dtype=np.float64) if matches else fallback
        rows.append({"gene_id": gene, "description_available": group,
                     "token_count": len(tokens), "matched_token_count": len(matches),
                     "oov_token_count": len(tokens) - len(matches),
                     "exact_case_match_count": exact_count,
                     "lowercase_fallback_count": lowercase_count,
                     "all_oov_fallback": not bool(matches),
                     "_tokens": set(tokens), "_matched_tokens": matched_tokens})
    if not np.isfinite(features).all():
        raise ValueError("Word2Vec pooling produced nonfinite float32 features")
    coverage = {"all_genes": _coverage_summary(rows)}
    if description_available is not None:
        coverage["functional_description"] = _coverage_summary([row for row in rows if row["description_available"]])
        coverage["identifier_only"] = _coverage_summary([row for row in rows if not row["description_available"]])
    for row in rows:
        del row["_tokens"], row["_matched_tokens"]
    metadata = {
        "schema_version": SCHEMA_VERSION, "encoder": "classic_word2vec_frozen_token_mean",
        "checkpoint_path": str(checkpoint.resolve()), "checkpoint": identity,
        "checkpoint_source": dict(PUBMED_WORD2VEC) if identity["md5"] == PUBMED_WORD2VEC["md5"] else {"model": "caller_supplied_binary_checkpoint", "algorithm": "caller_must_verify_classic_word2vec_provenance"},
        **loader_metadata,
        "pooling": "arithmetic_mean_of_matched_token_occurrences_float64_accumulator",
        "tokenizer": {"pattern": TOKEN_PATTERN, "unicode": True, "case_lookup": "exact_then_lowercase" if lowercase_fallback else "exact", "stopwords_removed": False, "truncation": False},
        "all_oov_policy": "shared_pretrained_literal_gene_vector", "fallback_token": missing_token,
        "padding": "none_native_dimensions", "normalization": "none_runner_harmonizes_all_arms",
        "frozen": True, "trained_on_project_data": False, "generated_text": False,
        "random_gene_id_embeddings": False, "all_genes_retained": True,
        "gene_count": len(genes), "gene_order_sha256": _object_sha256(genes),
        "descriptions_sha256": _object_sha256(texts),
        "description_available_sha256": _object_sha256(groups),
        "coverage": coverage, "top_oov_tokens": [{"token": token, "count": count} for token, count in oov_counts.most_common(100)],
        "per_gene_coverage": rows,
    }
    return features, metadata


def _load_nodes(path: Path):
    genes, texts, groups = [], [], []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or not {"gene_id", "description", "description_available"}.issubset(reader.fieldnames):
            raise ValueError("nodes.tsv must contain gene_id, description and description_available")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("Duplicate nodes.tsv column names")
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Malformed nodes.tsv record at line {reader.line_num}")
            available = row["description_available"].strip().lower()
            if available not in {"true", "false", "1", "0"}:
                raise ValueError(f"Invalid description_available at line {reader.line_num}")
            genes.append(row["gene_id"])
            texts.append(row["description"])
            groups.append(available in {"true", "1"})
    return _inputs(genes, texts, groups)


def _write_json(path: Path, value: Any):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(_json_bytes(value) + b"\n")
    temporary.replace(path)


def _prepare_word2vec_features_locked(
    nodes_path: str | Path,
    output_dir: str | Path,
    model_path: str | Path,
    *,
    expected_gene_count: int = 78414,
    checkpoint_sha256: str | None = None,
    checkpoint_md5: str | None = None,
    expected_dimension: int = 200,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    """Build or integrity-check/resume native features and the coverage audit.

    ``manifest.json`` is written last as the completion marker. A completed cache
    bound to different inputs/checkpoints or altered outputs raises an error;
    partial output without a marker is safely regenerated. No network is used.
    """
    nodes, checkpoint, output = Path(nodes_path), Path(model_path), Path(output_dir)
    genes, texts, groups = _load_nodes(nodes)
    if len(genes) != expected_gene_count:
        raise ValueError(f"Expected {expected_gene_count} genes, found {len(genes)}")
    identity = _verify_checkpoint(checkpoint, checkpoint_sha256, checkpoint_md5)
    binding = {"schema_version": SCHEMA_VERSION, "nodes_sha256": _file_digests(nodes)["sha256"],
               "gene_count": len(genes), "gene_order_sha256": _object_sha256(genes),
               "descriptions_sha256": _object_sha256(texts),
               "description_available_sha256": _object_sha256(groups),
               "checkpoint": identity, "expected_dimension": expected_dimension,
               "token_pattern": TOKEN_PATTERN, "case_lookup": "exact_then_lowercase",
               "all_oov_policy": "shared_pretrained_literal_gene_vector"}
    marker = output / "manifest.json"
    if marker.exists():
        manifest = json.loads(marker.read_text())
        if manifest.get("complete") is not True or manifest.get("binding") != binding:
            raise ValueError("Completed Word2Vec cache input/checkpoint binding changed")
        for name, expected in manifest["outputs"].items():
            if _file_digests(output / name)["sha256"] != expected:
                raise ValueError(f"Completed Word2Vec cache output changed: {name}")
        features = np.load(output / "native_features.npy", allow_pickle=False, mmap_mode="r")
        if features.shape != (len(genes), expected_dimension) or features.dtype != np.float32 or not np.isfinite(features).all():
            raise ValueError("Completed Word2Vec cache has invalid feature matrix")
        return genes, features, json.loads((output / "feature_metadata.json").read_text())
    features, metadata = encode_word2vec_descriptions(
        genes, texts, checkpoint, checkpoint_sha256=identity["sha256"],
        checkpoint_md5=identity["md5"], description_available=groups,
        expected_dimension=expected_dimension, progress=progress)
    metadata.update({"nodes_path": str(nodes.resolve()), "nodes_sha256": binding["nodes_sha256"]})
    rows = metadata.pop("per_gene_coverage")
    metadata["per_gene_coverage_file"] = "token_coverage.tsv"
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "native_features.npy.tmp"
    with temporary.open("wb") as handle:
        np.save(handle, features, allow_pickle=False)
    temporary.replace(output / "native_features.npy")
    audit_tmp = output / "token_coverage.tsv.tmp"
    with audit_tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    audit_tmp.replace(output / "token_coverage.tsv")
    _write_json(output / "feature_metadata.json", metadata)
    outputs = {name: _file_digests(output / name)["sha256"] for name in
               ("native_features.npy", "feature_metadata.json", "token_coverage.tsv")}
    _write_json(marker, {"complete": True, "binding": binding, "gene_order_sha256": binding["gene_order_sha256"],
                         "features_sha256": outputs["native_features.npy"], "outputs": outputs})
    return genes, features, metadata


def prepare_word2vec_features(
    nodes_path: str | Path,
    output_dir: str | Path,
    model_path: str | Path,
    *,
    expected_gene_count: int = 78414,
    checkpoint_sha256: str | None = None,
    checkpoint_md5: str | None = None,
    expected_dimension: int = 200,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    """Prepare or verify native features while excluding concurrent writers.

    A separate CPU precomputation and the full experiment runner may safely ask
    for the same cache: the second process waits, then verifies the completed
    cache. A completion marker is written only after all outputs are committed.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".feature_cache.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _prepare_word2vec_features_locked(
            nodes_path, output, model_path, expected_gene_count=expected_gene_count,
            checkpoint_sha256=checkpoint_sha256, checkpoint_md5=checkpoint_md5,
            expected_dimension=expected_dimension, progress=progress)
