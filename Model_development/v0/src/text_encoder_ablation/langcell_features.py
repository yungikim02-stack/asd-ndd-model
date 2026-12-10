"""Frozen official LangCell TEXT features for the gene-description ablation.

The official representation is final-layer CLS -> pretrained ``text_proj``
(768 -> 256) -> L2 normalization.  The default 768-column result appends zeros
to that 256-vector, preserving its norms and pairwise inner products.  No cell
encoder, cell vocabulary, new projection, or generated description is used.

Importing this module does not load a model.  ``encode_langcell_features`` writes
the existing v0 feature-cache format and checksummed, atomic batch checkpoints.
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import types
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import nn

from biobert_graph_contrastive.priors import load_feature_cache, save_feature_cache


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_NODES = ROOT / "Model_development/v0/assets/full_master_prior_20261126/nodes.tsv"
DEFAULT_CHECKPOINT = ROOT / "LLM_pilot/assets/LangCell/ckpt"
DEFAULT_TOKENIZER = ROOT / "LLM_pilot/assets/LangCell/tokenizer"
DEFAULT_UTILS = ROOT / "LLM_pilot/models/LangCell/LangCell-annotation-zeroshot/utils.py"
LANGCELL_HIDDEN_DIM = 768
LANGCELL_NATIVE_DIM = 256
SCHEMA_VERSION = 1
# These hashes were recorded when the official Google Drive assets were fetched
# (LLM_pilot/assets/manifest.json, 2026-11-06).  Pin default production assets;
# explicit alternate directories remain useful for controlled CPU-only tests.
_OFFICIAL_ASSET_HASHES = {
    "ckpt/text_bert/config.json": "34c09ace9b1ca1d72790e5b2a484843d20ed8fbdab77a782ecec5d2d117c7061",
    "ckpt/text_bert/pytorch_model.bin": "3107db2fe0278c9c338b78782048c1a804d46f679c2a66ada32a961e4989ceda",
    "ckpt/text_proj.bin": "5c61c5ba25d5836bb807481770172613b133a9557335d64b829340fc321f38df",
    "tokenizer/added_tokens.json": "03265589785d536d35b6b00a569317a12e2717396943fee67828e5e34c7b8db1",
    "tokenizer/special_tokens_map.json": "88233a9cc0b66529eaeba0f1c4d28447d94e9cc7d35e5d4bda4410645aee8ac7",
    "tokenizer/tokenizer_config.json": "c316b23c2b4ff6c8543d8a17e73376aaa5e11277736bb40e0c86cd472f62d3a4",
    "tokenizer/vocab.txt": "79489a52be45e6fa033521e8ce8e4f62aedc0a742ee2aa6fc04667e5b0b1454d",
}


def _json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha(array: np.ndarray) -> str:
    return _sha(np.asarray(array, dtype="<f4").tobytes(order="C"))


def _inputs(gene_ids: Sequence[str], descriptions: Sequence[str]):
    if isinstance(gene_ids, (str, bytes)) or isinstance(descriptions, (str, bytes)):
        raise ValueError("gene_ids and descriptions must be ordered sequences")
    genes, texts = list(gene_ids), list(descriptions)
    if not genes or len(genes) != len(texts):
        raise ValueError("Nonempty gene_ids and descriptions must have equal length")
    if any(not isinstance(g, str) or not g or g != g.strip() for g in genes):
        raise ValueError("Gene IDs must be nonempty strings without surrounding whitespace")
    if len(set(genes)) != len(genes):
        raise ValueError("Gene IDs must be unique")
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Every gene must have a nonempty description")
    # Deliberately preserve supplied strings byte-for-byte, including whitespace.
    return genes, texts


def load_exact_node_descriptions(
    path: str | Path = DEFAULT_NODES, expected_gene_count: int | None = 78_414,
) -> tuple[list[str], list[str]]:
    """Load the complete reference TSV without modifying description strings."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)) or not {"gene_id", "description"} <= set(columns):
            raise ValueError("Node TSV must contain unique gene_id and description columns")
        genes, texts = [], []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed node TSV row at line {reader.line_num}")
            genes.append(row["gene_id"])
            texts.append(row["description"])
    genes, texts = _inputs(genes, texts)
    if expected_gene_count is not None and len(genes) != expected_gene_count:
        raise ValueError(f"Expected all {expected_gene_count} genes, found {len(genes)}")
    return genes, texts


def _positive_int(value: Any, name: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _assets(checkpoint: Path, tokenizer: Path, utils: Path) -> dict[str, Any]:
    required = [checkpoint / "text_bert/config.json", checkpoint / "text_bert/pytorch_model.bin",
                checkpoint / "text_proj.bin", utils]
    if not tokenizer.is_dir():
        raise FileNotFoundError(tokenizer)
    required.extend(sorted(p for p in tokenizer.iterdir() if p.is_file()))
    if not (tokenizer / "vocab.txt").is_file():
        raise FileNotFoundError(tokenizer / "vocab.txt")
    # The official notebook is provenance, not an inference dependency.
    notebook = utils.with_name("zero-shot.ipynb")
    if notebook.is_file():
        required.append(notebook)
    result = {}
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
        absolute = path.resolve()
        digest = _file_sha(path)
        relative = str(absolute.relative_to(DEFAULT_CHECKPOINT.parent)) if (
            DEFAULT_CHECKPOINT.parent in absolute.parents) else None
        expected = _OFFICIAL_ASSET_HASHES.get(relative)
        if expected is not None and digest != expected:
            raise ValueError(f"Default LangCell asset differs from the recorded official SHA256: {absolute}")
        result[str(absolute)] = {"bytes": path.stat().st_size, "sha256": digest,
                                 "recorded_official_sha256": expected}
    return result


def _load_official_text_classes(path: Path) -> types.ModuleType:
    """Execute official BERT code while omitting unused cell preprocessing.

    The official utils.py bundles its text classes with Geneformer collators.
    Selecting its original AST nodes avoids that unrelated package dependency;
    no selected class or function body is rewritten.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    kept = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "geneformer":
            continue
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
            and target.value.id == "token_dictionary" for target in node.targets
        ):
            continue
        if isinstance(node, ast.ClassDef) and node.name.startswith("LangCell"):
            continue
        kept.append(node)
    tree.body = kept
    module = types.ModuleType("langcell_official_text_only")
    module.__file__ = str(path)
    exec(compile(tree, str(path), "exec"), module.__dict__)
    if not hasattr(module, "BertModel"):
        raise ValueError("Official LangCell utils.py does not define BertModel")
    return module


class _OfficialTextPooler(nn.Module):
    """Exact CLS/linear/L2 computation in the official zero-shot notebook."""

    def __init__(self, state: dict[str, torch.Tensor]):
        super().__init__()
        if set(state) != {"weight", "bias"} or tuple(state["weight"].shape) != (256, 768):
            raise ValueError("Expected official text_proj weight [256,768] and bias [256]")
        self.proj = nn.Linear(LANGCELL_HIDDEN_DIM, LANGCELL_NATIVE_DIM)
        self.proj.load_state_dict(state, strict=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(self.proj(hidden_states[:, 0]), dim=-1)


def _load_components(checkpoint: Path, tokenizer_dir: Path, utils: Path):
    import transformers
    from transformers import BertTokenizer

    official = _load_official_text_classes(utils)
    model, loading = official.BertModel.from_pretrained(
        checkpoint / "text_bert", local_files_only=True, output_loading_info=True,
        add_pooling_layer=True,
    )
    bad = {key: [name for name in loading.get(key, []) if not name.startswith("pooler.")]
           for key in ("missing_keys", "unexpected_keys")}
    if any(bad.values()) or loading.get("mismatched_keys") or loading.get("error_msgs"):
        raise ValueError(f"LangCell text checkpoint loading mismatch: {loading}")
    if getattr(model.config, "hidden_size", None) != LANGCELL_HIDDEN_DIM:
        raise ValueError("Expected official LangCell 768-dimensional text BERT")
    state = torch.load(checkpoint / "text_proj.bin", map_location="cpu", weights_only=True)
    model.pooler = _OfficialTextPooler(state)
    tokenizer = BertTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    if tokenizer.bos_token != "[DEC]" or "[ENC]" not in tokenizer.additional_special_tokens:
        raise ValueError("LangCell tokenizer lacks official [DEC]/[ENC] special tokens")
    tokenizer.enc_token_id = tokenizer.convert_tokens_to_ids("[ENC]")
    return model, tokenizer, {"transformers_version": transformers.__version__,
                              "checkpoint_loading_info": loading}


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".json", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(_json(value) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _cache_lock(path: Path):
    # The workflow is Linux-only; flock releases automatically on interruption.
    import fcntl
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"LangCell feature writer already active: {path}") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _validate_batch(array: np.ndarray, rows: int, width: int) -> np.ndarray:
    if array.shape != (rows, width) or array.dtype != np.float32 or not np.isfinite(array).all():
        raise ValueError("LangCell returned invalid shape, dtype, or nonfinite features")
    if not np.allclose(np.linalg.norm(array, axis=1), 1.0, rtol=2e-5, atol=2e-5):
        raise ValueError("LangCell aligned text features must have unit L2 norm")
    if width > LANGCELL_NATIVE_DIM and np.any(array[:, LANGCELL_NATIVE_DIM:] != 0):
        raise ValueError("LangCell common-width adaptation must append exact zeros")
    return array


def _save_chunk(path: Path, array: np.ndarray, identity: str, start: int) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
        np.savez_compressed(handle, embeddings=array, identity=np.asarray(identity),
                            start=np.asarray(start), sha256=np.asarray(_array_sha(array)))
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_chunk(path: Path, identity: str, start: int, rows: int, width: int) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"embeddings", "identity", "start", "sha256"}:
            raise ValueError(f"Invalid LangCell resumable chunk: {path}")
        array = archive["embeddings"]
        if archive["identity"].item() != identity or archive["start"].item() != start:
            raise ValueError(f"LangCell resumable chunk identity mismatch: {path}")
        if archive["sha256"].item() != _array_sha(array):
            raise ValueError(f"LangCell resumable chunk checksum mismatch: {path}")
    return _validate_batch(array, rows, width)


def encode_langcell_features(
    gene_ids: Sequence[str], descriptions: Sequence[str], output_path: str | Path, *,
    device: str | torch.device = "cpu", batch_size: int = 32, max_length: int = 256,
    common_dim: int = 768, checkpoint_dir: str | Path | None = None,
    tokenizer_dir: str | Path | None = None, official_utils_path: str | Path | None = None,
    nodes_tsv: str | Path | None = DEFAULT_NODES, expected_gene_count: int | None = 78_414,
    progress: Callable[[int, int], None] | None = None, resume: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Encode every supplied description with the official frozen text encoder.

    Default guards require exactly the original 78,414 node IDs and strings.
    Set ``nodes_tsv=None, expected_gene_count=None`` only for independent inputs
    or synthetic tests.  ``common_dim=256`` returns the native official output;
    larger widths append exact zeros.  Resume refuses changed inputs, settings,
    assets, or corrupt chunks.  Device allocation is the caller's responsibility.
    """
    genes, texts = _inputs(gene_ids, descriptions)
    for value, name, minimum in [(batch_size, "batch_size", 1), (max_length, "max_length", 2),
                                  (common_dim, "common_dim", LANGCELL_NATIVE_DIM)]:
        _positive_int(value, name, minimum)
    if max_length > 512:
        raise ValueError("LangCell text BERT supports at most 512 tokens")
    if expected_gene_count is not None:
        _positive_int(expected_gene_count, "expected_gene_count")
        if len(genes) != expected_gene_count:
            raise ValueError(f"Expected all {expected_gene_count} genes, found {len(genes)}")
    reference = None
    if nodes_tsv is not None:
        node_path = Path(nodes_tsv).expanduser().resolve()
        original_genes, original_texts = load_exact_node_descriptions(node_path, expected_gene_count)
        if genes != original_genes or texts != original_texts:
            raise ValueError("Gene IDs or description strings differ from the complete reference node TSV")
        reference = {"path": str(node_path), "sha256": _file_sha(node_path)}
    output = Path(output_path).expanduser().resolve()
    if output.suffix != ".npz":
        raise ValueError("output_path must end in .npz")
    checkpoint = Path(checkpoint_dir or DEFAULT_CHECKPOINT).expanduser().resolve()
    tokenizer_path = Path(tokenizer_dir or DEFAULT_TOKENIZER).expanduser().resolve()
    utils = Path(official_utils_path or DEFAULT_UTILS).expanduser().resolve()
    selected_device = torch.device(device)
    import transformers

    spec = {
        "schema_version": SCHEMA_VERSION, "encoder": "langcell_official_text",
        "official_source": "https://github.com/PharMolix/LangCell",
        "official_checkpoint_source": "https://drive.google.com/drive/folders/1cuhVG9v0YoAnjW-t_WMpQQguajumCBTp",
        "modality": "text", "mode": "text", "checkpoint_dir": str(checkpoint),
        "tokenizer_dir": str(tokenizer_path), "official_utils_path": str(utils),
        "assets": _assets(checkpoint, tokenizer_path, utils), "nodes_tsv": reference,
        "gene_count": len(genes), "gene_order_sha256": _sha(_json(genes)),
        "descriptions_sha256": _sha(_json(texts)), "batch_size": batch_size,
        "max_length": max_length, "device": str(selected_device),
        "hidden_size": LANGCELL_HIDDEN_DIM, "native_feature_dim": LANGCELL_NATIVE_DIM,
        "feature_dim": common_dim, "pooling": "final_hidden_state_cls_pretrained_text_proj_l2",
        "normalization": "l2_unit_norm",
        "projection": "official_pretrained_text_proj_768_to_256",
        "dimension_adapter": "identity" if common_dim == LANGCELL_NATIVE_DIM else "append_exact_zeros",
        "dimension_adapter_preserves": "L2_norms_inner_products_pairwise_distances",
        "wrapper_loading": "unchanged_official_text_AST_without_unused_geneformer_cell_preprocessing",
        "frozen": True, "eval_mode": True, "inference_mode": True,
        "local_files_only": True, "generated_text": False, "description_strings_modified": False,
        "all_genes_retained": True, "torch_version": str(torch.__version__),
        "transformers_version": str(transformers.__version__),
        "implementation_sha256": _file_sha(Path(__file__)),
    }
    identity = _sha(_json(spec))
    output.parent.mkdir(parents=True, exist_ok=True)
    parts = output.with_suffix(".parts")
    parts.mkdir(exist_ok=True)
    with _cache_lock(parts / "writer.lock"):
        if not resume and (output.exists() or output.with_suffix(".json").exists()
                           or (parts / "run.json").exists()):
            raise FileExistsError("LangCell output/checkpoints already exist and resume=False")
        if output.exists() and output.with_suffix(".json").exists():
            saved_genes, array, metadata = load_feature_cache(output)
            if saved_genes != genes or metadata.get("run_identity") != identity or metadata.get("spec") != spec:
                raise ValueError("Completed LangCell feature cache differs from requested inputs/settings/assets")
            _validate_batch(array, len(genes), common_dim)
            if progress is not None:
                progress(len(genes), len(genes))
            return array, metadata
        run_path = parts / "run.json"
        if run_path.exists():
            run = json.loads(run_path.read_text(encoding="utf-8"))
            if run.get("identity") != identity or run.get("spec") != spec:
                raise ValueError("LangCell resume settings, inputs, or assets differ")
        else:
            _atomic_json(run_path, {"identity": identity, "spec": spec})
        embeddings = np.empty((len(genes), common_dim), dtype=np.float32)
        model = tokenizer = None
        extra: dict[str, Any] = {}
        started = time.monotonic()
        resumed_rows = encoded_rows = 0
        with torch.inference_mode():
            for start in range(0, len(genes), batch_size):
                end = min(start + batch_size, len(genes))
                chunk_path = parts / f"batch_{start:08d}_{end:08d}.npz"
                if chunk_path.exists():
                    batch = _load_chunk(chunk_path, identity, start, end - start, common_dim)
                    resumed_rows += end - start
                else:
                    if model is None:
                        model, tokenizer, extra = _load_components(checkpoint, tokenizer_path, utils)
                        model.requires_grad_(False)
                        model.eval()
                        model.to(device=selected_device, dtype=torch.float32)
                        if model.training or any(p.requires_grad for p in model.parameters()):
                            raise ValueError("LangCell text model must remain frozen in evaluation mode")
                    tokens = tokenizer(texts[start:end], padding=True, truncation=True,
                                       max_length=max_length, return_tensors="pt")
                    tokens = {key: value.to(selected_device) for key, value in tokens.items()}
                    if "attention_mask" not in tokens or torch.any(tokens["attention_mask"].sum(1) < 2):
                        raise ValueError("LangCell tokenizer returned invalid attention masks")
                    native = model(**tokens, mode="text", return_dict=True).pooler_output
                    if tuple(native.shape) != (end - start, LANGCELL_NATIVE_DIM):
                        raise ValueError("LangCell text pooler must return [batch,256] aligned embeddings")
                    native_array = native.to(device="cpu", dtype=torch.float32).numpy()
                    batch = np.zeros((end - start, common_dim), dtype=np.float32)
                    batch[:, :LANGCELL_NATIVE_DIM] = native_array
                    _validate_batch(batch, end - start, common_dim)
                    _save_chunk(chunk_path, batch, identity, start)
                    encoded_rows += end - start
                embeddings[start:end] = batch
                if progress is not None:
                    progress(end, len(genes))
        _validate_batch(embeddings, len(genes), common_dim)
        metadata = dict(spec, spec=spec, run_identity=identity,
                        embeddings_sha256=_array_sha(embeddings),
                        completed=True, resumed_gene_count=resumed_rows,
                        encoded_gene_count_this_invocation=encoded_rows,
                        elapsed_seconds_this_invocation=time.monotonic() - started,
                        runtime=extra)
        save_feature_cache(output, genes, embeddings, metadata)
        return embeddings, metadata


# A short alias is useful to direct callers migrating from encode_descriptions.
encode_langcell = encode_langcell_features
