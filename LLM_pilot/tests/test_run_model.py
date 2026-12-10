"""Check numerical projections, count reading, and user-facing run artifacts."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Common/src"))
from asd_ndd.model_io import CountReader

SCRIPT = ROOT / "LLM_pilot/scripts/02_embedding/run_model.py"
COUNTS = np.array([[1, 3, 2, 0, 5, 7], [2, 1, 0, 3, 2, 1], [4, 0, 1, 1, 1, 1], [1, 1, 3, 2, 1, 0]], dtype=np.float32)


def input_file(tmp_path, encoding="csr"):
    path = tmp_path / f"input {encoding}.h5ad"
    matrix = COUNTS if encoding == "dense" else sparse.csr_matrix(COUNTS) if encoding == "csr" else sparse.csc_matrix(COUNTS)
    data = ad.AnnData(matrix, obs=pd.DataFrame(index=[f"cell_{i}" for i in range(len(COUNTS))]))
    data.var_names = [f"feature_{i}" for i in range(6)]
    data.var["gene_symbol"] = ["A", "A", "B", "C", "", ""]
    data.layers["counts"] = data.X.copy()
    data.write_h5ad(path)
    return path


def execute(tmp_path, *args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], cwd=tmp_path, stdin=subprocess.DEVNULL,
                          text=True, capture_output=True, timeout=60)


@pytest.mark.parametrize("encoding", ["csr", "csc", "dense"])
def test_backed_count_reading_preserves_selected_rows(tmp_path, encoding):
    path = input_file(tmp_path, encoding)
    reader = CountReader(path)
    try:
        assert np.array_equal(reader.block([0, 2]).toarray(), COUNTS[[0, 2]])
        assert np.array_equal(reader.block([1, 2, 3]).toarray(), COUNTS[[1, 2, 3]])
    finally:
        reader.close()


@pytest.mark.parametrize("pooling", ["aa", "wa"])
def test_genept_formula_duplicate_summing_and_named_outputs(tmp_path, pooling):
    source = input_file(tmp_path)
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    asset = tmp_path / "test-prior.npz"
    np.savez(asset, genes=np.array(["A", "B", "C"]), embeddings=np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32))
    target = tmp_path / "my results" / "embedding.h5ad"
    result = execute(tmp_path, "--model", "genept", "--input", source, "--output", target,
                     "--asset", asset, "--normalization", "raw", "--pooling", pooling, "--batch-size", 2)
    assert result.returncode == 0, result.stderr
    output = ad.read_h5ad(target)
    expected = np.column_stack([COUNTS[:, 0] + COUNTS[:, 1] + COUNTS[:, 3], COUNTS[:, 2] + COUNTS[:, 3]])
    expected /= 5 if pooling == "aa" else COUNTS.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(output.obsm["X_genept"], expected, rtol=1e-6)
    assert list(output.obs_names) == [f"cell_{i}" for i in range(4)]
    report = json.loads(target.with_suffix(".run.json").read_text())
    assert report["output"] == str(target.resolve())
    assert report["gene_universe_after_aggregation"] == 5
    assert report["disease_labels_used"] is False
    assert target.with_suffix(".genes.tsv").exists()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash


def test_log_transform_is_applied_after_summing_duplicate_genes(tmp_path):
    source = input_file(tmp_path)
    asset = tmp_path / "test-prior.npz"
    np.savez(asset, genes=np.array(["A"]), embeddings=np.ones((1, 1), dtype=np.float32))
    target = tmp_path / "log.h5ad"
    result = execute(tmp_path, "--model", "genept", "--input", source, "--output", target, "--asset", asset)
    assert result.returncode == 0, result.stderr
    expected = np.log1p((COUNTS[:, 0] + COUNTS[:, 1]) / COUNTS.sum(axis=1) * 10000) / 5
    np.testing.assert_allclose(ad.read_h5ad(target).X[:, 0], expected, rtol=1e-6)


def test_input_cannot_be_overwritten_by_an_embedding(tmp_path):
    source = input_file(tmp_path)
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    result = execute(tmp_path, "--model", "pca", "--input", source, "--output", source, "--overwrite")
    assert result.returncode != 0
    assert "must not overwrite" in result.stderr
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash


def test_missing_asset_does_not_create_a_fake_result(tmp_path):
    source = input_file(tmp_path)
    output = tmp_path / "missing.h5ad"
    result = execute(tmp_path, "--model", "genept", "--input", source, "--output", output, "--asset", tmp_path / "absent.pickle")
    assert result.returncode != 0
    assert "asset is missing" in result.stderr
    assert not output.exists()


def test_model_runner_prompts_for_input_and_output(tmp_path):
    source = input_file(tmp_path)
    output = tmp_path / "interactive result"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--model", "pca"], cwd=tmp_path,
        input=f'"{source}"\n"{output}"\n', capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(output.with_suffix(".run.json").read_text())
    assert report["model"] == "pca"
    assert ad.read_h5ad(output.with_suffix(".h5ad")).n_obs == len(COUNTS)
