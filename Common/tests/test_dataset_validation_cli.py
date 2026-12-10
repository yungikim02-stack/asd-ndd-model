"""Exercise user-selected I/O, other cohorts, and protection of source counts."""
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

SCRIPT = Path(__file__).resolve().parents[2] / "Common/scripts/02_data/dataset_validation.py"


def create_input(path, custom_columns=False, defect=None, counts_layer=True):
    obs = pd.DataFrame({
        "donor_id": np.repeat([f"d{i}" for i in range(6)], 2),
        "condition": ["Control"] * 6 + ["NDD"] * 6,
        "cell_type": ["neuron", "glia"] * 6,
    }, index=[f"cell_{i}" for i in range(12)])
    if defect == "donor_condition":
        obs.loc["cell_0", "condition"] = "NDD"
    if custom_columns:
        obs = obs.rename(columns={"donor_id": "participant", "condition": "diagnosis", "cell_type": "annotation"})
    counts = sparse.csr_matrix(np.tile([[2.0, 0.0, 1.0], [0.0, 1.0, 0.0]], (6, 1)), dtype=np.float32)
    if defect == "normalized_counts":
        counts.data[0] = 1.25
    data = ad.AnnData(counts, obs=obs)
    if counts_layer:
        data.layers["counts"] = data.X.copy()
    data.write_h5ad(path)


def run_cli(tmp_path, *args, answers=None):
    kwargs = {"input": answers} if answers is not None else {"stdin": subprocess.DEVNULL}
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        cwd=tmp_path, capture_output=True, text=True, timeout=45, **kwargs,
    )


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_custom_paths_columns_and_non_asd_conditions(tmp_path):
    source = tmp_path / "another cohort.h5ad"
    output = tmp_path / "chosen folder" / "chosen name.json"
    create_input(source, custom_columns=True)
    original_hash = file_hash(source)
    result = run_cli(tmp_path, "--input", source, "--output", output,
                     "--donor-key", "participant", "--condition-key", "diagnosis", "--cell-type-key", "annotation")
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text())
    assert report["donors_by_condition"] == {"Control": 3, "NDD": 3}
    assert report["source"] == str(source)
    folds = pd.read_csv(output.with_suffix(".donor_folds.tsv"), sep="\t")
    assert len(folds) == 6 and folds.participant.is_unique
    assert set(folds.fold) == {0, 1, 2}
    assert folds.groupby("fold").diagnosis.nunique().eq(2).all()
    assert file_hash(source) == original_hash


def test_interactive_input_and_output_names(tmp_path):
    source = tmp_path / "input with spaces.h5ad"
    output_stem = tmp_path / "named output" / "my result"
    create_input(source)
    result = run_cli(tmp_path, answers=f'"{source}"\n"{output_stem}"\n')
    assert result.returncode == 0, result.stderr
    assert json.loads(output_stem.with_suffix(".json").read_text())["cells"] == 12
    assert output_stem.with_suffix(".donor_folds.tsv").is_file()


def test_output_required_when_stdin_is_unavailable(tmp_path):
    source = tmp_path / "input.h5ad"
    create_input(source)
    result = run_cli(tmp_path, "--input", source)
    assert result.returncode == 2
    assert "Missing --output" in result.stderr


def test_input_cannot_be_used_as_output(tmp_path):
    source = tmp_path / "input.h5ad"
    create_input(source)
    original_hash = file_hash(source)
    result = run_cli(tmp_path, "--input", source, "--output", source)
    assert result.returncode != 0
    assert "must not overwrite the input" in result.stderr
    assert file_hash(source) == original_hash


def test_existing_output_directory_requires_a_filename(tmp_path):
    source = tmp_path / "input.h5ad"
    folder = tmp_path / 'reports'
    folder.mkdir()
    create_input(source)
    result = run_cli(tmp_path, "--input", source, "--output", folder)
    assert result.returncode == 2
    assert "must be a filename" in result.stderr
    assert not folder.with_suffix(".json").exists()


@pytest.mark.parametrize("defect", ["donor_condition", "normalized_counts"])
def test_invalid_data_does_not_produce_results(tmp_path, defect):
    source = tmp_path / "invalid.h5ad"
    output = tmp_path / "invalid-report.json"
    create_input(source, defect=defect)
    result = run_cli(tmp_path, "--input", source, "--output", output)
    assert result.returncode != 0
    assert not output.exists()
    assert not output.with_suffix(".donor_folds.tsv").exists()


def test_raw_counts_in_x(tmp_path):
    source = tmp_path / "x-counts.h5ad"
    output = tmp_path / "x-report.json"
    create_input(source, counts_layer=False)
    result = run_cli(tmp_path, "--input", source, "--output", output, "--counts-layer", "X")
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text())["counts_layer"] == "X"
