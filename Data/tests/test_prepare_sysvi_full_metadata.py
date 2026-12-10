"""Synthetic metadata-only checks for the fixed full-master evaluation panel."""
from importlib import util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def module():
    path = Path(__file__).resolve().parents[1] / "scripts/prepare_sysvi_full_metadata.py"
    spec = util.spec_from_file_location("sysvi_metadata_panel_test", path)
    result = util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def fixture_rows(n=1200):
    rows = np.arange(n)
    known = rows < 900
    donor = np.where(known, np.char.add("donor_", (rows % 12).astype(str)), "")
    return pd.DataFrame({
        "master_row": rows, "cell_id": [f"cell_{i}" for i in rows],
        "dataset": np.array(["source_A", "source_B", "source_C"])[rows % 3],
        "study_id": "study", "donor_id": donor,
        "broad_cell_type": np.where((rows // 3) % 2, "Astrocyte", "Oligodendrocyte"),
        "region": "original cortex", "coarse_region": "Cerebral_cortex",
        "class_label": np.where(known, np.where((rows % 12) < 6, "Control", "ASD"), ""),
        "class_index": np.where(known, (rows % 12 >= 6).astype(int), -1),
        "model_split": np.where(known, "train", "readout_only"),
        "supervised_eligible": known,
    })


def write_fixture(tmp_path, frame):
    source = tmp_path / "metadata.tsv.gz"
    frame.to_csv(source, sep="\t", index=False, compression="gzip")
    return source


def test_hash_panel_is_chunk_independent_and_preserves_source_rows(module, tmp_path):
    frame = fixture_rows()
    source = write_fixture(tmp_path, frame)
    module.EXPECTED_ROWS = len(frame)
    module.CHUNK_ROWS = 37
    first = module.prepare_panel(source, tmp_path / "first", max_cells=360)
    module.CHUNK_ROWS = 211
    second = module.prepare_panel(source, tmp_path / "second", max_cells=360)
    a, b = np.load(first["panel_rows"]), np.load(second["panel_rows"])
    assert np.array_equal(a, b)
    assert np.all(np.diff(a) > 0)
    assert len(a) <= 360
    actual = pd.read_csv(first["panel_metadata"], sep="\t", keep_default_na=False)
    expected = frame.iloc[a][module.COLUMNS].reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
    assert set(actual.dataset) == set(frame.dataset)
    assert actual.loc[actual.supervised_eligible].groupby("donor_id").size().min() >= 16
    assert actual.loc[actual.donor_id.ne("")].groupby("donor_id").size().max() <= 128
    assert actual.loc[actual.donor_id.eq("")].groupby("dataset").size().max() <= 128


def test_unknown_donor_cap_is_per_source_not_one_shared_unknown_person(module, tmp_path):
    frame = fixture_rows().iloc[900:].copy().reset_index(drop=True)
    frame.master_row = np.arange(len(frame))
    source = write_fixture(tmp_path, frame)
    module.EXPECTED_ROWS = len(frame)
    result = module.prepare_panel(source, tmp_path / "panel", max_cells=500)
    panel = pd.read_csv(result["panel_metadata"], sep="\t", keep_default_na=False)
    assert set(panel.dataset) == {"source_A", "source_B", "source_C"}
    assert panel.groupby("dataset").size().max() <= 128
    assert len(panel) == 300


def test_out_of_order_master_metadata_fails_closed(module, tmp_path):
    frame = fixture_rows().iloc[:50].copy()
    frame.loc[10, "master_row"] = 999
    source = write_fixture(tmp_path, frame)
    module.EXPECTED_ROWS = len(frame)
    with pytest.raises(ValueError, match="contiguous master row"):
        module.prepare_panel(source, tmp_path / "panel")


def test_panel_does_not_silently_drop_supervised_donor_reservations(module, tmp_path):
    frame = fixture_rows()
    source = write_fixture(tmp_path, frame)
    module.EXPECTED_ROWS = len(frame)
    with pytest.raises(ValueError, match="cannot fit"):
        module.prepare_panel(source, tmp_path / "panel", max_cells=100)


def test_cache_reuse_and_artifact_mutation_detection(module, tmp_path):
    frame = fixture_rows()
    source = write_fixture(tmp_path, frame)
    module.EXPECTED_ROWS = len(frame)
    result = module.prepare_panel(source, tmp_path / "panel", max_cells=360)
    assert module.prepare_panel(source, tmp_path / "panel", max_cells=360) == result
    with Path(result["panel_rows"]).open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="Cached evaluation panel changed"):
        module.prepare_panel(source, tmp_path / "panel", max_cells=360)


def test_missing_source_or_invalid_eligibility_is_rejected(module, tmp_path):
    frame = fixture_rows().iloc[:50].copy()
    frame.loc[0, "supervised_eligible"] = "maybe"
    source = write_fixture(tmp_path, frame)
    module.EXPECTED_ROWS = len(frame)
    with pytest.raises(ValueError, match="explicit boolean"):
        module.prepare_panel(source, tmp_path / "panel")


def test_source_identity_is_verified_after_stream(module, tmp_path, monkeypatch):
    frame = fixture_rows().iloc[:60].copy()
    source = write_fixture(tmp_path, frame)
    module.EXPECTED_ROWS = len(frame)
    original = module._identity
    calls = 0
    def changing(path):
        nonlocal calls
        calls += 1
        result = original(path)
        if calls > 1:
            result["mtime_ns"] += 1
        return result
    monkeypatch.setattr(module, "_identity", changing)
    with pytest.raises(RuntimeError, match="changed while building"):
        module.prepare_panel(source, tmp_path / "panel")
