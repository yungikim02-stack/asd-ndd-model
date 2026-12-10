from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selection_metrics import compute_clinical_selection_metrics, compute_final_donor_metrics


def fixture_data(*, reverse_validation=False, n_types=3):
    rows = []
    embeddings = []
    # Four donors in each split, each with ten cells per type.
    for split, offset in ((2, 0), (1, 4), (0, 8)):
        for local_donor, diagnosis in enumerate((0, 0, 1, 1)):
            value = float(2 * diagnosis - 1)
            if split == 1 and reverse_validation:
                value *= -1
            for cell_type in range(n_types):
                for _ in range(10):
                    rows.append((split, offset + local_donor, diagnosis, cell_type))
                    embeddings.append((value, 0.0))
    rows = np.asarray(rows)
    data = SimpleNamespace(donor=rows[:, 1], diagnosis=rows[:, 2], cell_type=rows[:, 3],
                           names={"donor": [f"D{i}" for i in range(20)],
                                  "cell_type": [f"type{i}" for i in range(n_types)]})
    return np.asarray(embeddings, dtype=np.float32), data, rows[:, 0]


def test_validation_direction_is_not_flipped_to_improve_auc():
    z, data, fold = fixture_data(reverse_validation=True)
    result = compute_clinical_selection_metrics(z, data, fold)
    assert result["clinical_macro"] == 0.0
    assert result["clinical_by_celltype"] == {"type0": 0.0, "type1": 0.0, "type2": 0.0}
    assert result["train_clinical_macro"] == 1.0
    assert result["all_cell_types_valid"]


def test_test_embeddings_and_labels_cannot_change_selection_or_metadata():
    z, data, fold = fixture_data()
    expected = compute_clinical_selection_metrics(z, data, fold)
    z[fold == 0] = np.nan
    # Turn formerly pure test donors into mixed-diagnosis donors.  Their labels
    # must not enter even the mixed-donor exclusion metadata for selection.
    indices = np.flatnonzero(fold == 0)
    data.diagnosis[indices] = np.arange(len(indices)) % 3
    actual = compute_clinical_selection_metrics(z, data, fold)
    assert actual == expected
    assert actual["test_cells_embedded_or_scored"] == 0


def test_axis_weights_donors_equally_and_keeps_original_train_cell_rule():
    rows = []
    vectors = []
    # Cell-weighted control mean is ~0.1, but donor-balanced mean is 5.
    # The cases' mean is 4, so the correct train-only disease axis is negative.
    for donor, dx, value, count in ((0, 0, 0, 100), (1, 0, 10, 1),
                                    (2, 1, 4, 10), (3, 1, 4, 10)):
        rows.extend([(2, donor, dx, 0)] * count)
        vectors.extend([(value, 0.0)] * count)
    for donor, dx, value in ((4, 0, 2), (5, 0, 2), (6, 1, 0), (7, 1, 0)):
        rows.extend([(1, donor, dx, 0)] * 10)
        vectors.extend([(value, 0.0)] * 10)
    rows = np.asarray(rows)
    data = SimpleNamespace(donor=rows[:, 1], diagnosis=rows[:, 2], cell_type=rows[:, 3],
                           names={"donor": [f"D{i}" for i in range(8)], "cell_type": ["type0"]})
    result = compute_clinical_selection_metrics(np.asarray(vectors, dtype=np.float32), data, rows[:, 0])
    assert result["clinical_macro"] == 1.0
    assert result["train_axis_support_by_celltype"]["type0"] == {"n_asd": 2, "n_ctrl": 2}


def test_mixed_diagnosis_donor_cannot_define_axis():
    z, data, fold = fixture_data(n_types=1)
    extra_z = np.asarray([(100.0, 0.0)] * 100 + [(-100.0, 0.0)] * 100, dtype=np.float32)
    z = np.concatenate((z, extra_z))
    fold = np.concatenate((fold, np.full(200, 2)))
    data.donor = np.concatenate((data.donor, np.full(200, 12)))
    data.diagnosis = np.concatenate((data.diagnosis, np.asarray([0] * 100 + [1] * 100)))
    data.cell_type = np.concatenate((data.cell_type, np.zeros(200, dtype=int)))
    result = compute_clinical_selection_metrics(z, data, fold)
    assert result["clinical_macro"] == 1.0
    assert result["excluded_mixed_diagnosis_donors"] == ["D12"]
    assert result["n_train_donors"] == 4


def test_minimum_scoring_cells_and_fixed_type_validity_are_reported():
    z, data, fold = fixture_data(n_types=1)
    # Leave one validation Control donor with nine cells: only one eligible
    # Control remains, making AUROC undefined rather than silently optimistic.
    keep = np.ones(len(fold), dtype=bool)
    keep[np.flatnonzero((fold == 1) & (data.donor == 4))[0]] = False
    data.donor = data.donor[keep]
    data.diagnosis = data.diagnosis[keep]
    data.cell_type = data.cell_type[keep]
    result = compute_clinical_selection_metrics(z[keep], data, fold[keep])
    assert result["clinical_macro"] is None
    assert result["clinical_donor_counts_by_celltype"]["type0"] == {"auroc": None, "n_asd": 2, "n_ctrl": 1}
    assert result["all_cell_types_valid"] is False


def test_does_not_change_numpy_random_state_or_inputs():
    z, data, fold = fixture_data()
    before = np.random.get_state()
    original = z.copy()
    compute_clinical_selection_metrics(z, data, fold)
    after = np.random.get_state()
    assert before[0] == after[0]
    assert np.array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    assert np.array_equal(z, original)


def test_final_test_scoring_reuses_train_axis_without_refitting():
    z, data, fold = fixture_data()
    z[fold == 0] *= -1
    selected = compute_clinical_selection_metrics(z, data, fold)
    final = compute_final_donor_metrics(z, data, fold)
    assert selected["clinical_macro"] == 1.0
    assert final["train"]["clinical_macro"] == 1.0
    assert final["validation"]["clinical_macro"] == 1.0
    assert final["test"]["clinical_macro"] == 0.0
    assert final["test"]["n_donors"] == 4
    assert final["train"]["is_resubstitution"] is True
    assert final["test_used_for_checkpoint_selection"] is False


def test_final_test_mixed_donors_are_excluded_locally():
    z, data, fold = fixture_data(n_types=1)
    indices = np.flatnonzero((fold == 0) & (data.donor == 8))
    data.diagnosis[indices[0]] = 1
    selected = compute_clinical_selection_metrics(z, data, fold)
    final = compute_final_donor_metrics(z, data, fold)
    assert selected["clinical_macro"] == 1.0
    assert selected["excluded_mixed_diagnosis_donors"] == []
    assert final["test"]["excluded_mixed_diagnosis_donors"] == ["D8"]
    assert final["test"]["clinical_macro"] is None
    assert final["test"]["clinical_donor_counts_by_celltype"]["type0"]["n_ctrl"] == 1


def test_reproduces_original_completed_v0_validation_auroc():
    root = Path(__file__).resolve().parents[3] / "v0"
    output = root / "results/v0_transformer_both_raw_s0"
    report = root / "reports/v0_transformer_both_raw_s0"
    if not (output / "embeddings.npy").exists():
        pytest.skip("Original completed HJL v0 artifact is unavailable")
    observations = np.genfromtxt(output / "obs.tsv", names=True, delimiter="\t", dtype=np.int64)
    manifest = json.loads((report / "data_manifest.json").read_text())
    reference = json.loads((report / "monitor/clinical_auroc.jsonl").read_text().splitlines()[-1])
    data = SimpleNamespace(donor=observations["donor"], diagnosis=observations["diagnosis"],
                           cell_type=observations["cell_type"], names=manifest["names"])
    z = np.load(output / "embeddings.npy", mmap_mode="r")
    result = compute_clinical_selection_metrics(z, data, observations["fold"])
    assert result["clinical_macro"] == pytest.approx(reference["clinical_macro"], abs=1e-12)
    assert result["clinical_by_celltype"] == pytest.approx(reference["clinical_by_celltype"], abs=1e-12)
    assert result["n_train_donors"] == reference["n_train_donors"]
    assert result["n_val_donors"] == reference["n_val_donors"]
    assert result["all_cell_types_valid"]
