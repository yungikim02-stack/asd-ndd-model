import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_uncertainty import build_uncertainty, paired_test_uncertainty


def comparison_fixture(*, same_weights=False, missing=False):
    clinical = [0.1, 0.7, 0.3, 0.5, 0.8, 0.9]
    recon = clinical if same_weights else [0.9, 0.8, 0.5, 0.3, 0.7, 0.1]
    labels = [0, 0, 0, 1, 1, 1]
    policies = {}
    for policy, scores in (("clinical", clinical), ("reconstruction", recon)):
        types = {}
        by_type = {}
        for name in ("L2/3 IT", "L4-5 IT", "Pvalb"):
            present = [d for d in range(6) if not (missing and name == "Pvalb" and d in (0, 3))]
            types[name] = [{"donor_code": d, "diagnosis": labels[d], "score": scores[d], "cells": 10}
                           for d in present]
            by_type[name] = float(roc_auc_score([labels[d] for d in present], [scores[d] for d in present]))
        test = {"all_cell_types_valid": True,
                "clinical_donor_scores_by_celltype": types,
                "clinical_by_celltype": by_type,
                "clinical_macro": float(np.mean(list(by_type.values())))}
        policies[policy] = {"selected_epoch": 3 if policy == "clinical" or same_weights else 8,
                            "selected_step": 300 if policy == "clinical" or same_weights else 800,
                            "same_weights_as_other_policy": same_weights,
                            "donor_metrics": {"test": test, "test_used_for_checkpoint_selection": False}}
    return {"complete": True, "selection_frozen_before_test": True,
            "test_used_for_checkpoint_selection": False, "training_loss_unchanged": True,
            "policies": policies}


@pytest.mark.parametrize("flag,value", [("complete", False), ("selection_frozen_before_test", False),
                                        ("test_used_for_checkpoint_selection", True)])
def test_refuses_incomplete_or_test_selected_comparison(flag, value):
    comparison = comparison_fixture()
    comparison[flag] = value
    with pytest.raises(ValueError):
        paired_test_uncertainty(comparison, draws=10)


def test_same_weights_have_exact_zero_paired_delta_despite_uncertain_auc():
    result = paired_test_uncertainty(comparison_fixture(same_weights=True), draws=160)
    assert result["macro"]["clinical"]["ci95"][0] < result["macro"]["clinical"]["ci95"][1]
    assert result["macro"]["delta_clinical_minus_reconstruction"] == {"estimate": 0.0, "ci95": [0.0, 0.0]}
    for values in result["by_celltype"].values():
        assert values["delta_clinical_minus_reconstruction"]["ci95"] == [0.0, 0.0]


def test_rejects_different_donor_sets_or_diagnoses():
    comparison = comparison_fixture()
    comparison["policies"]["clinical"]["donor_metrics"]["test"]["clinical_donor_scores_by_celltype"]["Pvalb"].pop()
    with pytest.raises(ValueError, match="different observed donors"):
        paired_test_uncertainty(comparison, draws=10)
    comparison = comparison_fixture()
    comparison["policies"]["clinical"]["donor_metrics"]["test"]["clinical_donor_scores_by_celltype"]["Pvalb"][0]["diagnosis"] = 1
    with pytest.raises(ValueError, match="inconsistent diagnoses"):
        paired_test_uncertainty(comparison, draws=10)


def test_missing_types_share_donor_draws_and_report_skipped_replicates():
    result = paired_test_uncertainty(comparison_fixture(missing=True), draws=160)
    assert result["n_unique_test_donors"] == 6
    assert result["by_celltype"]["Pvalb"]["missing_from_global_donor_union"] == 2
    assert result["skipped_draws_by_celltype"]["Pvalb"] > 0
    assert result["skipped_draws_by_celltype"]["L2/3 IT"] == 0
    assert result["skipped_draws_by_celltype"]["L4-5 IT"] == 0
    assert result["valid_draws"] + result["skipped_draws"] == 160
    assert result["skipped_draws"] == result["skipped_draws_by_celltype"]["Pvalb"]


def test_policy_swap_negates_delta_with_same_paired_draws():
    original = comparison_fixture(missing=True)
    swapped = copy.deepcopy(original)
    swapped["policies"]["clinical"], swapped["policies"]["reconstruction"] = (
        swapped["policies"]["reconstruction"], swapped["policies"]["clinical"])
    first = paired_test_uncertainty(original, draws=160)
    second = paired_test_uncertainty(swapped, draws=160)
    a = first["macro"]["delta_clinical_minus_reconstruction"]
    b = second["macro"]["delta_clinical_minus_reconstruction"]
    assert b["estimate"] == -a["estimate"]
    assert b["ci95"] == pytest.approx([-a["ci95"][1], -a["ci95"][0]])


def test_rejects_score_inconsistency_for_claimed_identical_weights():
    comparison = comparison_fixture(same_weights=True)
    rows = comparison["policies"]["clinical"]["donor_metrics"]["test"]["clinical_donor_scores_by_celltype"]
    rows["Pvalb"][0]["score"] += 0.01
    with pytest.raises(ValueError, match="share weights"):
        paired_test_uncertainty(comparison, draws=10)


def test_report_and_json_are_generated_without_changing_source(tmp_path):
    comparison = comparison_fixture()
    source = tmp_path / "results/comparison.json"
    source.parent.mkdir()
    content = json.dumps(comparison)
    source.write_text(content)
    output, report = build_uncertainty(tmp_path, draws=80)
    assert source.read_text() == content
    assert output == tmp_path / "analysis/paired_uncertainty.json"
    assert report == tmp_path / "report/uncertainty.md"
    result = json.loads(output.read_text())
    assert result["attempted_draws"] == 80
    assert result["bootstrap_seed"] == 20261203
    assert "Validation 성능의 선택 편향" in report.read_text()
    assert result["evaluation_split"] == "test"


def test_no_input_or_global_random_state_mutation_and_reproducible_output():
    comparison = comparison_fixture()
    before = copy.deepcopy(comparison)
    random_before = np.random.get_state()
    first = paired_test_uncertainty(comparison, draws=80)
    second = paired_test_uncertainty(comparison, draws=80)
    random_after = np.random.get_state()
    assert first == second
    assert comparison == before
    assert np.array_equal(random_before[1], random_after[1])
    assert random_before[2:] == random_after[2:]
