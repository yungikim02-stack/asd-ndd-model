"""Reject unfair comparisons and preserve the authoritative primary definition."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.compare import COMMON_FIELDS, SELECTION, validate_configurations, validate_observations, validate_checkpoint_selection, validate_primary


def test_common_inputs_and_training_policy_are_required():
    root = Path(__file__).resolve().parents[1]
    import json
    first = json.loads((root.parent / "v0/configs/v0_transformer_raw.json").read_text())
    second = json.loads((root / "configs/v1_transformer_raw.json").read_text())
    validate_configurations(first, second)
    for key in COMMON_FIELDS:
        changed = deepcopy(second)
        changed[key] = "not the frozen v0 setting"
        with pytest.raises(ValueError, match="Common training configuration differs"):
            validate_configurations(first, changed)


def test_observation_contract_catches_row_order_and_donor_overlap():
    frame = pd.DataFrame({"cell_type": [0, 1, 2, 0, 1, 2], "donor": [0, 0, 1, 1, 2, 2],
                          "diagnosis": [0, 0, 1, 1, 0, 0], "fold": [2, 2, 1, 1, 0, 0], "dataset": [0, 0, 1, 1, 2, 2]})
    metadata = {name: frame[name].to_numpy() for name in frame}
    validate_observations(frame, frame.copy(), metadata, expected_cells=6, expected_donors=3)
    with pytest.raises(ValueError, match="Cell row or observation code differs"):
        validate_observations(frame, frame.iloc[::-1], metadata, expected_cells=6, expected_donors=3)
    overlap = frame.copy()
    overlap.loc[0, "fold"] = 0
    with pytest.raises(ValueError, match="Donor overlap"):
        validate_observations(overlap, overlap, {name: overlap[name].to_numpy() for name in overlap}, expected_cells=6, expected_donors=3)


def test_checkpoint_selection_uses_first_minimum_mse_not_best_auc_or_last_epoch():
    settings = {"epochs": 3, "batch_size": 2}
    history = [{"epoch": epoch, "step": epoch * 5, "validation": {"reconstruction_MSE": mse, "celltype_accuracy": .8}}
               for epoch, mse in ((1, .3), (2, .2), (3, .2))]
    metrics = {"complete": True, "total_training_steps": 15, "selected_epoch": 2, "selected_step": 10,
               "validation": history[1]["validation"], "test": {"reconstruction_MSE": .4, "celltype_accuracy": .7}}
    validate_checkpoint_selection(metrics, history, settings, 10)
    changed = deepcopy(metrics)
    changed.update(selected_epoch=3, selected_step=15)
    with pytest.raises(ValueError, match="minimum validation MSE"):
        validate_checkpoint_selection(changed, history, settings, 10)


def test_primary_labels_definition_and_delta_must_come_from_completed_source():
    endpoint = {"label": "Supplied matched-control AUROC", "baseline_v0": .6, "modified_v1": .7,
                "delta": .1, "ci95_lower": -.1, "ci95_upper": .3}
    source = {"complete": True, "primary": endpoint, "main_secondary": dict(endpoint, label="Supplied AP"),
              "primary_definition": {"matching": "a caller-defined policy"}, "source_sha256": {"source": "hash"}}
    validate_primary(source)
    for change in ({"complete": False}, {"primary_definition": ""}, {"source_sha256": {}}):
        with pytest.raises(ValueError):
            validate_primary(dict(source, **change))
    changed = deepcopy(source)
    changed["primary"]["delta"] = -.1
    with pytest.raises(ValueError, match="modified v1 minus frozen v0"):
        validate_primary(changed)
