"""Small data checks for independent donor replication and split isolation."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from biobert_graph_contrastive.data import (
    ClassificationDonorSampler,
    DonorBagSampler,
    iter_donor_bags,
    validate_donor_split,
)


TRAIN = ["C0", "C1", "D0", "D1"]
TRAIN_THREE = TRAIN + ["Q0", "Q1"]


def _cohort(contexts=("X",), cells=4):
    rows = []
    for donor, label in [("C0", 0), ("C1", 0), ("D0", 1), ("D1", 1), ("V0", 0), ("T1", 1)]:
        for context in contexts:
            for cell in range(cells):
                rows.append({
                    "cell_id": f"{donor}:{context}:{cell}", "donor_id": donor,
                    "diagnosis": label, "cell_type": "T", "context": context,
                })
    metadata = pd.DataFrame(rows)
    # Row identity is positional; source pandas index labels are not array rows.
    metadata.index = np.arange(len(metadata)) * 7 + 100
    features = np.arange(len(rows) * 3, dtype=np.float32).reshape(-1, 3)
    return metadata, features


def _three_class_cohort(contexts=("X", "Y"), cells=4):
    metadata, _ = _cohort(contexts, cells)
    frames = [metadata]
    for donor in ("Q0", "Q1", "QV"):
        third = metadata[metadata["donor_id"].eq("C0")].copy()
        third["cell_id"] = third["cell_id"].str.replace("C0:", f"{donor}:", regex=False)
        third["donor_id"] = donor
        third["diagnosis"] = 2
        frames.append(third)
    metadata = pd.concat(frames)
    features = np.arange(len(metadata) * 3, dtype=np.float32).reshape(-1, 3)
    return metadata, features


def _classification_cohort(class_sizes=(5, 3, 7), cells=4):
    rows, train = [], []
    for label, size in enumerate(class_sizes):
        for donor in [f"K{label}_{index}" for index in range(size)] + [f"H{label}"]:
            if not donor.startswith("H"):
                train.append(donor)
            for group in ("X", "Y"):
                for cell in range(cells):
                    rows.append({
                        "cell_id": f"{donor}:{group}:{cell}",
                        "donor_id": donor, "diagnosis": label,
                        "cell_type": "T", "context": f"isolated:{donor}:{group}",
                    })
    metadata = pd.DataFrame(rows)
    metadata.index = np.arange(len(metadata)) * 3 + 500
    features = np.arange(len(rows) * 3, dtype=np.float32).reshape(-1, 3)
    return metadata, features, train


def test_split_manifest_preserves_independent_donors_across_contexts():
    metadata, _ = _cohort(contexts=("X", "Y"))
    manifest = validate_donor_split(metadata, TRAIN, ["V0"], ["T1"])
    assert manifest["train_donors"] == TRAIN
    assert manifest["counts"]["train"] == {
        "donors": 4, "cells": 32, "donors_by_label": {"0": 2, "1": 2},
    }
    assert manifest["counts"]["metadata_donors"] == 6
    assert manifest["unassigned_donors"] == []
    json.dumps(manifest)
    assert validate_donor_split(metadata, TRAIN)["test_donors"] == []


@pytest.mark.parametrize(
    "train,val,test,match",
    [
        (TRAIN, ["C0"], [], "overlap"),
        (TRAIN, ["V0"], ["V0"], "overlap"),
        (TRAIN, [], ["unknown"], "unknown"),
        (TRAIN + ["C0"], [], [], "duplicate"),
        ([], [], [], "at least one"),
        ([""], [], [], "nonempty"),
    ],
)
def test_invalid_donor_splits_fail(train, val, test, match):
    metadata, _ = _cohort(contexts=("X", "Y"))
    with pytest.raises(ValueError, match=match):
        validate_donor_split(metadata, train, val, test)


@pytest.mark.parametrize("field", ["cell_id", "donor_id", "cell_type", "context"])
@pytest.mark.parametrize("value", [None, "   "])
def test_missing_identifiers_fail(field, value):
    metadata, _ = _cohort()
    metadata.loc[metadata.index[0], field] = value
    with pytest.raises(ValueError, match="nonempty"):
        validate_donor_split(metadata, TRAIN)


def test_duplicate_cells_missing_fields_and_conflicting_diagnoses_fail():
    metadata, _ = _cohort(contexts=("X", "Y"))
    duplicate = metadata.copy()
    duplicate.iloc[1, duplicate.columns.get_loc("cell_id")] = duplicate.iloc[0]["cell_id"]
    with pytest.raises(ValueError, match="unique"):
        validate_donor_split(duplicate, TRAIN)
    with pytest.raises(ValueError, match="required columns"):
        validate_donor_split(metadata.drop(columns="context"), TRAIN)
    metadata.loc[metadata["cell_id"] == "C0:Y:0", "diagnosis"] = 1
    with pytest.raises(ValueError, match="one diagnosis across contexts"):
        validate_donor_split(metadata, TRAIN)


@pytest.mark.parametrize("label", [-1, 2, np.nan, "ASD"])
def test_diagnosis_requires_binary_labels(label):
    metadata, _ = _cohort()
    metadata["diagnosis"] = metadata["diagnosis"].astype(object)
    metadata.loc[metadata.index[0], "diagnosis"] = label
    with pytest.raises(ValueError, match="binary 0/1"):
        validate_donor_split(metadata, TRAIN)


def test_balanced_bags_use_training_donors_and_exact_positional_source_cells():
    metadata, features = _cohort(contexts=("X", "Y"))
    other_type = metadata.copy()
    other_type["cell_id"] += ":U"
    other_type["cell_type"] = "U"
    metadata = pd.concat([metadata, other_type])
    features = np.concatenate([features, features + 1000])
    sampler = DonorBagSampler(features, metadata, TRAIN, cells_per_bag=6, min_cells=3)
    by_id = {row.cell_id: (position, row) for position, row in enumerate(metadata.itertuples())}
    for _ in range(16):
        batch = sampler.sample()
        assert batch["readouts"].shape == (4, 6, 3)
        assert batch["readouts"].dtype == torch.float32
        assert batch["labels"].dtype == torch.long
        assert batch["cell_mask"].dtype == torch.bool
        assert batch["labels"].tolist().count(0) == 2
        assert batch["labels"].tolist().count(1) == 2
        assert set(batch["donor_ids"]) == set(TRAIN)
        assert len(set(batch["cell_types"])) == len(set(batch["contexts"])) == 1
        for bag in range(4):
            ids = batch["cell_ids"][bag]
            assert len(ids) == len(set(ids)) == 4
            assert batch["cell_mask"][bag].tolist() == [True] * 4 + [False] * 2
            assert not batch["readouts"][bag, 4:].any()
            for cell, cell_id in enumerate(ids):
                position, row = by_id[cell_id]
                assert row.donor_id == batch["donor_ids"][bag]
                assert row.context == batch["contexts"][bag]
                assert row.cell_type == batch["cell_types"][bag]
                assert row.diagnosis == batch["labels"][bag].item()
                np.testing.assert_array_equal(batch["readouts"][bag, cell].numpy(), features[position])


def test_two_train_donors_per_class_are_sufficient_but_contexts_do_not_replace_donors():
    metadata, features = _cohort(contexts=("X", "Y"))
    valid = DonorBagSampler(features, metadata, TRAIN, min_cells=4)
    assert valid.eligible_strata == (("T", "X"), ("T", "Y"))
    # Two contexts per donor still provide only one independent donor per class.
    with pytest.raises(ValueError, match="2 independent donors per diagnosis"):
        DonorBagSampler(features, metadata, ["C0", "D0"], min_cells=4)
    with pytest.raises(ValueError, match="integer >= 2"):
        DonorBagSampler(features, metadata, TRAIN, min_cells=4, donors_per_class=1)


def test_cell_threshold_and_class_count_filter_ineligible_strata():
    metadata, features = _cohort(contexts=("X", "Y"))
    keep = ~((metadata["donor_id"] == "C1") & (metadata["context"] == "Y") & metadata["cell_id"].str.endswith(":3"))
    sampler = DonorBagSampler(features[keep], metadata[keep], TRAIN, min_cells=4)
    assert sampler.eligible_strata == (("T", "X"),)
    excluded = next(row for row in sampler.manifest["strata"] if row["context"] == "Y")
    assert excluded["eligible"] is False
    assert excluded["donors_by_label"] == {"0": 1, "1": 2}
    assert {sampler.sample()["contexts"][0] for _ in range(20)} == {"X"}


def test_uniform_stratum_sampling_is_reproducible():
    metadata, features = _cohort(contexts=("X", "Y"))
    # X has twice as many cells, but stratum sampling remains uniform.
    extra = metadata[metadata["context"] == "X"].copy()
    extra["cell_id"] += ":extra"
    extra_features = features[metadata["context"].eq("X")]
    metadata = pd.concat([metadata, extra])
    features = np.concatenate([features, extra_features])
    left = DonorBagSampler(features, metadata, TRAIN, min_cells=4, cells_per_bag=2, seed=12)
    right = DonorBagSampler(features, metadata, TRAIN, min_cells=4, cells_per_bag=2, seed=12)
    contexts = []
    for _ in range(200):
        one, two = left.sample(), right.sample()
        assert one["donor_ids"] == two["donor_ids"]
        assert one["cell_ids"] == two["cell_ids"]
        torch.testing.assert_close(one["readouts"], two["readouts"])
        contexts.append(one["contexts"][0])
    assert 65 < contexts.count("X") < 135


def test_memmaps_are_supported_and_heldout_iteration_is_complete(tmp_path):
    metadata, features = _cohort(contexts=("X", "Y"))
    path = tmp_path / "readouts.npy"
    np.save(path, features)
    cached = np.load(path, mmap_mode="r")
    sampler = DonorBagSampler(cached, metadata, TRAIN, min_cells=4)
    assert sampler.readouts is cached
    batches = list(iter_donor_bags(cached, metadata, ["T1", "V0"], min_cells=4))
    assert len(batches) == 4
    assert {batch["donor_ids"][0] for batch in batches} == {"T1", "V0"}
    heldout_cells = [cell for batch in batches for cell in batch["cell_ids"][0]]
    expected = metadata.loc[metadata["donor_id"].isin(["T1", "V0"]), "cell_id"]
    assert set(heldout_cells) == set(expected)
    assert len(heldout_cells) == len(set(heldout_cells))
    for batch in batches:
        assert batch["readouts"].shape == (1, 4, 3)
        assert batch["cell_mask"].all()
    assert list(iter_donor_bags(cached, metadata, [], min_cells=4)) == []
    with pytest.raises(ValueError, match="unknown"):
        list(iter_donor_bags(cached, metadata, ["missing"], min_cells=4))


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, 1e100])
def test_nonfinite_and_float32_overflow_features_fail_even_in_heldout_rows(bad_value):
    metadata, features = _cohort()
    features = features.astype(np.float64)
    features[-1, -1] = bad_value
    with pytest.raises(ValueError, match="finite"):
        DonorBagSampler(features, metadata, TRAIN, min_cells=4)


def test_feature_alignment_requires_equal_row_count():
    metadata, features = _cohort()
    with pytest.raises(ValueError, match="metadata rows"):
        DonorBagSampler(features[:-1], metadata, TRAIN, min_cells=4)


def test_three_class_split_and_full_supported_class_batches():
    metadata, features = _three_class_cohort()
    manifest = validate_donor_split(
        metadata, TRAIN_THREE, ["V0", "QV"], ["T1"], num_classes=3,
    )
    assert manifest["num_classes"] == 3
    assert manifest["counts"]["train"]["donors_by_label"] == {"0": 2, "1": 2, "2": 2}
    assert manifest["counts"]["val"]["donors_by_label"] == {"0": 1, "1": 0, "2": 1}
    sampler = DonorBagSampler(
        features, metadata, TRAIN_THREE, min_cells=4, num_classes=3,
    )
    assert sampler.manifest["num_classes"] == 3
    for stratum in sampler.manifest["strata"]:
        assert stratum["supported_classes"] == [0, 1, 2]
        assert stratum["omitted_classes"] == []
        assert stratum["omitted_donors_by_label"] == {}
    for _ in range(12):
        batch = sampler.sample()
        assert batch["readouts"].shape == (6, 8, 3)
        assert torch.bincount(batch["labels"], minlength=3).tolist() == [2, 2, 2]
        assert set(batch["donor_ids"]) == set(TRAIN_THREE)
        assert len(set(batch["contexts"])) == 1
    json.dumps(sampler.manifest)


@pytest.mark.parametrize("omitted_label,remaining_donors", [(1, 1), (2, 0)])
def test_three_class_partial_strata_omit_unsupported_class_and_report_counts(
    omitted_label, remaining_donors,
):
    metadata, features = _three_class_cohort()
    drop_donors = {1: ["D0", "D1"], 2: ["Q0", "Q1"]}[omitted_label][remaining_donors:]
    keep = ~(metadata["context"].eq("Y") & metadata["donor_id"].isin(drop_donors))
    sampler = DonorBagSampler(
        features[keep], metadata[keep], TRAIN_THREE, min_cells=4, num_classes=3,
    )
    assert sampler.eligible_strata == (("T", "X"), ("T", "Y"))
    partial = next(row for row in sampler.manifest["strata"] if row["context"] == "Y")
    supported = [label for label in range(3) if label != omitted_label]
    assert partial["eligible"]
    assert partial["supported_classes"] == supported
    assert partial["omitted_classes"] == [omitted_label]
    assert partial["donors_by_label"][str(omitted_label)] == remaining_donors
    assert partial["omitted_donors_by_label"] == {str(omitted_label): remaining_donors}
    seen_contexts = set()
    for _ in range(40):
        batch = sampler.sample()
        context = batch["contexts"][0]
        seen_contexts.add(context)
        assert len(set(batch["donor_ids"])) == len(batch["labels"])
        if context == "X":
            assert len(batch["labels"]) == 6
            assert set(batch["labels"].tolist()) == {0, 1, 2}
        else:
            assert len(batch["labels"]) == 4
            assert set(batch["labels"].tolist()) == set(supported)
            assert all(batch["labels"].tolist().count(label) == 2 for label in supported)
        # Every anchor has a distinct-donor same-class positive and a negative.
        for index, label in enumerate(batch["labels"].tolist()):
            assert any(
                other != index and other_label == label
                and batch["donor_ids"][other] != batch["donor_ids"][index]
                for other, other_label in enumerate(batch["labels"].tolist())
            )
            assert any(other_label != label for other_label in batch["labels"].tolist())
    assert seen_contexts == {"X", "Y"}


def test_multiclass_stratum_requires_two_supported_classes_not_just_many_contexts():
    metadata, features = _three_class_cohort()
    with pytest.raises(ValueError, match="at least two supported classes"):
        DonorBagSampler(
            features, metadata, ["C0", "C1", "D0", "Q0"],
            min_cells=4, num_classes=3,
        )


def test_multiclass_heldout_iteration_retains_third_class():
    metadata, features = _three_class_cohort()
    batches = list(iter_donor_bags(
        features, metadata, ["V0", "QV"], min_cells=4, num_classes=3,
    ))
    assert len(batches) == 4
    for batch in batches:
        assert batch["labels"].tolist() == ([2] if batch["donor_ids"] == ["QV"] else [0])
        assert batch["cell_mask"].all()
    with pytest.raises(ValueError, match="binary 0/1"):
        validate_donor_split(metadata, TRAIN_THREE)


@pytest.mark.parametrize("label", [-1, 3, 1.5, np.nan, "2"])
def test_multiclass_labels_must_be_integer_values_in_range(label):
    metadata, _ = _three_class_cohort()
    metadata["diagnosis"] = metadata["diagnosis"].astype(object)
    metadata.iloc[0, metadata.columns.get_loc("diagnosis")] = label
    with pytest.raises(ValueError, match="integer in 0..2"):
        validate_donor_split(metadata, TRAIN_THREE, num_classes=3)


@pytest.mark.parametrize("classes", [1, 0, 2.5, True])
def test_class_count_requires_at_least_two_integer_classes(classes):
    metadata, _ = _cohort()
    with pytest.raises(ValueError, match="num_classes must be an integer >= 2"):
        validate_donor_split(metadata, TRAIN, num_classes=classes)


def test_classification_retains_donors_without_any_contrastive_positive_stratum():
    metadata, features, train = _classification_cohort()
    with pytest.raises(ValueError, match="no eligible training stratum"):
        DonorBagSampler(features, metadata, train, min_cells=4, num_classes=3)
    sampler = ClassificationDonorSampler(features, metadata, train, min_cells=4)
    assert sampler.manifest["all_requested_train_donors_represented"]
    assert sampler.manifest["eligible_donors"] == sorted(train)
    assert sampler.manifest["unrepresented_donors"] == []
    assert sampler.manifest["donors_by_label"] == {"0": 5, "1": 3, "2": 7}
    assert sampler.manifest["eligible_groups"] == 2 * len(train)
    assert sampler.manifest["eligible_source_cells"] == 8 * len(train)
    assert all(count == 2 for count in sampler.manifest["eligible_groups_per_donor"].values())
    json.dumps(sampler.manifest)


def test_classification_queues_visit_every_donor_per_cycle_and_never_repeat_within_batch():
    sizes = (5, 3, 7)
    metadata, features, train = _classification_cohort(sizes)
    sampler = ClassificationDonorSampler(features, metadata, train, min_cells=4)
    streams = {label: [] for label in range(3)}
    initial_seen = set()
    cover_batches = sampler.manifest["initial_full_donor_coverage_within_batches"]
    assert cover_batches == 4
    # Odd class sizes cross queue boundaries repeatedly for a two-donor draw.
    for step in range(35):
        batch = sampler.sample()
        assert len(batch["donor_ids"]) == len(set(batch["donor_ids"])) == 6
        assert batch["labels"].tolist() == [0, 0, 1, 1, 2, 2]
        assert set(batch["donor_ids"]).issubset(train)
        for donor, label in zip(batch["donor_ids"], batch["labels"].tolist()):
            streams[label].append(donor)
        if step < cover_batches:
            initial_seen.update(batch["donor_ids"])
    assert initial_seen == set(train)
    for label, size in enumerate(sizes):
        expected = {f"K{label}_{index}" for index in range(size)}
        for offset in range(0, len(streams[label]), size):
            visits = streams[label][offset:offset + size]
            assert len(visits) == len(set(visits))
            if len(visits) == size:
                assert set(visits) == expected


def test_classification_uses_exact_source_rows_and_preserves_padding_without_heldout_leak():
    metadata, features, train = _classification_cohort((3, 3, 3))
    sampler = ClassificationDonorSampler(
        features, metadata, train, cells_per_bag=6, min_cells=4,
    )
    by_id = {row.cell_id: (position, row) for position, row in enumerate(metadata.itertuples())}
    seen_contexts = set()
    for _ in range(12):
        batch = sampler.sample()
        assert batch["readouts"].shape == (6, 6, 3)
        assert batch["readouts"].dtype == torch.float32
        assert batch["cell_mask"].dtype == torch.bool
        assert batch["labels"].dtype == torch.long
        assert not any(donor.startswith("H") for donor in batch["donor_ids"])
        for bag, ids in enumerate(batch["cell_ids"]):
            seen_contexts.add(batch["contexts"][bag])
            assert len(ids) == len(set(ids)) == 4
            assert batch["cell_mask"][bag].tolist() == [True] * 4 + [False] * 2
            assert not batch["readouts"][bag, 4:].any()
            for cell, cell_id in enumerate(ids):
                position, row = by_id[cell_id]
                assert row.donor_id == batch["donor_ids"][bag]
                assert row.diagnosis == batch["labels"][bag].item()
                assert row.cell_type == batch["cell_types"][bag]
                assert row.context == batch["contexts"][bag]
                np.testing.assert_array_equal(batch["readouts"][bag, cell].numpy(), features[position])
    assert {context for context in seen_contexts if context.endswith(":X")}
    assert {context for context in seen_contexts if context.endswith(":Y")}


def test_classification_fails_instead_of_silently_losing_any_requested_donor():
    metadata, features = _three_class_cohort()
    # Q1 has enough cells in total, but neither context individually reaches 4.
    keep = ~(metadata["donor_id"].eq("Q1") & metadata["cell_id"].str.endswith(":3"))
    with pytest.raises(ValueError, match="every requested training donor.*Q1"):
        ClassificationDonorSampler(features[keep], metadata[keep], TRAIN_THREE, min_cells=4)


def test_classification_requires_requested_distinct_donors_per_class_but_no_cl_pairs():
    metadata, features, train = _classification_cohort((1, 1, 1))
    with pytest.raises(ValueError, match="every class"):
        ClassificationDonorSampler(features, metadata, train, min_cells=4)
    classifier = ClassificationDonorSampler(
        features, metadata, train, min_cells=4, donors_per_class=1,
    )
    assert set(classifier.sample()["donor_ids"]) == set(train)


def test_classification_donor_and_cell_sequences_are_reproducible():
    metadata, features, train = _classification_cohort()
    left = ClassificationDonorSampler(features, metadata, train, min_cells=4, seed=17)
    right = ClassificationDonorSampler(features, metadata, train, min_cells=4, seed=17)
    for _ in range(18):
        one, two = left.sample(), right.sample()
        assert one["donor_ids"] == two["donor_ids"]
        assert one["cell_ids"] == two["cell_ids"]
        assert one["contexts"] == two["contexts"]
        torch.testing.assert_close(one["readouts"], two["readouts"])
