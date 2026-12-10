"""Scientific contracts for the supplemental clinical AUROC/AP comparison."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hjl_v1.clinical_evaluation import CELL_TYPES, evaluate_clinical, paired_donor_bootstrap


def fixture():
    rows, embedding, names = [], [], []
    for fold, label_list in ((2, [0, 0, 1, 1]), (1, [0, 0, 0, 1, 1]), (0, [0, 0, 0, 1, 1, 1])):
        for slot, diagnosis in enumerate(label_list):
            donor = len(names)
            names.append(f"fold{fold}_donor{slot}")
            for kind in range(3):
                value = float(diagnosis) if fold == 2 else (0. if kind == 0 else float((slot + kind) % 4))
                for _ in range(10):
                    rows.append((donor, kind, diagnosis, fold))
                    embedding.append((value, float(kind), 0.))
    rows = np.asarray(rows, dtype=np.int64)
    data = SimpleNamespace(donor=rows[:, 0], cell_type=rows[:, 1], diagnosis=rows[:, 2],
                           names={"donor": names, "cell_type": list(CELL_TYPES), "diagnosis": ["Control", "ASD", "Dup15q"]})
    return np.asarray(embedding, dtype=np.float32), data, rows[:, 3]


def test_axes_use_only_train_donors_and_never_flip_for_held_out_performance():
    z, data, fold = fixture()
    before = evaluate_clinical(z, data, fold)
    changed = z.copy()
    changed[fold != 2, 0] = 1000. - changed[fold != 2, 0]
    after = evaluate_clinical(changed, data, fold)
    np.testing.assert_array_equal(before["axes"], after["axes"])
    np.testing.assert_array_equal(before["axes"], np.tile([1., 0., 0.], (3, 1)))
    assert before["metrics"]["train_donors"] == 4
    assert before["metrics"]["splits"]["validation"]["by_cell_type"]["L4-5 IT"]["AUROC"] < .5
    swapped = SimpleNamespace(**vars(data))
    swapped.diagnosis = data.diagnosis.copy()
    swapped.diagnosis[fold == 0] = 1 - swapped.diagnosis[fold == 0]
    np.testing.assert_array_equal(before["axes"], evaluate_clinical(z, swapped, fold)["axes"])


def test_ap_is_sklearn_average_precision_with_asd_prevalence_and_ties():
    z, data, fold = fixture()
    result = evaluate_clinical(z, data, fold, model="v0")
    for (split, kind), frame in result["donor_scores"].groupby(["split", "cell_type"]):
        actual = result["metrics"]["splits"][split]["by_cell_type"][kind]
        assert actual["AUROC"] == pytest.approx(roc_auc_score(frame.diagnosis, frame.score), abs=1e-12)
        assert actual["AP"] == pytest.approx(average_precision_score(frame.diagnosis, frame.score), abs=1e-12)
        assert actual["ASD_prevalence"] == pytest.approx(frame.diagnosis.mean())
    tied = result["metrics"]["splits"]["validation"]["by_cell_type"]["L2/3 IT"]
    assert tied["AUROC"] == .5
    assert tied["AP"] == pytest.approx(.4)
    assert tied["AP"] == tied["ASD_prevalence"]


def test_fixed_three_type_macro_is_missing_if_one_type_loses_support():
    z, data, fold = fixture()
    # One validation control now has only nine Pvalb cells. Another control is
    # changed to ASD, leaving only one eligible Pvalb control in this type.
    keep = np.ones(len(fold), dtype=bool)
    target = np.flatnonzero((fold == 1) & (data.donor == 4) & (data.cell_type == 2))[0]
    keep[target] = False
    subset = SimpleNamespace(**vars(data))
    for name in ("donor", "cell_type", "diagnosis"):
        setattr(subset, name, getattr(data, name)[keep].copy())
    subset.diagnosis[subset.donor == 5] = 1
    result = evaluate_clinical(z[keep], subset, fold[keep])
    metrics = result["metrics"]["splits"]["validation"]
    assert metrics["by_cell_type"]["L2/3 IT"]["valid"]
    assert not metrics["by_cell_type"]["Pvalb"]["valid"]
    assert not metrics["all_cell_types_valid"]
    assert metrics["macro_AUROC"] is None and metrics["macro_AP"] is None


def test_mixed_donors_are_excluded_and_partition_overlap_is_rejected():
    z, data, fold = fixture()
    mixed = SimpleNamespace(**vars(data))
    mixed.diagnosis = data.diagnosis.copy()
    mixed.diagnosis[0] = 2
    result = evaluate_clinical(z, mixed, fold)
    assert result["metrics"]["excluded_mixed_diagnosis_donors"] == [data.names["donor"][0]]
    assert result["metrics"]["train_donors"] == 3
    overlap = fold.copy()
    overlap[0] = 1
    with pytest.raises(ValueError, match="multiple partitions"):
        evaluate_clinical(z, data, overlap)


def test_paired_bootstrap_matches_explicit_shared_donor_resampling_sklearn():
    z, data, fold = fixture()
    first = evaluate_clinical(z, data, fold, model="v0")
    second_z = z.copy()
    mask = fold != 2
    second_z[mask, 0] = (data.donor[mask] * 3 + data.cell_type[mask]) % 5
    second = evaluate_clinical(second_z, data, fold, model="v1")
    scores = pd.concat((first["donor_scores"], second["donor_scores"]), ignore_index=True)
    repetitions, seed = 37, 1234
    differences, diagnostics = paired_donor_bootstrap(scores, repetitions=repetitions, seed=seed)
    rng = np.random.default_rng(seed)
    for split in ("validation", "test"):
        selected = scores.loc[scores.split.eq(split)]
        donors = selected[["donor_id", "diagnosis"]].drop_duplicates().sort_values("donor_id").reset_index(drop=True)
        position = {donor: i for i, donor in enumerate(donors.donor_id)}
        samples = {(metric, kind): [] for metric in ("AUROC", "AP") for kind in (*CELL_TYPES, "macro")}
        for _ in range(repetitions):
            chosen = np.concatenate([rng.choice(np.flatnonzero(donors.diagnosis.to_numpy() == label),
                                                 size=int(donors.diagnosis.eq(label).sum()), replace=True)
                                     for label in (0, 1)])
            multiplicity = np.bincount(chosen, minlength=len(donors))
            metrics = {arm: {"AUROC": {}, "AP": {}} for arm in ("v0", "v1")}
            for arm in ("v0", "v1"):
                for kind in CELL_TYPES:
                    frame = selected.loc[selected.model.eq(arm) & selected.cell_type.eq(kind)]
                    counts = np.asarray([multiplicity[position[d]] for d in frame.donor_id])
                    truth = np.repeat(frame.diagnosis.to_numpy(), counts)
                    score = np.repeat(frame.score.to_numpy(), counts)
                    metrics[arm]["AUROC"][kind] = roc_auc_score(truth, score)
                    metrics[arm]["AP"][kind] = average_precision_score(truth, score)
                for metric in ("AUROC", "AP"):
                    metrics[arm][metric]["macro"] = np.mean(list(metrics[arm][metric].values()))
            for metric, kind in samples:
                samples[metric, kind].append(metrics["v1"][metric][kind] - metrics["v0"][metric][kind])
        for (metric, kind), values in samples.items():
            row = differences.loc[differences.split.eq(split) & differences.metric.eq(metric) & differences.cell_type.eq(kind)].iloc[0]
            assert row.difference == pytest.approx(row.v1 - row.v0, abs=1e-12)
            np.testing.assert_allclose([row.ci95_lower, row.ci95_upper], np.quantile(values, [.025, .975]), rtol=0, atol=1e-12)
        assert diagnostics[split]["attempts"] == repetitions
        assert diagnostics[split]["skipped_repetitions"] == 0
        assert diagnostics[split]["unique_donors"] == len(donors)
    bad = scores.copy()
    bad.loc[bad.model.eq("v1").idxmax(), "n_cells"] += 1
    with pytest.raises(ValueError, match="different donor metadata"):
        paired_donor_bootstrap(bad, repetitions=1)
