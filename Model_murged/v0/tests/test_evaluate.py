import json

import numpy as np
import pandas as pd
import pytest

from merged_v0.evaluate import (
    _input_report_lines,
    classification_metrics, donor_predictions_from_groups, evaluate_run, group_donor_predictions, knn_purity,
    paired_donor_bootstrap, paired_within_dataset_bootstrap,
    source_only_baseline, summarize_runs, within_dataset_metrics,
)


def metadata(donors, dx, split, *, types=None, regions=None, datasets=None):
    n = len(donors)
    return pd.DataFrame({"cell_id": [f"cell_{i}" for i in range(n)], "donor_id": donors,
                         "diagnosis": dx, "split": split,
                         "cell_type": types if types is not None else [0] * n,
                         "region": regions if regions is not None else [0] * n,
                         "dataset": datasets if datasets is not None else ["study"] * n})


def test_auroc_does_not_imply_argmax_control_recall():
    # Perfect Control-vs-rest ranking can coexist with never predicting Control.
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([[.4, .5, .1], [.35, .55, .1], [.1, .8, .1], [.1, .75, .15], [.1, .1, .8], [.1, .2, .7]])
    result = classification_metrics(y, p)
    assert result["auroc_ovr_macro"] == 1
    assert result["control_recall"] == 0
    assert result["accuracy"] == pytest.approx(4 / 6)
    assert result["confusion_matrix"][0] == [0, 2, 0]
    json.dumps(result, allow_nan=False)


def test_donor_aggregation_weights_groups_not_cell_counts():
    m = metadata(["a"] * 10 + ["a", "b"], [0] * 11 + [1], ["test"] * 12,
                 types=[0] * 10 + [1, 0])
    p = np.array([[1., 0, 0]] * 10 + [[0, 1., 0], [0, 1., 0]])
    out = group_donor_predictions(m, p).set_index("donor_id")
    assert out.loc["a", "p_control"] == .5
    assert out.loc["a", "p_asd"] == .5
    assert out.loc["a", "n_cells"] == 11
    assert out.loc["a", "n_groups"] == 2


def test_split_leakage_and_conflicting_diagnoses_are_rejected():
    p = np.array([[.7, .2, .1], [.2, .7, .1]])
    leaked = metadata(["a", "a"], [0, 0], ["train", "test"])
    with pytest.raises(ValueError, match="multiple splits"):
        group_donor_predictions(leaked, p)
    mixed = metadata(["a", "a"], [0, 1], ["test", "test"])
    with pytest.raises(ValueError, match="conflicting diagnoses"):
        group_donor_predictions(mixed, p)


def test_missing_classes_return_none_and_dataset_auc_requires_both_diagnoses():
    m = metadata(["a", "b", "c"], [0, 1, 0], ["test"] * 3,
                 datasets=["mixed", "mixed", "control_only"])
    p = np.array([[.8, .1, .1], [.1, .8, .1], [.8, .1, .1]])
    out = within_dataset_metrics(m, p)
    assert out["by_dataset"]["control_only"]["asd_vs_control_auroc"] is None
    assert out["n_datasets_with_asd_and_control"] == 1
    assert out["within_dataset_asd_vs_control_auroc"] == 1
    assert classification_metrics(np.array([0]), p[:1])["auroc_ovr_macro"] is None
    json.dumps(out, allow_nan=False)


def test_knn_uses_train_references_and_metadata_only_fixed_panel():
    m = metadata(["tr0", "tr1", "te0", "te1"], [0, 1, 0, 1],
                 ["train", "train", "test", "test"], types=[0, 1, 0, 1])
    z = np.array([[1, 0], [0, 1], [.9, .1], [.1, .9]], dtype=float)
    result = knn_purity(z, m, k=1)
    assert result["purity"] == result["accuracy"] == 1
    assert result["n_queries"] == result["n_references"] == 2
    changed = knn_purity(z[:, ::-1], m, k=1)
    assert changed["query_panel_sha256"] == result["query_panel_sha256"]
    assert changed["reference_panel_sha256"] == result["reference_panel_sha256"]


def test_paired_bootstrap_aligns_ids_and_preserves_pairing():
    p = np.array([[.8, .1, .1], [.7, .2, .1], [.1, .8, .1], [.2, .7, .1], [.1, .1, .8], [.2, .1, .7]])
    frame = pd.DataFrame(p, columns=["p_control", "p_asd", "p_dup15q"])
    frame["donor_id"] = list("abcdef")
    frame["diagnosis"] = [0, 0, 1, 1, 2, 2]
    out = paired_donor_bootstrap(frame, frame.iloc[::-1], n_bootstrap=40)
    for value in out["metrics"].values():
        assert value["difference"] == 0
        assert value["ci_lower_95"] == value["ci_upper_95"] == 0
    with pytest.raises(ValueError, match="donor IDs differ"):
        paired_donor_bootstrap(frame, frame.iloc[:-1], n_bootstrap=5)


def test_probability_and_shape_validation():
    with pytest.raises(ValueError, match="finite and nonnegative"):
        classification_metrics(np.array([0]), np.array([[np.nan, 0, 0]]))
    with pytest.raises(ValueError, match="positive total"):
        classification_metrics(np.array([0]), np.zeros((1, 3)))
    with pytest.raises(ValueError, match="shape"):
        classification_metrics(np.array([0, 1]), np.ones((1, 3)))


def test_source_only_is_fit_on_train_and_has_json_safe_outputs():
    m = metadata(["tr0", "tr1", "tr2", "va0", "va1", "va2", "te0", "te1", "te2"],
                 [0, 1, 2] * 3, ["train"] * 3 + ["val"] * 3 + ["test"] * 3,
                 datasets=["s0", "s1", "s2"] * 3)
    result = source_only_baseline(m)
    assert result["available"]
    assert result["test"]["accuracy"] == 1
    changed = m.copy()
    changed.loc[changed.split == "test", "diagnosis"] = [1, 2, 0]
    other = source_only_baseline(changed)
    assert other["val"] == result["val"]
    json.dumps(result, allow_nan=False)


def test_exact_group_predictions_are_averaged_without_cell_count_weighting():
    groups = pd.DataFrame({"donor_id": ["a", "a", "b"], "cell_type": [0, 1, 0],
                           "region": [0, 0, 0], "diagnosis": [0, 0, 1], "split": ["test"] * 3,
                           "n_cells": [100, 1, 1], "p_control": [1., 0., 0.],
                           "p_asd": [0., 1., 1.], "p_dup15q": [0., 0., 0.]})
    out = donor_predictions_from_groups(groups).set_index("donor_id")
    assert out.loc["a", "p_control"] == .5
    assert out.loc["a", "n_cells"] == 101


def test_evaluate_run_preserves_exact_runner_predictions(tmp_path):
    m = metadata(["tr", "va", "te"], [2, 0, 1], ["train", "val", "test"])
    # Deliberately wrong cell probabilities must NOT override exact bag-head output.
    np.save(tmp_path / "cell_probabilities.npy", np.array([[0, 0, 1.], [0, 1., 0], [1., 0, 0]]))
    for filename, donor, dx, p in [("donor_predictions_val.tsv", "va", 0, [1., 0, 0]),
                                   ("donor_predictions.tsv", "te", 1, [0, 1., 0])]:
        frame = pd.DataFrame([dict(donor_id=donor, diagnosis=dx, **dict(zip(["p_control", "p_asd", "p_dup15q"], p)))])
        frame.to_csv(tmp_path / filename, sep="\t", index=False)
    before = (tmp_path / "donor_predictions.tsv").read_bytes()
    record = evaluate_run(tmp_path, m, arm="knowledge")
    assert record["metrics"]["accuracy"] == 1
    assert record["metrics"]["val_accuracy"] == 1
    assert "runner exact" in record["metrics"]["prediction_aggregation"]
    assert (tmp_path / "donor_predictions.tsv").read_bytes() == before


def test_summary_writes_artifacts_and_does_not_mark_missing_arms_complete(tmp_path):
    m = metadata(["tr0", "tr1", "tr2", "va0", "va1", "va2", "te0", "te1", "te2"],
                 [0, 1, 2] * 3, ["train"] * 3 + ["val"] * 3 + ["test"] * 3,
                 types=[0, 1, 2] * 3)
    probabilities = np.tile(np.eye(3) * .8 + .2 / 3, (3, 1))
    records = []
    for arm in ("knowledge", "fusion_aux"):
        run = tmp_path / arm / "seed_7"
        run.mkdir(parents=True)
        np.save(run / "cell_probabilities.npy", probabilities)
        np.save(run / "cell_embeddings.npy", probabilities)
        for split, filename in [("test", "donor_predictions.tsv"), ("val", "donor_predictions_val.tsv")]:
            group_donor_predictions(m, probabilities, split).to_csv(run / filename, sep="\t", index=False)
        records.append(evaluate_run(run, m, arm=arm, seed=7, k=1))
    report = tmp_path / "report"
    status = summarize_runs(records, report, {"source_only_baseline": source_only_baseline(m)},
                            {"arms": ["knowledge", "structure", "fusion_aux"], "seeds": [7],
                             "primary_seed": 7, "bootstrap_replicates": 20})
    assert not status["complete"]
    assert status["completed_runs"] == 2
    assert status["expected_runs"] == 3
    assert (report / "report.md").is_file()
    assert (report / "figures/performance.svg").stat().st_size > 0
    intervals = pd.read_csv(report / "tables/paired_donor_bootstrap.tsv", sep="\t")
    assert (intervals.difference == 0).all()
    assert not list(report.rglob("*.npy"))  # reporting must not clone large arrays


def test_within_source_bootstrap_moves_repeated_donor_as_one_block():
    frame = pd.DataFrame({"donor_id": ["a", "a", "b", "b", "c", "d"],
                          "dataset": ["s1", "s2", "s1", "s2", "s1", "s2"],
                          "diagnosis": [0, 0, 1, 1, 0, 1], "split": ["test"] * 6,
                          "p_control": [.8, .7, .1, .2, .7, .1],
                          "p_asd": [.1, .2, .8, .7, .2, .8], "p_dup15q": [.1] * 6})
    result = paired_within_dataset_bootstrap(frame, frame.iloc[::-1], n_bootstrap=40)
    assert result["datasets"] == ["s1", "s2"]
    assert result["n_donors"] == 4
    assert result["difference"] == 0
    assert result["ci_lower_95"] == result["ci_upper_95"] == 0
    assert 0 < result["valid_replicates"] <= 40
    with pytest.raises(ValueError, match="IDs or labels differ"):
        paired_within_dataset_bootstrap(frame, frame.iloc[:-1], n_bootstrap=5)


def test_corrected_expression_report_uses_actual_gene_universe_and_preserved_gene_set():
    manifest = {"input_mode": "hjl_scvi_corrected", "cells": 69740, "donors": 93,
                "selected_genes": 3000, "readout_genes": 3000, "source_genes": 30031,
                "gene_selection": "fixed HJL original genes", "split_donors": {"train": 55, "val": 19, "test": 19}}
    text = "\n".join(_input_report_lines(manifest, {}))
    assert "scVI 보정 발현" in text
    assert "지식 경로: 동일한 보정 발현의 고정 유전자 3,000개" in text
    assert "69,740" in text and "93명" in text and "train 55" in text
    assert "fixed HJL original genes" in text
    assert "train에서 선정한" not in text
    assert "30,031개의 발현 가중" not in text
    assert "raw-count 실험이다" not in text


def test_legacy_raw_and_synthetic_reports_are_distinguished_from_corrected_runs():
    raw = {"cells": 69740, "donors": 93, "selected_genes": 3000, "source_genes": 30031,
           "protocol": {"normalization": "log1p CP10k using all source genes before selection"}}
    raw_text = "\n".join(_input_report_lines(raw, {}))
    assert "전체 입력 유전자 30,031개의 발현 가중" in raw_text
    assert "scVI 보정 발현이나 SysVI latent embedding을 입력하지 않는" in raw_text
    synthetic = "\n".join(_input_report_lines({"synthetic": True, "n_cells": 90, "n_genes": 16}, {}))
    assert "합성 데이터" in synthetic
    assert "실제 생물학적 성능이 아니다" in synthetic


def test_summary_keeps_model_seed_separate_from_bootstrap_rng_seed(tmp_path):
    donor = pd.DataFrame({"donor_id": ["a", "b", "c"], "diagnosis": [0, 1, 2],
                          "p_control": [.8, .1, .1], "p_asd": [.1, .8, .1],
                          "p_dup15q": [.1, .1, .8]})
    records = []
    model_seed = 20261203
    for arm in ("knowledge", "fusion_aux"):
        run = tmp_path / arm
        run.mkdir()
        donor.to_csv(run / "donor_predictions.tsv", sep="\t", index=False)
        donor.assign(dataset="shared", split="test").to_csv(
            run / "donor_dataset_predictions.tsv", sep="\t", index=False)
        records.append({"arm": arm, "seed": model_seed, "run_dir": str(run),
                        "metrics": classification_metrics(donor.diagnosis.to_numpy(), donor[["p_control", "p_asd", "p_dup15q"]].to_numpy())})
    report = tmp_path / "report"
    summarize_runs(records, report, {}, {"arms": ["knowledge", "fusion_aux"], "seeds": [model_seed],
                                         "primary_seed": model_seed, "bootstrap_replicates": 10})
    rows = pd.read_csv(report / "tables/paired_donor_bootstrap.tsv", sep="\t")
    assert set(rows.seed) == {model_seed}
    assert set(rows.bootstrap_rng_seed) == {0}
    assert "within_dataset_asd_vs_control_auroc" in set(rows.metric)
