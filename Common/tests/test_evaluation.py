"""Statistical-unit, train/test isolation, and complete-run regression checks."""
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
from asd_ndd.evaluation import (
    EvaluationConfig, bh_adjust, classify_donors, donor_centroids, evaluate_embedding,
    resolve_donor_folds, shift_statistics,
)


def cohort(tmp_path, cells=5):
    rng = np.random.default_rng(17)
    obs, values = [], []
    for donor in range(12):
        for cell_type in ["A", "B"]:
            donor_z = rng.normal(size=4) + (donor >= 6) * .8
            for _ in range(cells):
                obs.append({"donor_id": f"d{donor:02}", "condition": "ASD" if donor >= 6 else "control",
                            "cell_type": cell_type, "sex": "M" if donor % 2 else "F", "age": 10 + donor,
                            # Perfect capture-batch/diagnosis confounding must be detected.
                            "batch_capture": "disease_batch" if donor >= 6 else "control_batch"})
                values.append(donor_z + rng.normal(scale=.1, size=4))
    obs = pd.DataFrame(obs, index=[f"c{i}" for i in range(len(obs))])
    z = np.asarray(values, dtype=np.float32)
    data = ad.AnnData(z, obs=obs)
    data.obsm["X_test"] = z
    data.uns["model_run_json"] = json.dumps({"obsm_key": "X_test", "fit_scope": "frozen_no_target_training", "cell_selection": "all"})
    path = tmp_path / "source embedding.h5ad"
    data.write_h5ad(path)
    return path, z, obs


def test_centroids_weight_each_donor_once_not_each_cell():
    obs = pd.DataFrame({"donor_id": ["a", "b", "b", "b"], "condition": ["control"] * 4, "cell_type": ["X"] * 4})
    table, z, _ = donor_centroids(np.array([[10], [0], [0], [0]]), obs, EvaluationConfig())
    assert table.n_cells.tolist() == [1, 3]
    assert z.mean() == 5  # Cell-weighted mean would be 2.5.


def test_cross_validation_never_fits_scaling_or_regression_to_test_donors():
    rng = np.random.default_rng(8)
    z = rng.normal(size=(18, 5))
    y = np.tile([0, 1], 9)
    folds = np.repeat([0, 1, 2], 6)
    cov = pd.DataFrame({"age": rng.normal(size=18)})
    first = classify_donors(z, y, folds, cov, 4)
    changed = z.copy()
    changed[0] += 100000
    second = classify_donors(changed, y, folds, cov, 4)
    # Perturbing a held-out donor cannot change its fellow test donors' predictions.
    for predictor in ["embedding", "embedding_residualized"]:
        np.testing.assert_allclose(first[predictor][1:6], second[predictor][1:6], atol=1e-12)
    np.testing.assert_allclose(first["covariates_only"], second["covariates_only"])
    altered_cov = cov.copy()
    altered_cov.loc[0, "age"] = 100000
    third = classify_donors(z, y, folds, altered_cov, 4)
    for predictor in first:
        np.testing.assert_allclose(first[predictor][1:6], third[predictor][1:6], atol=1e-12)


def test_shift_is_scale_invariant_after_null_standardization_and_reproducible():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(12, 4))
    y = np.repeat([0, 1], 6)
    first, delta, null, _, _ = shift_statistics(z, y, 30, 40, np.random.default_rng(9))
    second, delta2, null2, _, _ = shift_statistics(z * 7, y, 30, 40, np.random.default_rng(9))
    assert first["unadjusted_permutation_p"] == second["unadjusted_permutation_p"]
    assert first["permutation_standardized_shift"] == pytest.approx(second["permutation_standardized_shift"])
    np.testing.assert_allclose(delta2, delta * 7)
    np.testing.assert_allclose(null2, null * 7)
    assert len(null) == 40


def test_bh_preserves_input_order():
    np.testing.assert_allclose(bh_adjust([.04, .001, .02]), [.04, .003, .03])


def test_evaluation_bundle_confounded_p_suppressed_and_same_folds_across_types(tmp_path):
    source, _, _ = cohort(tmp_path)
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    folder = tmp_path / "analysis"
    config = EvaluationConfig(min_cells=3, min_donors=5, bootstrap=20, permutations=30, umap=False)
    result = evaluate_embedding(source, folder, config)
    assert result["status"] == "completed"
    assert result["evaluated_donors"] == 12
    assert "batch_capture" in result["perfect_categorical_confounders"]
    assert all(row["unadjusted_permutation_p"] is None for row in result["shift"])
    assert len(result["classification"]) == 6
    oof = pd.read_csv(folder / "tables/donor_oof_predictions.tsv", sep="\t")
    assert oof.groupby("donor_id").fold.nunique().max() == 1
    assert not oof.duplicated(["donor_id", "cell_type", "predictor"]).any()
    for path in ["report.md", "evaluation_config.json", "metrics/evaluation.json", "figures/donor_roc.png",
                 "figures/disease_shift.png", "figures/pca_condition.png", "embeddings/donor_centroids.h5ad",
                 "embeddings/disease_directions.npz", "tables/leave_one_donor_out.tsv", "tables/confounder_overlap_by_cell_type.tsv"]:
        assert (folder / path).is_file(), path
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    assert (folder / "embeddings" / source.name).is_file()
    assert "NaN" not in (folder / "metrics/evaluation.json").read_text()


def test_insufficient_cells_are_skipped_without_fabricating_scores(tmp_path):
    source, _, _ = cohort(tmp_path)
    result = evaluate_embedding(source, tmp_path / "too_small", EvaluationConfig(min_cells=20, bootstrap=5, permutations=5, umap=False))
    assert result["status"] == "completed_no_eligible_classification"
    assert result["classification"] == []
    assert all(s["shift_status"] == "skipped" for s in result["cell_type_status"])


def test_bad_folds_and_conflicting_labels_are_rejected(tmp_path):
    source, _, _ = cohort(tmp_path)
    folds = tmp_path / "bad_folds.tsv"
    pd.DataFrame({"donor_id": ["d00", "d00"], "condition": ["control", "control"], "fold": [0, 1]}).to_csv(folds, sep="\t", index=False)
    with pytest.raises(ValueError, match="unique donor_id"):
        evaluate_embedding(source, tmp_path / "bad", EvaluationConfig(), folds_file=folds)
    with pytest.raises(ValueError, match="two requested labels"):
        evaluate_embedding(source, tmp_path / "labels", EvaluationConfig(disease_label="other"))


def test_integer_donor_ids_and_shared_external_folds(tmp_path):
    _, _, obs = cohort(tmp_path)
    obs["donor_id"] = obs.donor_id.str.removeprefix("d").astype(int)
    config = EvaluationConfig()
    folds = resolve_donor_folds(obs, config)
    assert all(isinstance(donor, str) for donor in folds.donor_id)
    path = tmp_path / "shared_folds.tsv"
    folds.to_csv(path, sep="\t", index=False)
    # An explicit map overrides fold count, so the same split can be reused.
    second = resolve_donor_folds(obs, EvaluationConfig(folds=20), path)
    pd.testing.assert_frame_equal(folds, second)


def test_region_filter_and_label_conditioned_transductive_provenance(tmp_path):
    path, z, obs = cohort(tmp_path)
    data = ad.read_h5ad(path)
    # Every donor keeps cells from each region in each type.
    data.obs["brain_region"] = np.tile(["PFC", "ACC", "PFC", "ACC", "PFC"], 24)
    data.uns["model_run_json"] = json.dumps({"obsm_key": "X_test", "fit_scope": "provided_cells_transductive",
                                            "known_attributes": ["diagnosis"]})
    data.write_h5ad(path)
    result = evaluate_embedding(path, tmp_path / "region", EvaluationConfig(
        region="ACC", min_cells=2, bootstrap=5, permutations=5, umap=False))
    assert result["evaluated_cells"] == len(obs) * 2 // 5
    assert result["disease_labels_used_in_representation"] is True
    assert result["representation_fit_scope"] == "provided_cells_transductive"
    text = (tmp_path / "region/report.md").read_text()
    assert "독립 질환 검출 근거" in text
    assert "미관측 donor 일반화 근거" in text


def test_user_filename_cannot_collide_with_derived_centroids(tmp_path):
    source, _, _ = cohort(tmp_path)
    source = source.rename(tmp_path / "donor_centroids.h5ad")
    root = tmp_path / "named_input"
    evaluate_embedding(source, root, EvaluationConfig(min_cells=20, bootstrap=5, permutations=5, umap=False))
    assert ad.read_h5ad(root / "embeddings/cell_embedding.h5ad").n_obs == 120
    assert ad.read_h5ad(root / "embeddings/donor_centroids.h5ad").n_obs == 24


def test_one_command_runs_model_and_evaluation_in_user_named_folder(tmp_path):
    _, _, obs = cohort(tmp_path, cells=3)
    rng = np.random.default_rng(2)
    data = ad.AnnData(sparse.csr_matrix(rng.poisson(4, size=(len(obs), 6))), obs=obs,
                      var=pd.DataFrame(index=[f"g{i}" for i in range(6)]))
    data.layers["counts"] = data.X.copy()
    source = tmp_path / "raw.h5ad"
    data.write_h5ad(source)
    asset = tmp_path / "prior.npz"
    np.savez(asset, genes=data.var_names.to_numpy(dtype=str), embeddings=rng.normal(size=(6, 4)))
    output = tmp_path / "my named analysis"
    command = [sys.executable, str(ROOT / "LLM_pilot/scripts/02_embedding/run_analysis.py"), "--model", "genept", "--input", str(source),
               "--output", str(output), "--asset", str(asset), "--min-cells", "2", "--min-donors", "5",
               "--bootstrap", "5", "--permutations", "5", "--no-umap"]
    process = subprocess.run(command, capture_output=True, text=True, timeout=90)
    logs = "\n".join(p.read_text() for p in (output / 'logs').glob("*.log"))
    assert process.returncode == 0, process.stderr + logs
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert (output / "embeddings/genept.h5ad").is_file()
    assert (output / "tables/donor_classification.tsv").is_file()
    assert (output / 'logs/model.log').is_file()
    second = subprocess.run(command, capture_output=True, text=True, timeout=15)
    assert second.returncode != 0
    assert "new/empty analysis directory" in second.stderr
