from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

COMPARISON = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMPARISON))
from compare_results import (COMMON_FIELDS, MODELS, donor_axis_scores, paired_bootstrap,
                             validate_contract, validate_observations, weighted_pair_auc)


class ComparisonTests(unittest.TestCase):
    def test_observation_pairing_rejects_shifted_cell_rows(self):
        names = {"cell_type": ["A"], "donor": ["d0", "d1", "d2"], "region": ["R"],
                 "dataset": ["D"], "diagnosis": ["Control", "ASD", "Dup15q"]}
        frame = pd.DataFrame({"cell_type": [0, 0, 0], "donor": [0, 1, 2],
            "diagnosis": [0, 1, 0], "fold": [2, 1, 0], "dataset": [0, 0, 0]})
        self.assertEqual(validate_observations(frame, frame.copy(), names, names)["identical_cell_rows"], 3)
        with self.assertRaisesRegex(ValueError, "rows differ"):
            validate_observations(frame, frame.iloc[::-1].reset_index(drop=True), names, names)

    def test_shared_training_contract_and_gene_order_are_required(self):
        config = {key: 1 for key in COMMON_FIELDS}
        config.update(source_h5ad="/test/input.h5ad", source_split="/test/split.tsv", genes="/test/genes.txt",
                      expr_npy=None, class_labels=["Control", "ASD", "Dup15q"],
                      metadata_condition_tokens=["age", "sex", "region", "species", "dataset"])
        protocol = {"configuration": config, "source_split_sha256": "unchanged",
                    "source_h5ad": {"path": "/test/input.h5ad", "bytes": 5, "mtime_ns": 1}}
        validate_contract(protocol, protocol, ["g0", "g1"], ["g0", "g1"], ["g0", "g1"])
        with self.assertRaisesRegex(ValueError, "gene order"):
            validate_contract(protocol, protocol, ["g1", "g0"], ["g0", "g1"], ["g0", "g1"])
        changed = {**protocol, "configuration": {**config, "learning_rate": .9}}
        with self.assertRaisesRegex(ValueError, "learning_rate"):
            validate_contract(changed, protocol, ["g0"], ["g0"], ["g0"])

    def test_validation_and_test_never_fit_or_flip_training_axis(self):
        records = []
        vectors = []
        for donor in range(12):
            fold = 2 if donor < 4 else (1 if donor < 8 else 0)
            diagnosis = donor % 2
            for celltype in range(3):
                for _ in range(12):
                    records.append({"cell_type": celltype, "donor": donor, "diagnosis": diagnosis,
                                    "fold": fold, "dataset": 0})
                    sign = 1. if diagnosis else -1.
                    vectors.append([sign if fold == 2 else -sign, celltype])
        # Mixed diagnoses must be excluded from the training axis altogether.
        for diagnosis in [0, 1]:
            for celltype in range(3):
                for _ in range(12):
                    records.append({"cell_type": celltype, "donor": 12, "diagnosis": diagnosis,
                                    "fold": 2, "dataset": 0})
                    vectors.append([1e6 if diagnosis else -1e6, 0.])
        observations = pd.DataFrame(records)
        names = {"cell_type": ["A", "B", "C"], "donor": [f"d{i}" for i in range(13)],
                 "diagnosis": ["Control", "ASD", "Dup15q"]}
        z = np.asarray(vectors, dtype=np.float32)
        summaries, scores, axes, info = donor_axis_scores(z, observations, names, model="baseline_v2")
        self.assertEqual(summaries["validation"]["macro_AUROC"], 0.)
        self.assertEqual(summaries["test"]["macro_AUROC"], 0.)
        self.assertEqual(info["excluded_mixed_diagnosis_donors"], ["d12"])
        self.assertEqual((info["train_donors"], info["train_cells"]), (4, 144))
        mutated = z.copy()
        mutated[observations.fold.eq(0)] *= -10000
        other, _, other_axes, _ = donor_axis_scores(mutated, observations, names, model="baseline_v2")
        np.testing.assert_array_equal(axes, other_axes)
        self.assertEqual(other["validation"], summaries["validation"])
        self.assertEqual(other["test"]["macro_AUROC"], 1.)

    def test_pairwise_weighted_auc_matches_duplicated_donor_oracle(self):
        positive, negative = np.array([.5, .8]), np.array([.1, .5, .9])
        pw, nw = np.array([2, 1]), np.array([1, 3, 2])
        labels = np.r_[np.ones(pw.sum()), np.zeros(nw.sum())]
        scores = np.r_[np.repeat(positive, pw), np.repeat(negative, nw)]
        self.assertAlmostEqual(weighted_pair_auc(positive, negative, pw, nw), roc_auc_score(labels, scores))

    def test_bootstrap_reuses_same_donor_draw_across_models_and_celltypes(self):
        rows = []
        # Imperfect ranking varies across donor resamples. The two models have
        # identical rankings, so only paired resampling guarantees zero deltas.
        values = [.1, .7, .4, .8, .3, .6, .9, .5]
        for split in ("validation", "test"):
            for model in MODELS:
                for celltype in ("A", "B", "C"):
                    for donor, value in enumerate(values):
                        if celltype == "C" and donor == 0:
                            continue
                        rows.append({"model": model, "split": split, "cell_type": celltype,
                            "donor_id": f"d{donor}", "diagnosis": donor % 2, "n_cells": 12,
                            "score": value + (10 if model == "modified_v0" else 0), "axis_defined": True})
        scores = pd.DataFrame(rows)
        intervals, diagnostics = paired_bootstrap(scores, repetitions=99, seed=20261203)
        np.testing.assert_allclose(intervals.modified_minus_baseline, 0, atol=1e-15)
        np.testing.assert_allclose(intervals.ci95_lower, 0, atol=1e-15)
        np.testing.assert_allclose(intervals.ci95_upper, 0, atol=1e-15)
        self.assertEqual(diagnostics["validation"]["unique_donors"], 8)
        self.assertEqual(diagnostics["validation"]["valid_repetitions"], 99)


if __name__ == "__main__":
    unittest.main()
