"""Tests of crossed-model aggregation; no RNA, model fits or GPU are used."""
from importlib import util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/03_03_summarize_graph_reproducibility.py'
SPEC = util.spec_from_file_location('graph_repeat_summary_tests', SCRIPT)
summary = util.module_from_spec(SPEC); sys.modules[SPEC.name] = summary; SPEC.loader.exec_module(summary)
MATH, KERNELS = summary.load_math()


def probs(scores):
    scores = np.asarray(scores, dtype=float)
    return np.stack((1 - scores, scores), axis=1)


def auc(labels, probabilities):
    return np.mean([roc_auc_score(labels == i, probabilities[:, i]) for i in range(probabilities.shape[1])])


class GraphRepetitionSummaryTests(unittest.TestCase):
    def test_grid_is_crossed_and_does_not_duplicate_real_or_text_by_graph_seed(self):
        grid = summary.expected_coordinates([1, 2, 3], [11, 12, 13], [21, 22, 23])
        self.assertEqual(len(grid), 45)
        self.assertEqual(sum(k[0] == 'disease_gene' for k in grid), 9)
        self.assertEqual(sum(k[0] == 'shuffled_disease_gene' for k in grid), 27)
        self.assertEqual(sum(k[0] == 'disease_text' for k in grid), 9)
        self.assertTrue(all(k[2] is None for k in grid if k[0] != 'shuffled_disease_gene'))

    def test_missing_or_partial_ledger_is_pending_even_when_outputs_exist(self):
        with TemporaryDirectory() as temp:
            root = Path(temp); config = root / 'config.json'; config.write_text('{}')
            path = root / 'aggregation_inputs.json'
            settings = {'e1_seeds': [1], 'e2_seeds': [2], 'graph_seeds': [3]}
            self.assertIsNone(summary.inspect_readiness(root, settings, config, path)[0])
            path.write_text(json.dumps({'complete': False, 'runs': []}))
            self.assertIn('incomplete', summary.inspect_readiness(root, settings, config, path)[1][0])

    def test_completed_ledger_requires_exact_grid_and_frozen_config(self):
        with TemporaryDirectory() as temp:
            root = Path(temp); config = root / 'config.json'; config.write_text('{}')
            path = root / 'aggregation_inputs.json'
            settings = {'e1_seeds': [1], 'e2_seeds': [2], 'graph_seeds': [3]}
            runs = [{'arm': arm, 'e1_seed': e1, 'graph_seed': graph, 'e2_seed': e2}
                    for arm, e1, graph, e2 in summary.expected_coordinates([1], [2], [3])]
            ledger = {'complete': True, 'config_sha256': summary.sha(config), 'expected_runs': 3,
                      'execution_binding': 'fixed_protocol', 'runs': runs}
            path.write_text(json.dumps(ledger))
            self.assertIn('training manifest', summary.inspect_readiness(root, settings, config, path)[1][0])
            (root/'training_manifest.json').write_text(json.dumps({'complete': True,
                'runs_completed': 3, 'execution_binding': 'fixed_protocol'}))
            path.write_text(json.dumps(ledger))
            self.assertEqual(len(summary.inspect_readiness(root, settings, config, path)[0]['runs']), 3)
            ledger['runs'].append(runs[0]); path.write_text(json.dumps(ledger))
            with self.assertRaisesRegex(ValueError, 'crossed model grid'):
                summary.inspect_readiness(root, settings, config, path)
            ledger['runs'] = runs[:-1]; ledger['config_sha256'] = 'changed'; path.write_text(json.dumps(ledger))
            with self.assertRaisesRegex(ValueError, 'different frozen configuration'):
                summary.inspect_readiness(root, settings, config, path)

    def test_bootstrap_matches_literal_donor_resampling_for_unequal_arm_grid_counts(self):
        labels = np.array([0, 0, 0, 1, 1, 1])
        rng = np.random.default_rng(41)
        predictions = {}
        for key in summary.expected_coordinates([1, 2], [7, 8], [12, 13]):
            predictions[key] = probs(rng.uniform(.02, .98, len(labels)))
        weights = np.array([[1, 1, 1, 1, 1, 1], [2, 0, 1, 0, 2, 1], [0, 3, 0, 1, 0, 2]])
        result = summary.bootstrap_overall_contrasts(labels, predictions, weights, KERNELS)
        for index, weight in enumerate(weights):
            rows = np.repeat(np.arange(len(labels)), weight)
            means = {arm: np.mean([auc(labels[rows], value[rows])
                    for key, value in predictions.items() if key[0] == arm]) for arm in summary.ARMS}
            for baseline in result:
                self.assertAlmostEqual(result[baseline][index], means['disease_gene'] - means[baseline], places=13)

    def test_average_metric_is_not_probability_ensemble_metric(self):
        labels = np.array([0, 0, 1, 1]); predictions = {}
        candidate = [probs([.01, .02, .03, .04]), probs([.9, .8, .7, .6])]
        for seed in (1, 2):
            predictions[('disease_gene', 10, None, seed)] = candidate[seed - 1]
            predictions[('disease_text', 10, None, seed)] = probs([.5, .5, .5, .5])
            predictions[('shuffled_disease_gene', 10, 20, seed)] = probs([.5, .5, .5, .5])
        actual = summary.bootstrap_overall_contrasts(labels, predictions, np.ones((1, 4)), KERNELS)['disease_text'][0]
        ensemble_difference = auc(labels, np.mean(candidate, axis=0)) - .5
        self.assertAlmostEqual(actual, 0)
        self.assertAlmostEqual(ensemble_difference, -.5)

    def test_e1_pairing_and_graph_mean_weights(self):
        rows = []
        for e1 in [1, 2]:
            for arm, graph, score in [('disease_text', None, .6 + .01*e1),
                    ('disease_gene', None, .7 + .02*e1), ('shuffled_disease_gene', 5, .5),
                    ('shuffled_disease_gene', 6, .7)]:
                for e2 in [10, 11]:
                    rows.append(dict(arm=arm, e1_seed=e1, graph_seed=graph, e2_seed=e2,
                        macro_OVR_AUROC=score, balanced_accuracy=.5, macro_f1=.5, control_recall=.5))
        e1, graph, metrics = summary.summarize_metrics(pd.DataFrame(rows), [1, 2], [5, 6])
        self.assertEqual(len(graph), 4)
        np.testing.assert_allclose(e1.real_minus_text, [.11, .12])
        np.testing.assert_allclose(e1.real_minus_mean_shuffled, [.12, .14])
        self.assertAlmostEqual(metrics.loc[metrics.arm == 'shuffled_disease_gene', 'mean_macro_OVR_AUROC'].iloc[0], .6)

    def test_alignment_rejects_duplicate_or_changed_donor_targets(self):
        frame = pd.DataFrame({'donor_id': ['a', 'b', 'c', 'd'], 'class_index': [0, 0, 1, 1],
            'probability_0': [.9, .8, .2, .1], 'probability_1': [.1, .2, .8, .9]})
        donor_ids, labels, expected = MATH.align_table(frame, classes=2)
        _, _, shuffled = MATH.align_table(frame.iloc[::-1], donor_ids, labels, classes=2)
        np.testing.assert_array_equal(shuffled, expected)
        duplicate = frame.copy(); duplicate.loc[1, 'donor_id'] = 'a'
        with self.assertRaisesRegex(ValueError, 'unique donor'):
            MATH.align_table(duplicate, classes=2)
        changed = frame.copy(); changed.loc[0, 'class_index'] = 1
        with self.assertRaisesRegex(ValueError, 'diagnosis changed'):
            MATH.align_table(changed, donor_ids, labels, classes=2)

    def test_analysis_protocol_refuses_changes_after_freezing(self):
        with TemporaryDirectory() as temp:
            root = Path(temp); config = root / 'config.json'; config.write_text('{}')
            settings = {'e1_seeds': [1, 2, 3], 'e2_seeds': [11, 12, 13], 'graph_seeds': [21, 22, 23]}
            summary.freeze_protocol(root, settings, config, root, root/'ledger.json', 9999, 42)
            with self.assertRaisesRegex(ValueError, 'protocol changed'):
                summary.freeze_protocol(root, settings, config, root, root/'ledger.json', 19999, 42)

    def test_prediction_loader_checks_completed_ledger_hashes_before_metrics(self):
        with TemporaryDirectory() as temp:
            root = Path(temp); prediction_path = root/'predictions.tsv'; run_path = root/'run.json'
            frame = pd.DataFrame({'donor_id': ['a', 'b', 'c', 'd'], 'class_index': [0, 0, 1, 1],
                'probability_0': [.9, .8, .2, .1], 'probability_1': [.1, .2, .8, .9]})
            frame.to_csv(prediction_path, sep='\t', index=False)
            run_path.write_text(json.dumps({'complete': True, 'updates_completed': 2580,
                'seed': 2, 'e1_seed': 1, 'graph_seed': None, 'variant': 'disease_gene',
                'all_master_cells_in_readout': 20610023}))
            ledger = {'runs': [{'arm': 'disease_gene', 'e1_seed': 1, 'graph_seed': None,
                'e2_seed': 2, 'adopted': False, 'predictions': str(prediction_path),
                'run_manifest': str(run_path), 'predictions_sha256': summary.sha(prediction_path),
                'run_manifest_sha256': summary.sha(run_path)}]}
            loaded = summary.load_predictions(root, ledger, MATH.align_table, classes=2, required_donors=4)
            self.assertAlmostEqual(loaded[3].macro_OVR_AUROC.iloc[0], 1)
            frame.loc[0, ['probability_0', 'probability_1']] = [.6, .4]
            frame.to_csv(prediction_path, sep='\t', index=False)
            with self.assertRaisesRegex(ValueError, 'changed after'):
                summary.load_predictions(root, ledger, MATH.align_table, classes=2, required_donors=4)

    def test_status_does_not_create_missing_output_or_start_work(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            value = summary.run(root, root/'missing-config.json', status_only=True)
            self.assertFalse(value['complete'])
            self.assertEqual(list(root.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
