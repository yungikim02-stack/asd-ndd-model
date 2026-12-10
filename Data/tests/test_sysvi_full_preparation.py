import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy import sparse


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PREP = load('sysvi_full_preparation_tested', SCRIPTS / 'prepare_sysvi_full_master.py')
RUN = load('sysvi_full_supervisor_tested', SCRIPTS / 'run_sysvi_full_master.py')


class FullPreparationTests(unittest.TestCase):
    def test_shared_denominator_and_selected_feature_values(self):
        counts = sparse.csr_matrix([[2, 1000, 6, 2], [3, 0, 3, 6]], dtype=np.int32)
        common = np.array([0, 2, 3])
        got, totals = PREP.normalize_common(counts, common, np.array([0, 2]))
        expected = np.log1p(np.array([[2, 2], [3, 6]]) * 10000 / np.array([[10], [12]]))
        np.testing.assert_allclose(got, expected, rtol=1e-6)
        np.testing.assert_array_equal(totals, [10, 12])
        np.testing.assert_array_equal(counts.toarray(), [[2, 1000, 6, 2], [3, 0, 3, 6]])

    def test_sparse_chunks_cover_every_row_and_respect_nnz_bound(self):
        pointers = np.array([0, 3, 3, 8, 10, 11, 15], dtype=np.int64)
        chunks = list(PREP.bounded_spans(pointers, 0, max_rows=3, max_nnz=6))
        rows = [r for a, b in chunks for r in range(a, b)]
        self.assertEqual(rows, list(range(6)))
        self.assertTrue(all(b - a <= 3 and pointers[b] - pointers[a] <= 6 for a, b in chunks))
        with self.assertRaises(ValueError):
            list(PREP.bounded_spans(np.array([0, 7]), 0, max_rows=3, max_nnz=6))

    def test_paired_feature_slices_use_identical_shared_normalization(self):
        counts = sparse.csr_matrix([[2, 1000, 6, 2], [3, 0, 3, 6]], dtype=np.int32)
        common = np.array([0, 2, 3])
        shared, _ = PREP.normalize_common(counts, common)
        for positions in [np.array([0, 2]), np.array([1, 2])]:
            independently, _ = PREP.normalize_common(counts, common, positions)
            np.testing.assert_array_equal(shared[:, positions], independently)

    def test_shared_row_cache_refuses_different_rows_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'validation_rows.npy'
            values = np.array([2, 8, 19], dtype=np.int64)
            PREP.save_or_verify_array(path, values)
            original = path.read_bytes()
            PREP.save_or_verify_array(path, values.copy())
            with self.assertRaises(ValueError):
                PREP.save_or_verify_array(path, np.array([2, 8, 20], dtype=np.int64))
            self.assertEqual(path.read_bytes(), original)

    def test_reference_sampling_handles_noncontiguous_source_blocks(self):
        codes = np.array([0] * 20 + [1] * 15 + [0] * 10 + [1] * 25)
        blocks = pd.DataFrame({'dataset': ['a', 'b', 'a', 'b'],
            'start_row_inclusive': [0, 20, 35, 45], 'stop_row_exclusive': [20, 35, 45, 70],
            'cells': [20, 15, 10, 25]})
        config = {'seed': 0, 'categories': ['a', 'b'], 'discovery_windows_per_dataset': 8,
                  'discovery_window_rows': 5, 'validation_max_per_dataset': 10, 'validation_fraction': .1}
        discovery, validation, initial = PREP.representative_rows(codes, blocks, config)
        self.assertEqual(set(codes[discovery]), {0, 1})
        self.assertEqual(set(codes[initial]), {0, 1})
        self.assertEqual(set(codes[validation]), {0, 1})
        self.assertFalse(np.intersect1d(discovery, validation).size)
        self.assertFalse(np.intersect1d(initial, validation).size)
        for first, second in zip((discovery, validation, initial), PREP.representative_rows(codes, blocks, config)):
            np.testing.assert_array_equal(first, second)

    def test_unreviewed_or_changed_config_is_not_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'config.json'
            path.write_text('{}')
            config = {'report': str(root)}
            self.assertFalse(RUN.readiness(config, path)[0])
            RUN.save(root / 'ready_to_run.json', {'complete': True, 'tests_passed': True,
                'config_sha256': RUN.sha(path), 'code_sha256': RUN.code_identity()})
            self.assertTrue(RUN.readiness(config, path)[0])
            path.write_text('{"changed":true}')
            self.assertFalse(RUN.readiness(config, path)[0])

    def test_published_h5ad_preserves_count_identity_and_both_embeddings(self):
        import anndata as ad
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / 'source.h5ad'
            original = sparse.csr_matrix(np.arange(40, dtype=np.int32).reshape(8, 5))
            ad.AnnData(X=original).write_h5ad(source)
            original_hash = RUN.sha(source)
            out, report = base / 'out', base / 'reports'
            out.mkdir()
            (report / 'evaluation').mkdir(parents=True)
            RUN.save(out / 'preparation_manifest.json', {'source_identity': RUN.identity(source)})
            RUN.save(out / 'training_manifest.json', {'complete': True})
            RUN.save(out / 'latent_manifest.json', {'complete': True, 'shape': [8, 30]})
            RUN.save(report / 'evaluation/evaluation_verification.json', {'complete': True})
            (report / 'evaluation/report.md').write_text('# comparison\n')
            latent = np.arange(240, dtype=np.float32).reshape(8, 30)
            np.save(out / 'embeddings.npy', latent)
            np.save(out / 'pca_embeddings.npy', -latent)
            result = RUN.publish({'source_data': str(source), 'output': str(out), 'report': str(report),
                'expected_shape': [8, 5], 'batch_key': 'dataset', 'integration_scope': 'fixture',
                'preparation': {'normalization': 'fixture'}})
            self.assertTrue(result['complete'])
            restored = ad.read_h5ad(out / 'sysvi_integrated.h5ad', backed='r')
            np.testing.assert_array_equal(restored.X[:].toarray(), original.toarray())
            np.testing.assert_array_equal(restored.obsm['X_sysvi'], latent)
            np.testing.assert_array_equal(restored.obsm['X_pca_before'], -latent)
            restored.file.close()
            self.assertEqual(RUN.sha(source), original_hash)

    def test_two_published_versions_keep_distinct_embeddings_and_identical_raw_counts(self):
        import anndata as ad
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / 'source.h5ad'
            original = sparse.csr_matrix(np.arange(40, dtype=np.int32).reshape(8, 5))
            ad.AnnData(X=original).write_h5ad(source)
            original_hash = RUN.sha(source)
            out, report = base / 'out', base / 'reports'
            out.mkdir(); report.mkdir()
            (report / 'report.md').write_text('# same-cell four-representation comparison\n')
            RUN.save(report / 'gene_selection_comparison.json', {'complete': True, 'overlap': 1})
            RUN.save(report / 'comparison_verification.json', {'complete': True})
            for i, arm in enumerate(['hvg3000', 'disease3000']):
                folder, evaluation = out / arm, report / 'evaluation' / arm
                folder.mkdir(); evaluation.mkdir(parents=True)
                RUN.save(folder / 'preparation_manifest.json', {'source_identity': RUN.identity(source)})
                RUN.save(folder / 'training_manifest.json', {'complete': True})
                RUN.save(folder / 'latent_manifest.json', {'complete': True, 'shape': [8, 30]})
                RUN.save(evaluation / 'evaluation_verification.json', {'complete': True})
                (evaluation / 'report.md').write_text('# per-feature-space comparison\n')
                latent = np.arange(240, dtype=np.float32).reshape(8, 30) + i
                np.save(folder / 'embeddings.npy', latent)
                np.save(folder / 'pca_embeddings.npy', -latent)
            result = RUN.publish({'source_data': str(source), 'output': str(out), 'report': str(report),
                'expected_shape': [8, 5], 'batch_key': 'dataset', 'integration_scope': 'fixture',
                'preparation': {'normalization': 'fixture'},
                'gene_versions': {'hvg3000': {}, 'disease3000': {}}})
            self.assertTrue(result['complete'])
            self.assertEqual(set(result['gene_versions']), {'hvg3000', 'disease3000'})
            for i, arm in enumerate(['hvg3000', 'disease3000']):
                restored = ad.read_h5ad(out / arm / 'sysvi_integrated.h5ad', backed='r')
                np.testing.assert_array_equal(restored.X[:].toarray(), original.toarray())
                np.testing.assert_array_equal(restored.obsm['X_sysvi'],
                    np.arange(240, dtype=np.float32).reshape(8, 30) + i)
                restored.file.close()
            self.assertEqual(RUN.sha(source), original_hash)


if __name__ == '__main__':
    unittest.main()
