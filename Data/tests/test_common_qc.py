"""Small sparse fixtures test biological QC decisions without Scrublet downloads."""
from pathlib import Path
import importlib.util
import json
import sys

import numpy as np
import pytest
from scipy import sparse

_path = Path(__file__).resolve().parents[1] / "scripts/common_qc.py"
_spec = importlib.util.spec_from_file_location("brain_common_qc", _path)
qc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = qc
_spec.loader.exec_module(qc)


def config(**overrides):
    settings = dict(minimum_genes=1, minimum_umi=1, minimum_mito_genes=1,
        minimum_cells_per_library=1, umi_mad_multiplier=100.0)
    settings.update(overrides)
    return qc.QCConfig(**settings)


def scores_zero(matrix, **kwargs):
    assert sparse.isspmatrix_csr(matrix)
    return np.zeros(matrix.shape[0])


def test_default_confirmed_thresholds():
    c = qc.QCConfig()
    assert (c.minimum_genes, c.minimum_umi, c.maximum_mito_percent,
            c.minimum_mito_genes, c.minimum_cells_per_library) == (500, 800, 5., 5, 300)
    assert (c.umi_mad_multiplier, c.mad_consistency_scale,
            c.doublet_threshold, c.expected_doublet_rate, c.seed) == (4., 1.4826, .3, .1, 0)


def test_inclusive_lower_and_mito_thresholds_strict_doublet_boundary():
    # Counts of 100: 5% passes, 6% fails. At exactly 0.30, a cell is not a doublet.
    matrix = sparse.csr_matrix([[5, 95], [6, 94], [5, 95], [5, 95], [4, 95]])
    seen = []
    def scorer(values, **kwargs):
        seen.append((values.copy(), kwargs))
        return qc.DoubletScores(np.array([.30, .300001, .1]), automatic_threshold=.01)
    result = qc.run_common_qc(matrix, np.array([True, False]),
        config=config(minimum_genes=2, minimum_umi=100), scorer=scorer)
    assert result.keep.tolist() == [True, False, False, True, False]
    assert result.cells.n_umi.tolist() == [100, 100, 100, 100, 99]
    assert seen[0][0].shape == (3, 2)
    assert seen[0][1] == {"expected_doublet_rate": .1, "seed": 0}
    assert result.summary["scrublet_automatic_threshold_unused"] == .01
    assert result.cells.loc[2, "qc_fail"] == "doublet"
    assert result.cells.loc[1, "qc_fail"] == "high_mito"
    assert result.cells.loc[4, "qc_fail"] == "low_umi"


def test_gene_detection_counts_positive_features_not_umi_or_explicit_zeros():
    # Explicit zero and repeated sparse index must not create extra detected genes.
    matrix = sparse.csr_matrix((np.array([0, 2, 3, 1, 1]),
        np.array([0, 1, 1, 0, 1]), np.array([0, 3, 5])), shape=(2, 3))
    original = (matrix.data.copy(), matrix.indices.copy(), matrix.indptr.copy())
    result = qc.run_common_qc(matrix, np.zeros(3, dtype=bool),
        config=config(minimum_genes=2), scorer=scores_zero)
    assert result.cells.n_genes.tolist() == [1, 2]
    assert result.cells.n_umi.tolist() == [5, 2]
    assert result.keep.tolist() == [False, True]
    for before, after in zip(original, [matrix.data, matrix.indices, matrix.indptr]):
        np.testing.assert_array_equal(before, after)


def test_mad_reference_uses_only_lower_and_mito_survivors():
    matrix = sparse.csr_matrix([[10, 90], [10, 90], [10, 90],
                                [10, 90], [10, 90], [10, 990], [9999, 1], [0, 1]])
    result = qc.run_common_qc(matrix, np.array([True, False]),
        config=config(minimum_umi=100, maximum_mito_percent=10, umi_mad_multiplier=4),
        scorer=scores_zero)
    assert result.summary["log10_umi_median"] == 2.
    assert result.summary["log10_umi_mad"] == 0.
    assert result.summary["log10_umi_upper"] == 2.
    assert result.cells.loc[5, "qc_fail"] == "high_umi"
    assert result.cells.loc[6, "qc_fail"] == "high_mito"
    assert result.cells.loc[7, "qc_fail"] == "low_umi"
    assert result.summary["scored_cells"] == 5


def test_nonzero_mad_matches_independent_formula():
    counts = np.array([10, 20, 40, 80, 160])
    result = qc.run_common_qc(sparse.csr_matrix(counts[:, None]), np.zeros(1, dtype=bool),
        config=config(umi_mad_multiplier=4), scorer=scores_zero)
    logs = np.log10(counts)
    median = np.median(logs)
    mad = np.median(np.abs(logs - median))
    assert result.summary["log10_umi_upper"] == pytest.approx(median + 4 * 1.4826 * mad)


@pytest.mark.parametrize("n_mt", [0, 4])
def test_missing_or_insufficient_mito_is_nan_not_zero(n_mt):
    matrix = sparse.csr_matrix(np.ones((3, 6), dtype=int))
    mask = np.arange(6) < n_mt
    result = qc.run_common_qc(matrix, mask,
        config=config(minimum_mito_genes=5), scorer=scores_zero)
    assert result.keep.all()
    assert result.cells.pct_mito.isna().all()
    assert not result.cells.mito_qc_applied.any()
    assert result.summary["mito_not_applied_reason"] == "fewer_than_minimum_mito_genes"


def test_small_library_is_excluded_without_calling_scorer():
    def fail_if_called(*args, **kwargs):
        pytest.fail("a library already below the final minimum should not be scored")
    result = qc.run_common_qc(sparse.csr_matrix([[1], [1]]), np.array([False]),
        config=config(minimum_cells_per_library=3), scorer=fail_if_called)
    assert not result.keep.any()
    assert result.summary["status"] == "excluded_insufficient_pre_doublet_cells"
    assert result.cells.doublet_score.isna().all()
    assert result.cells.qc_fail.str.contains("library_below_minimum_cells").all()


def test_final_library_size_is_rechecked_after_doublet_removal():
    result = qc.run_common_qc(sparse.csr_matrix([[1], [1], [1]]), np.array([False]),
        config=config(minimum_cells_per_library=3),
        scorer=lambda matrix, **kwargs: np.array([.3, .30001, .1]))
    assert not result.keep.any()
    assert result.summary["status"] == "excluded_insufficient_post_doublet_cells"
    assert result.summary["doublet_cells"] == 1
    assert result.cells.scrublet_scored.all()
    assert result.cells.loc[1, "qc_fail"] == "doublet;library_below_minimum_cells"


@pytest.mark.parametrize("bad_result", [np.array([.1]), np.array([np.nan, .1]),
                                        np.array([.1, 1.1]), np.array([-.1, .2])])
def test_invalid_scrublet_result_blocks_entire_library(bad_result):
    result = qc.run_common_qc(sparse.csr_matrix([[1], [1]]), np.array([False]),
        config=config(), scorer=lambda matrix, **kwargs: bad_result)
    assert not result.keep.any()
    assert result.summary["status"] == "excluded_scrublet_failure"
    assert result.summary["scrublet_status"] == "failed"
    assert result.cells.doublet_score.isna().all()
    assert result.cells.qc_fail.eq("scrublet_failed").all()


def test_scrublet_exception_is_not_treated_as_singlets():
    def unavailable(*args, **kwargs):
        raise ImportError("scrublet dependency unavailable")
    result = qc.run_common_qc(sparse.csr_matrix([[2], [2]]), np.array([False]),
        config=config(), scorer=unavailable)
    assert result.summary["scrublet_error"].startswith("ImportError:")
    assert result.summary["kept_cells"] == 0
    assert not result.cells.scrublet_scored.any()
    assert result.cells.doublet_score.isna().all()


def test_no_dense_conversion_and_no_normalization():
    class NoDenseCSR(sparse.csr_matrix):
        def toarray(self, *args, **kwargs):
            raise AssertionError("dense conversion prohibited")
    matrix = NoDenseCSR([[1, 9], [2, 8], [3, 7]])
    before = matrix.data.copy()
    result = qc.run_common_qc(matrix, np.array([False, False]),
        config=config(), scorer=scores_zero)
    assert result.keep.all()
    np.testing.assert_array_equal(before, matrix.data)
    assert result.cells.n_umi.tolist() == [10., 10., 10.]


@pytest.mark.parametrize("values", [[1, .5], [1, -1], [1, np.nan], [1, np.inf]])
def test_non_raw_or_invalid_counts_rejected(values):
    with pytest.raises(ValueError, match="raw integer"):
        qc.run_common_qc(sparse.csr_matrix([values]), np.array([False, False]),
            config=config(), scorer=scores_zero)


def test_empty_library_has_explicit_exclusion():
    result = qc.run_common_qc(sparse.csr_matrix((0, 2)), np.zeros(2, dtype=bool),
        config=config(), scorer=scores_zero)
    assert result.cells.empty and len(result.keep) == 0
    assert result.summary["status"] == "excluded_insufficient_pre_doublet_cells"
    assert result.summary["log10_umi_upper"] is None
    json.dumps(result.summary, allow_nan=False)


def test_summary_is_strict_json_even_when_mito_and_doublet_scores_are_missing():
    result = qc.run_common_qc(sparse.csr_matrix([[1], [1]]), np.array([False]),
        config=config(minimum_cells_per_library=np.int64(3)), scorer=scores_zero)
    assert result.cells.pct_mito.isna().all()
    assert result.cells.doublet_score.isna().all()
    assert json.loads(json.dumps(result.summary, allow_nan=False))["criteria"]["minimum_cells_per_library"] == 3


def test_dense_input_and_bad_mito_order_rejected():
    with pytest.raises(TypeError, match="sparse"):
        qc.run_common_qc(np.ones((2, 2)), np.array([False, False]), config=config())
    with pytest.raises(ValueError, match="gene order"):
        qc.run_common_qc(sparse.eye(2), np.array([False]), config=config())


@pytest.mark.parametrize("overrides", [{"minimum_genes": 0}, {"minimum_umi": True},
    {"minimum_cells_per_library": 2.5}, {"maximum_mito_percent": np.nan},
    {"doublet_threshold": 1.1}, {"expected_doublet_rate": 0}, {"seed": -1}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        config(**overrides)
