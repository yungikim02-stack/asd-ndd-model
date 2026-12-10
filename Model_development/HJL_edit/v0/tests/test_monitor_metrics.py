from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "monitor"))
from metrics_worker import checkpoint_epoch, clinical_eligibility, clinical_metrics_from_embeddings, compute_link_metrics, load_cached_data, sha256
from hjl_edit.model import DiseaseGeneContrastiveLoss


class SourceOnly(nn.Module):
    def forward(self, values):
        return values[:, :2]


class ToyPrior(nn.Module):
    def forward_joint(self):
        return torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [1., 0.], [-1., 0.]])


class MonitorTests(unittest.TestCase):
    def test_link_auroc_uses_all_gene_candidates_and_names_training_links(self):
        model = nn.Module()
        model.prior = ToyPrior()
        model.dg_objective = DiseaseGeneContrastiveLoss([0, 0, 1], [0, 1, 2], [1., 1., 1.],
                                                       3, 2, torch.ones(256), d=2)
        model.dg_objective.query_mlp = SourceOnly()
        record = compute_link_metrics(model, ["ASD", "Dup15q"])
        self.assertEqual(record["link_by_disease"], {"ASD": 1., "Dup15q": 1.})
        self.assertEqual(record["link_macro"], 1.)
        self.assertEqual(record["evaluation_set"], "training_links")
        self.assertEqual(record["link_gene_counts"]["ASD"], {"positive": 2, "unobserved": 1})

    def test_checkpoint_epoch_reports_in_progress_and_completed_epochs(self):
        self.assertEqual(checkpoint_epoch({"epoch": 4, "batch_offset": 100}, "last"), 5)
        self.assertEqual(checkpoint_epoch({"epoch": 5, "batch_offset": 0}, "last"), 5)
        self.assertEqual(checkpoint_epoch({"epoch": 5}, "best"), 5)

    def test_clinical_cache_reconstructs_original_rows_without_reading_h5ad(self):
        from scipy import sparse
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cache = root / "monitor/cache_eval"
            cache.mkdir(parents=True)
            for name in ("source_h5ad", "source_split", "genes"):
                (root / name).write_text("identity only; not a readable H5AD")
            config = root / "config.json"
            config.write_text("{}")
            np.savez(root / "knowledge.npz", genes=np.array(["g0", "g1"]))
            settings = {name: str(root / name) for name in ("source_h5ad", "source_split", "genes")}
            settings.update(knowledge="knowledge.npz", expr_npy=None)
            sparse.save_npz(cache / "expression.npz", sparse.csr_matrix(np.array([[1., 2.], [3., 4.]], dtype=np.float32)))
            np.savez(cache / "metadata.npz", cell_type=np.array([0, 0]), donor=np.array([0, 1]),
                     diagnosis=np.array([0, 1]), age=np.zeros(2, dtype=np.float32), sex=np.zeros(2, dtype=np.int64),
                     region=np.zeros(2, dtype=np.int64), species=np.zeros(2, dtype=np.int64),
                     dataset=np.zeros(2, dtype=np.int64), fold=np.array([2, 1]))
            (cache / "genes.json").write_text(json.dumps(["g0", "g1"]))
            (cache / "names.json").write_text(json.dumps({"cell_type": ["A"], "donor": ["d0", "d1"]}))

            def identity(path):
                stat = path.stat()
                return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}

            manifest = {"complete": True, "shape": [2, 2],
                        "identity": {"config_sha256": sha256(config), "knowledge_sha256": sha256(root / "knowledge.npz"),
                                     "sources": {name: identity(Path(settings[name])) for name in ("source_h5ad", "source_split", "genes")}},
                        "files": {name: identity(cache / name) for name in ("expression.npz", "metadata.npz", "genes.json", "names.json")}}
            (cache / "manifest.json").write_text(json.dumps(manifest))
            phases = []
            data, fold = load_cached_data(root, settings, {"genes": np.array(["g0", "g1"])},
                                         lambda phase, **facts: phases.append(phase), config_path=config, once=True)
            np.testing.assert_array_equal(data.X.toarray(), [[1., 2.], [3., 4.]])
            np.testing.assert_array_equal(fold, [2, 1])
            self.assertEqual(data.names["donor"], ["d0", "d1"])
            self.assertEqual(phases, ["loading_local_rna_cache"])
            with self.assertRaises(ValueError):
                load_cached_data(root, settings, {"genes": np.array(["g1", "g0"])},
                                 lambda *args, **kwargs: None, config_path=config, once=True)

    def test_clinical_axis_uses_train_only_and_excludes_mixed_and_test_donors(self):
        donors = []; diagnoses = []; celltypes = []; folds = []; vectors = []
        # Two donors/class in train and validation, 12 cells/type/donor.
        for donor in range(10):
            fold = 2 if donor < 4 else (1 if donor < 8 else 0)
            diagnosis = donor % 2
            for celltype in range(3):
                for cell in range(12):
                    donors.append(donor); diagnoses.append(diagnosis); celltypes.append(celltype); folds.append(fold)
                    # Deliberately reverse validation orientation: AUROC must be 0,
                    # proving the axis was not fitted to validation labels.
                    sign = 1. if diagnosis else -1.
                    vectors.append([sign if fold == 2 else -sign, float(celltype)])
        # A mixed train donor must be excluded completely.
        for diagnosis in (0, 1):
            for celltype in range(3):
                for cell in range(12):
                    donors.append(10); diagnoses.append(diagnosis); celltypes.append(celltype); folds.append(2)
                    vectors.append([1.e6 if diagnosis else -1.e6, 0.])
        data = SimpleNamespace(donor=np.asarray(donors), diagnosis=np.asarray(diagnoses),
                               cell_type=np.asarray(celltypes), names={"cell_type": ["A", "B", "C"],
                               "donor": [f"d{i}" for i in range(11)]})
        fold = np.asarray(folds)
        eligible, mixed = clinical_eligibility(data, fold)
        self.assertEqual(mixed, [10])
        self.assertFalse(bool(eligible[data.donor >= 8].any()))
        embeddings = np.asarray(vectors, dtype=np.float32)
        embeddings[fold == 0] = np.nan  # Test embeddings must never be consulted.
        result = clinical_metrics_from_embeddings(embeddings, data, fold)
        self.assertEqual(result["clinical_macro"], 0.)
        self.assertEqual(result["clinical_by_celltype"], {"A": 0., "B": 0., "C": 0.})
        self.assertEqual(result["excluded_mixed_diagnosis_donors"], ["d10"])
        self.assertEqual((result["n_train_donors"], result["n_val_donors"]), (4, 4))
        self.assertEqual(result["test_cells_embedded_or_scored"], 0)


if __name__ == "__main__":
    unittest.main()
