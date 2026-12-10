"""Evaluation checks target leakage, donor weighting and threshold behaviour."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd


MODULE = Path(__file__).resolve().parents[1] / "src/duan_v3/evaluation.py"
SPEC = importlib.util.spec_from_file_location("duan_v3_evaluation_tests", MODULE)
E = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(E)


def metadata():
    rows = []
    for split in ("train", "val", "test"):
        for label in (0, 1):
            for replicate in range(2):
                donor = f"{split}_{label}_{replicate}"
                for time in ("0h", "1h", "6h"):
                    for kind in ("GABA", "NEFM+ glut", "NEFM- glut"):
                        for cell in range(2):
                            rows.append({"master_row": len(rows), "cell_id": f"cell_{len(rows)}", "donor_id": donor,
                                "class_index": label, "diagnosis": ["Control", "SCZ"][label], "condition": time,
                                "cell_type": kind, "model_split": split, "heldout_split": split,
                                "split_group_id": donor, "pool_id": donor, "batch": "018" if label == 0 else "025",
                                "diagnosis_eligible": True})
    return pd.DataFrame(rows)


class EvaluationTests(unittest.TestCase):
    def test_auroc_does_not_hide_zero_control_recall(self):
        y = [0, 0, 1, 1]
        p = np.array([[.4, .6], [.3, .7], [.2, .8], [.1, .9]])
        metrics = E.classification_metrics(y, p)
        self.assertEqual(metrics["AUROC"], 1.)
        self.assertEqual(metrics["control_recall"], 0.)
        self.assertEqual(metrics["balanced_accuracy"], .5)
        self.assertLess(metrics["macro_F1"], .5)

    def test_probabilities_require_normalized_finite_values(self):
        for bad in [np.array([[.8, .8], [.4, .6]]), np.array([[np.nan, .2], [.4, .6]])]:
            with self.assertRaises(ValueError):
                E.classification_metrics([0, 1], bad)

    def test_panel_sampling_balances_donors_instead_of_cell_abundance(self):
        m = pd.DataFrame({"donor_id": ["large"] * 1000 + ["small"] * 20,
                          "cell_type": ["GABA"] * 1020})
        panel = E.balanced_indices(m, np.arange(len(m)), 40, 42)
        self.assertEqual(m.iloc[panel].donor_id.value_counts().to_dict(), {"large": 20, "small": 20})
        np.testing.assert_array_equal(panel, E.balanced_indices(m, np.arange(len(m)), 40, 42))

    def test_query_reference_exclude_donor_and_coculture_overlap(self):
        m = metadata()
        q, r = E.knn_panels(m, query_cap=30, reference_cap=50, seed=10)
        self.assertFalse(set(m.iloc[q].donor_id) & set(m.iloc[r].donor_id))
        self.assertFalse(set(m.iloc[q].split_group_id) & set(m.iloc[r].split_group_id))
        bad = m.copy()
        bad.loc[bad.model_split.eq("test"), "split_group_id"] = "train_0_0"
        with self.assertRaisesRegex(ValueError, "split_group_id"):
            E.knn_panels(bad, 30, 50, 10)
        bad = m.copy()
        bad.loc[bad.donor_id.eq("test_0_0"), "donor_id"] = "train_0_0"
        with self.assertRaisesRegex(ValueError, "donor_id"):
            E.knn_panels(bad, 30, 50, 10)

    def test_knn_macro_weighting_differs_from_cell_weighted_score(self):
        m = pd.DataFrame({"donor_id": ["large"]*90+["B"]*10+["small"]*10+["refA","refB"],
                          "cell_type": ["A"]*90+["B"]*10+["A"]*10+["A","B"]})
        m["split_group_id"] = m.donor_id
        z = np.array([[1.,0.]]*100+[[0.,1.]]*10+[[1.,0.],[0.,1.]],dtype=np.float32)
        result, cells = E.knn_purity(z,m,np.arange(110),np.array([110,111]),k=1)
        self.assertAlmostEqual(result["purity"], .25)
        self.assertAlmostEqual(cells.purity.mean(), 90/110)
        self.assertEqual(result["n_query_types"], 2)

    def test_batch_reference_never_fits_validation_or_test_labels(self):
        m = E.normalize_metadata(metadata())
        report, predictions = E.batch_reference(m)
        changed = m.copy()
        changed.loc[changed.model_split.ne("train"),"class_index"] = 1 - changed.loc[changed.model_split.ne("train"),"class_index"]
        other, other_predictions = E.batch_reference(changed)
        np.testing.assert_array_equal(predictions[["prob_Control","prob_SCZ"]].to_numpy(), other_predictions[["prob_Control","prob_SCZ"]].to_numpy())
        self.assertEqual(report["fit_split"], "train")
        self.assertEqual(other["training_batch_vocabulary"], ["018","025"])

    def test_single_diagnosis_batch_auroc_is_undefined_not_zero(self):
        m = E.normalize_metadata(metadata())
        donors = m.loc[m.model_split.eq("test"),["donor_id","class_index"]].drop_duplicates()
        donors["prob_SCZ"] = np.where(donors.class_index.eq(1),.8,.2)
        donors["prob_Control"] = 1-donors.prob_SCZ
        table = E.per_batch_metrics(donors,m)
        self.assertEqual(set(table.batch), {"018","025"})
        self.assertTrue(table.AUROC.isna().all())

    def test_progress_does_not_forward_reserved_completion_field(self):
        messages = []
        E._progress(messages.append,"figures",complete=True,cells=10)
        self.assertEqual(messages,[{"stage":"figures","cells":10}])

    def test_render_completed_synthetic_exports_and_figures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            m = E.normalize_metadata(metadata())
            m.to_csv(root/"metadata.tsv.gz",sep="\t",index=False)
            rng = np.random.default_rng(5)
            z = np.zeros((len(m),128),dtype=np.float32)
            for i,kind in enumerate(sorted(m.cell_type.unique())):
                z[m.cell_type.eq(kind),i] = 1.
            z += rng.normal(0,.001,z.shape).astype(np.float32)
            seeds = [20261203,20261204,20261205]
            for seed in seeds:
                folder=root/"results"/f"seed_{seed}"
                folder.mkdir(parents=True)
                np.save(folder/"cell_embeddings.npy",z)
                splits={}
                for split in ("train","val","test"):
                    d=m.loc[m.model_split.eq(split),["donor_id","class_index","split_group_id","model_split"]].drop_duplicates().copy()
                    d["prob_SCZ"] = np.where(d.class_index.eq(1),.8,.2)
                    d["prob_Control"] = 1-d.prob_SCZ
                    d.to_csv(folder/f"{split}_donor_predictions.tsv",sep="\t",index=False)
                    times=pd.concat([d.assign(condition=t) for t in E.TIMES],ignore_index=True)
                    times.to_csv(folder/f"{split}_donor_time_predictions.tsv",sep="\t",index=False)
                    splits[split]={**E.classification_metrics(d.class_index,d[["prob_Control","prob_SCZ"]]),
                        "independent_components":4,"cluster_bootstrap":{"available":False,"reason":"synthetic"}}
                pd.DataFrame({"update":[1,2],"loss":[1.,.5]}).to_csv(folder/"training.tsv",sep="\t",index=False)
                (folder/"validation_history.json").write_text(json.dumps([{"update":2,"macro_class_CE":.3}]))
                record={"complete":True,"model_name":"v3","test_used_for_selection":False,
                        "E1_frozen":True,"E1_retrained":False,"updates_completed":2,"best_selected_update":2,"splits":splits,
                        "artifacts":{p.name:{"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in folder.iterdir()}}
                (folder/"run_manifest.json").write_text(json.dumps(record))
            config={"seeds":seeds,"primary_seed":seeds[0],"max_updates":2,"make_umap":False,
                "source_expected_cells":len(m),"knn_query_max_cells":30,"knn_reference_max_cells":50,"knn_k":3}
            output=root/"reports"
            result=E.render(config,{"metadata_path":str(root/"metadata.tsv.gz")},root/"results",output)
            self.assertTrue(result["complete"])
            self.assertEqual(result["n_input_cells"],len(m))
            self.assertEqual(result["test_donors"],4)
            self.assertEqual(len(result["figures"]),5)
            self.assertEqual(pd.read_csv(output/"tables/knn_metrics.tsv",sep="\t").purity.tolist(),[1.,1.,1.])
            self.assertTrue((output/"report.md").exists())
            for name in result["figures"].values():
                self.assertTrue((output/name).exists())
            # Artifacts are committed once; a changed donor prediction fails readback.
            path=root/"results"/f"seed_{seeds[0]}"/"test_donor_predictions.tsv"
            path.write_text(path.read_text()+"\n")
            with self.assertRaisesRegex(ValueError,"Changed committed artifact"):
                E.render(config,{"metadata_path":str(root/"metadata.tsv.gz")},root/"results",output)


if __name__ == "__main__":
    unittest.main()
