"""Actual optimizer/checkpoint checks for the native v3 clinical adapter."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch


SOURCE = Path(__file__).resolve().parents[1] / "src/duan_v3/training.py"
SPEC = importlib.util.spec_from_file_location("duan_v3_training_test", SOURCE)
TRAINING = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TRAINING)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        rows = []
        for split in ["train", "val", "test"]:
            for label in [0, 1]:
                for number in [0, 1]:
                    donor = f"{split}_{label}_{number}"
                    for time in ["0h", "1h", "6h"]:
                        for kind in ["GABA", "NEFM_positive_Glut"]:
                            for cell in range(4):
                                rows.append(dict(master_row=len(rows), cell_id=f"cell_{len(rows)}",
                                    donor_id=donor, diagnosis="SCZ" if label else "Control",
                                    class_index=label, pool_id="pool_"+donor,
                                    split_group_id="component_"+donor, condition=time,
                                    cell_type=kind, model_split=split,
                                    sample_id=donor+"::"+time, donor_assignment_verified=True,
                                    sequencing_batch="018" if label else "029"))
        row = dict(rows[0])
        row.update(master_row=len(rows),cell_id="unidentified_export",cell_type="Unknown",model_split="readout_only")
        rows.append(row)
        self.metadata = pd.DataFrame(rows)
        rng = np.random.default_rng(817)
        self.readouts = rng.normal(size=(len(rows),128)).astype(np.float32)
        self.readouts[:,0] += self.metadata.class_index.to_numpy()*2
        np.save(self.root/"readouts.npy", self.readouts)
        self.metadata.to_csv(self.root/"metadata.tsv.gz",sep="\t",index=False)
        self.prepared = dict(synthetic=True, readouts_path=str(self.root/"readouts.npy"),
            metadata_path=str(self.root/"metadata.tsv.gz"),normalization="synthetic_test_only")
        self.assets = dict(genes=np.array([f"ENSG{i:011}" for i in range(7)]),
            H=rng.normal(size=(7,128)).astype(np.float32),
            P=rng.normal(size=(1,128)).astype(np.float32),disease_label="SCZ")
        self.config = dict(max_updates=4,validation_every=2,learning_rate=1e-4,
            contrastive_weight=.1,temperature=.1,cells_per_bag=3,
            classification_min_cells=3,contrastive_min_cells=3,donors_per_class=2,
            minimum_train_groups=3,minimum_validation_groups=1,
            minimum_test_groups=1,minimum_donors_per_class_per_split=2,
            bootstrap_replicates=10,export_chunk_rows=64)

    def fit(self, name="run", progress=None):
        return TRAINING.train_one(self.config,self.prepared,self.assets,self.root/name,
            seed=20261203,device="cpu",progress=progress,allow_cpu_for_tests=True)

    def test_real_updates_native_prototype_freeze_all_cells_and_reload(self):
        report=self.fit()
        self.assertTrue(report["native_prototype_classifier"])
        self.assertEqual(report["model_name"],"v3")
        self.assertEqual(report["updates_completed"],4)
        self.assertEqual(report["updates_with_valid_contrastive_anchors"],4)
        self.assertTrue(report["checkpoint_native_reload_verified"])
        self.assertFalse(report["E1_retrained"])
        self.assertFalse(report["use_sysvi"])
        model=TRAINING.load_checkpoint(self.root/"run/best_model.pt")
        self.assertEqual(model.__class__.__name__,"DiseasePriorClassifier")
        self.assertEqual(model.num_classes,2)
        self.assertTrue(torch.equal(model.prior.gene_embeddings,torch.from_numpy(self.assets["H"])))
        self.assertTrue(torch.equal(model.prior.disease_embeddings,torch.from_numpy(self.assets["P"])))
        self.assertTrue(torch.equal(model.diagnosis_decoder.disease_embeddings,torch.from_numpy(self.assets["P"])))
        self.assertFalse(torch.equal(model.diagnosis_decoder.prototype_projection.weight,torch.eye(128)))
        exported=np.load(self.root/"run/cell_embeddings.npy",allow_pickle=False)
        with torch.no_grad():
            direct=model.forward_readout_cells(torch.from_numpy(self.readouts))["cell_embedding"].numpy()
        np.testing.assert_allclose(exported,direct,atol=1e-6,rtol=1e-6)
        self.assertEqual(exported.shape,(len(self.metadata),128))
        state=torch.load(self.root/"run/last_state.pt",weights_only=False)
        self.assertEqual(state["update"],4)
        self.assertEqual(state["model_name"],"v3")
        self.assertTrue(all(int(v["step"])==4 for v in state["optimizer"]["state"].values()))
        self.assertEqual(report["standardization"]["fitted_donors"],4)
        self.assertEqual(report["standardization"]["fitted_cells"],96)
        self.assertEqual(report["splits"]["test"]["n"],4)
        self.assertIn("control_recall",report["splits"]["test"])
        self.assertEqual(set(report["splits"]["test"]["per_time"]),{"0h","1h","6h"})
        predictions=pd.read_csv(self.root/"run/test_donor_predictions.tsv",sep="\t")
        self.assertTrue({"prob_Control","prob_SCZ","split_group_id"}.issubset(predictions))

    def test_donor_times_cannot_cross_split(self):
        self.metadata.loc[0,"model_split"]="val"
        self.metadata.to_csv(self.root/"metadata.tsv.gz",sep="\t",index=False)
        with self.assertRaisesRegex(ValueError,"donor_id leakage"):
            self.fit()

    def test_unknown_author_type_cannot_enter_supervision(self):
        self.metadata.loc[0,"cell_type"]="Unknown"
        self.metadata.to_csv(self.root/"metadata.tsv.gz",sep="\t",index=False)
        with self.assertRaisesRegex(ValueError,"unknown cell types"):
            self.fit()

    def test_completed_cache_identity_rejects_changed_input(self):
        first=self.fit()
        second=self.fit()
        self.assertEqual(first["identity"],second["identity"])
        changed=self.readouts.copy(); changed[0,0]+=1
        np.save(self.root/"readouts.npy",changed)
        with self.assertRaisesRegex(ValueError,"identity differs"):
            self.fit()

    def test_interrupted_training_resumes_same_actual_updates(self):
        reference=self.fit("reference")
        def interrupt(record):
            if record.get("update")==2:
                raise RuntimeError("synthetic interruption")
        with self.assertRaisesRegex(RuntimeError,"synthetic interruption"):
            self.fit("interrupted",progress=interrupt)
        resumed=self.fit("interrupted")
        self.assertEqual(reference["CE_schedule_sha256"],resumed["CE_schedule_sha256"])
        self.assertEqual(reference["CL_type_donor_schedule_sha256"],resumed["CL_type_donor_schedule_sha256"])
        a=torch.load(self.root/"reference/last_state.pt",weights_only=False)
        b=torch.load(self.root/"interrupted/last_state.pt",weights_only=False)
        self.assertEqual(a["history"],b["history"])
        for key,value in a["state_dict"].items():
            self.assertTrue(torch.equal(value,b["state_dict"][key]),key)
        np.testing.assert_array_equal(np.load(self.root/"reference/cell_embeddings.npy"),np.load(self.root/"interrupted/cell_embeddings.npy"))

    def test_native_prior_rejects_zero_rows_or_multiple_diseases(self):
        bad=dict(self.assets); bad["H"]=self.assets["H"].copy(); bad["H"][0]=0
        with self.assertRaisesRegex(ValueError,"nonzero"):
            TRAINING.load_assets(bad)
        bad=dict(self.assets); bad["P"]=np.concatenate([self.assets["P"]]*2)
        with self.assertRaisesRegex(ValueError,"SCZ only"):
            TRAINING.load_assets(bad)


if __name__=="__main__":
    unittest.main()
