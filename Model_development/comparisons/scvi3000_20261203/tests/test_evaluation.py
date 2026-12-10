"""Scientific evaluation contracts for a five-version corrected-RNA study."""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parents[2]
sys.path.insert(0,str(ROOT/"src"))
from scvi3000_comparison import evaluation as ev


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture(root):
    root=Path(root);(root/"prepared").mkdir(parents=True)
    rows=[]
    for donor in range(9):
        for dataset in ("sourceA","sourceB"):
            for kind in range(3):
                for cell in range(2):
                    rows.append(dict(cell_id=f"c{len(rows)}",donor_id=f"D{donor}",
                        model_split=("train","val","test")[donor//3],class_index=donor%3,
                        broad_cell_type=f"type{kind}",coarse_region="PFC",dataset=dataset))
    metadata=pd.DataFrame(rows);metadata.to_csv(root/"prepared/metadata.tsv",sep="\t",index=False)
    pd.DataFrame({"gene_id":[f"g{i}" for i in range(3000)]}).to_csv(root/"prepared/genes.tsv",sep="\t",index=False)
    config=dict(project_root=str(PROJECT),versions=list(ev.VERSIONS),seeds=list(ev.SEEDS),primary_seed=ev.SEEDS[0],
        expected_cells=len(metadata),expected_donors=9,expected_split_donors={"train":3,"val":3,"test":3},
        E2_updates=2580,n_genes=3000,make_umap=False,bootstrap_replicates=31,knn_k=3,
        knn_query_cap=30,knn_reference_cap=30,umap_max_cells=24)
    ev.save_json(root/"config.json",config)
    runs=[];rng=np.random.default_rng(0)
    for version in ev.VERSIONS:
        for seed in ev.SEEDS:
            p=root/"results"/version/f"seed_{seed}";p.mkdir(parents=True)
            z=rng.normal(0,.05,(len(metadata),128)).astype(np.float32)
            for i,kind in enumerate(metadata.broad_cell_type):z[i,int(kind[-1])]+=1
            np.save(p/"cell_embeddings.npy",z)
            for split in ("val","test"):
                selected=metadata.loc[metadata.model_split.eq(split)]
                donor_rows=[];source_rows=[];group_rows=[]
                for donor,part in selected.groupby("donor_id"):
                    label=int(part.class_index.iloc[0]);prob=np.full(3,.1);prob[label]=.8
                    donor_rows.append(dict(donor_id=donor,class_index=label,**dict(zip([f"probability_{i}" for i in range(3)],prob))))
                    for dataset in sorted(part.dataset.unique()):
                        source_rows.append(dict(donor_id=donor,dataset=dataset,class_index=label,**dict(zip([f"probability_{i}" for i in range(3)],prob))))
                    for kind in sorted(part.broad_cell_type.unique()):
                        group_rows.append(dict(donor_id=donor,class_index=label,broad_cell_type=kind,coarse_region="PFC",**dict(zip([f"probability_{i}" for i in range(3)],prob))))
                for name,values in [("donor",donor_rows),("dataset_donor",source_rows),("group",group_rows)]:
                    pd.DataFrame(values).to_csv(p/f"{split}_{name}_predictions.tsv",sep="\t",index=False)
            pd.DataFrame({"update":[1,2580],"loss":[1.,.3]}).to_csv(p/"training.tsv",sep="\t",index=False)
            ev.save_json(p/"validation_history.json",[{"update":258,"macro_donor_class_ce":.3},{"update":2580,"macro_donor_class_ce":.5}])
            (p/"best_model.pt").write_bytes(b"fixture checkpoint")
            (p/"last_state.pt").write_bytes(b"fixture optimizer")
            files={str(f.name):{"sha256":digest(f)} for f in p.iterdir() if f.is_file()}
            rec=dict(complete=True,version=version,seed=seed,updates_completed=2580,test_used_for_selection=False,
                prior_frozen=True,use_sysvi=False,readout_dim=384 if version=="v2" else 128,
                output_files=files,best_update=258,trainable_parameters=1000,elapsed_seconds=1.)
            ev.save_json(p/"evaluation.json",rec);ev.save_json(p/"run_manifest.json",rec)
            runs.append(dict(version=version,seed=seed,path=str(p)))
    ev.save_json(root/"results/training_runs.json",dict(complete=True,runs=runs))
    return config,metadata


class EvaluationTests(unittest.TestCase):
    def test_final_progress_record_uses_real_workflow_without_reserved_key_collision(self):
        from scvi3000_comparison.workflow import Progress
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            progress = Progress(root)
            progress.completed = 15
            with patch("builtins.print"):
                ev._progress(progress, "scvi3000_report_complete", complete=True,
                    stage="stale_detail_stage", runs_completed=15, report="report.md")
            record = ev.read_json(root / "reports/status.json")
            self.assertEqual(record["stage"], "scvi3000_report_complete")
            self.assertFalse(record["complete"])
            self.assertEqual(record["completed_runs"], 15)
            self.assertEqual(record["runs_completed"], 15)
            with patch("builtins.print"):
                ev._progress(progress, "complete", complete=False, stage="stale")
            record = ev.read_json(root / "reports/status.json")
            self.assertEqual(record["stage"], "complete")
            self.assertTrue(record["complete"])

    def test_metadata_and_prediction_aliases_preserve_independent_donor(self):
        with tempfile.TemporaryDirectory() as tmp:
            config,metadata=fixture(tmp)
            normalized=ev.normalize_metadata(metadata)
            self.assertEqual(normalized.donor_id.nunique(),9)
            frame=ev.prediction_frame(Path(tmp)/"results/v0/seed_20261203/test_dataset_donor_predictions.tsv",source=True)
            self.assertEqual(len(frame),6)
            self.assertEqual(frame.donor_id.nunique(),3)
            ev._check_units(frame,normalized,"test",source=True)
            frame.loc[0,"diagnosis"]=2 if frame.loc[0,"diagnosis"]!=2 else 0
            with self.assertRaisesRegex(ValueError,"IDs, source IDs or diagnoses"):
                ev._check_units(frame,normalized,"test",source=True)

    def test_ranking_uses_validation_instead_of_test(self):
        rows=[]
        for split in ("val","test"):
            for i,version in enumerate(ev.VERSIONS):
                for seed in ev.SEEDS:
                    score=.9-.1*i if split=="val" else .5+.1*i
                    rows.append(dict(version=version,seed=seed,split=split,n_donors=19,**{name:score for name in ev.METRICS}))
        summary,ranking=ev.seed_summary(pd.DataFrame(rows))
        self.assertEqual(ranking.version.iloc[0],"v0")
        self.assertEqual(summary.loc[summary.split.eq("test")].sort_values(ev.PRIMARY+"_mean").version.iloc[-1],"v4")

    def test_rejects_incomplete_hash_budget_and_extra_sysvi(self):
        with tempfile.TemporaryDirectory() as tmp:
            config,_=fixture(tmp);root=Path(tmp)
            ev.load_runs(root,config)
            p=root/"results/v2/seed_20261203/run_manifest.json"
            original=ev.read_json(p)
            for change in ({"updates_completed":2579},{"use_sysvi":True},{"readout_dim":414},{"prior_frozen":False}):
                ev.save_json(p,{**original,**change})
                with self.assertRaises(ValueError):ev.load_runs(root,config)
            ev.save_json(p,original)
            (root/"results/v0/seed_20261203/best_model.pt").write_bytes(b"changed checkpoint")
            with self.assertRaisesRegex(ValueError,"artifact changed"):
                ev.load_runs(root,config)

    def test_fifteen_run_report_is_read_only_and_validates_figures_links(self):
        from scvi3000_comparison.workflow import Progress
        with tempfile.TemporaryDirectory() as tmp:
            config,_=fixture(tmp);root=Path(tmp)
            checkpoints={p:digest(p) for p in root.glob("results/*/seed_*/best_model.pt")}
            progress = Progress(root)
            progress.completed = 15
            with patch("builtins.print"):
                result=ev.evaluate(root,config,progress=progress)
            self.assertTrue(result["complete"])
            self.assertEqual(result["runs_completed"],15)
            self.assertEqual(result["report_links_broken"],[])
            manifest=ev.read_json(root/"reports/report_manifest.json")
            self.assertFalse(manifest["evaluation_launched_training"])
            self.assertFalse(manifest["prior_retrained"])
            self.assertEqual(result["validation_point_top_version"],"v0")
            for p,want in checkpoints.items():self.assertEqual(digest(p),want)
            for name,want in manifest["output_sha256"].items():self.assertEqual(digest(root/"reports"/name),want)
            knn=pd.read_csv(root/"reports/tables/knn_metrics.tsv",sep="\t")
            self.assertEqual(len(knn),15)
            self.assertEqual(knn.query_panel_sha256.nunique(),1)
            self.assertEqual(knn.reference_panel_sha256.nunique(),1)
            self.assertTrue(np.isfinite(knn.purity).all())
            self.assertTrue((root/"reports/figures/pipeline.png").is_file())

    def test_exact_donor_probabilities_are_not_replaced_with_cell_average(self):
        with tempfile.TemporaryDirectory() as tmp:
            config,_=fixture(tmp);root=Path(tmp)
            donors=ev.prediction_frame(root/"results/v0/seed_20261203/test_donor_predictions.tsv")
            folder=root/"results/v0/seed_20261203"
            p=folder/"test_group_predictions.tsv"
            frame=pd.read_csv(p,sep="\t");frame.loc[0,"probability_0"]+=.1
            frame.to_csv(p,sep="\t",index=False)
            with self.assertRaisesRegex(ValueError,"equal group-probability"):
                ev._check_group_means(folder,"test",donors,{})


if __name__=="__main__":unittest.main()
