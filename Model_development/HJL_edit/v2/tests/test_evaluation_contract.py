"""Selection, test lock and frozen-plan guards for the v2 comparison."""
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import evaluation as ev
from analysis import scientific_plan as sp


class SelectionContractTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.root=Path(self.temp.name)
        self.report=self.root/'report';self.report.mkdir()
        self.results=self.root/'results';self.results.mkdir()
        self.protocol={'identity_sha256':'protocol-A','checkpoints':{'v2':[]}}
        self.rows=[]
        for epoch in range(1,9):
            directory=self.results/'v2'/f'epoch_{epoch:02d}';directory.mkdir(parents=True)
            checkpoint=self.root/f'epoch_{epoch:02d}.pt';checkpoint.write_bytes(f'model{epoch}'.encode())
            artifact=directory/'validation_donor_scores.tsv';artifact.write_text(f'epoch{epoch}')
            metrics=directory/'validation_metrics.json'
            row={'arm':'v2','epoch':epoch,'validation_macro_AUROC':.7 if epoch in (2,3) else .6,
                'validation_macro_AP':.99 if epoch==3 else .5,'validation_all_cell_types_valid':True,
                'checkpoint_path':str(checkpoint),'checkpoint_sha256':ev.sha(checkpoint),'metrics_path':str(metrics),'completed_KST':'2026-12-04T01:00:00+09:00'}
            ev.write(metrics,{'epoch_record':row,'protocol_identity_sha256':'protocol-A','validation':{'split':'validation'},
                'artifact_sha256':{'validation_donor_scores.tsv':ev.sha(artifact)}})
            self.rows.append(row)
            self.protocol['checkpoints']['v2'].append({'epoch':epoch,'path':str(checkpoint),'sha256':ev.sha(checkpoint)})
        (self.report/'epoch_records.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in self.rows))

    def tearDown(self):self.temp.cleanup()

    def freeze(self):
        with patch.object(ev,'arm_paths',return_value=(self.root,self.root)):
            return ev.freeze_selection(self.report,self.results,self.protocol,lambda *args,**facts:None)

    def test_validation_selection_earliest_tie_ignores_higher_AP(self):
        selection=self.freeze()
        self.assertEqual(selection['selected_epoch'],2)
        self.assertEqual(ev.sha(self.results/'best_diagnosis.pt'),self.rows[1]['checkpoint_sha256'])
        self.assertFalse(selection['test_used_for_checkpoint_selection'])
        self.assertEqual(self.freeze(),selection)

    def test_selection_requires_all8_completed_epochs(self):
        (self.report/'epoch_records.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in self.rows[:-1]))
        with self.assertRaisesRegex(ValueError,'exactly one'):
            self.freeze()

    def test_changed_completed_validation_data_cannot_select(self):
        (self.results/'v2/epoch_04/validation_donor_scores.tsv').write_text('changed')
        with self.assertRaisesRegex(ValueError,'artifact changed'):
            self.freeze()

    def test_test_cannot_load_labels_before_selection(self):
        with patch.object(ev,'load_inputs',side_effect=AssertionError('Test labels were accessed')):
            with self.assertRaisesRegex(ValueError,'previously frozen'):
                ev.evaluate_test(self.report,self.results,self.protocol,lambda *args,**facts:None)

    def test_frozen_selected_copy_cannot_change(self):
        self.freeze();(self.results/'best_diagnosis.pt').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'content changed'):
            self.freeze()


class RNASelectionTests(unittest.TestCase):
    def test_RNA_best_uses_actual_minimum_epoch_and_requires_exact_state(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);candidates=[]
            for epoch,mse in [(1,.1),(2,.2)]:
                path=root/f'epoch_{epoch:02d}.pt'
                obj={'epoch':epoch,'step':epoch*100,'identity_sha256':'training','model':{'w':torch.tensor([float(epoch)])}}
                torch.save(obj,path)
                candidates.append({'epoch':epoch,'step':epoch*100,'path':str(path),'sha256':ev.sha(path),
                    'training_identity_sha256':'training','validation_reconstruction_MSE':mse})
            source=torch.load(candidates[0]['path'],weights_only=False)
            torch.save(source,root/'best.pt')
            with patch.object(ev,'arm_paths',return_value=(root,root)):
                self.assertEqual(ev.rna_selected_record(candidates)['epoch'],1)
                source['model']['w']+=1;torch.save(source,root/'best.pt')
                with self.assertRaisesRegex(ValueError,'model differs'):
                    ev.rna_selected_record(candidates)


class ScientificPlanTests(unittest.TestCase):
    def test_pretrain_plan_rejects_source_change_and_protects_baseline(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);report=root/'report';config=root/'config.json';cache=root/'cache';cache.mkdir()
            (root/'knowledge.npz').write_bytes(b'knowledge');(cache/'manifest.json').write_text('{}')
            config.write_text(json.dumps({'knowledge':'knowledge.npz','data_cache':str(cache),'output':'results/run','dg_norm_floor':.1}))
            baseline=root/'baseline';baseline.write_bytes(b'baseline')
            bundle={'baseline_backend':{},'file_sha256':{str(baseline):sp.sha(baseline)},'metrics':[]}
            with patch.object(sp,'ROOT',root),patch.object(sp,'REPORT',report),patch.object(sp,'CONFIG',config),patch.object(sp,'baseline_bundle',return_value=bundle),patch.object(sp,'source_manifest',return_value={'code':'A'}):
                plan=sp.freeze_scientific_plan()
                self.assertEqual(sp.verify_scientific_plan(),plan)
                with patch.object(sp,'source_manifest',return_value={'code':'B'}):
                    with self.assertRaisesRegex(ValueError,'source/config changed'):sp.verify_scientific_plan()
                baseline.write_bytes(b'mutated')
                with self.assertRaisesRegex(ValueError,'baseline artifact changed'):sp.verify_scientific_plan()

    def test_plan_cannot_be_first_frozen_after_training_starts(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);config=root/'config.json';cache=root/'cache';cache.mkdir()
            (root/'knowledge').write_bytes(b'k');(cache/'manifest.json').write_text('{}')
            config.write_text(json.dumps({'knowledge':'knowledge','data_cache':str(cache),'output':'results/run','dg_norm_floor':.1}))
            output=root/'results/run';output.mkdir(parents=True);(output/'protocol.json').write_text('{}')
            with patch.object(sp,'ROOT',root),patch.object(sp,'REPORT',root/'report'),patch.object(sp,'CONFIG',config),patch.object(sp,'baseline_bundle',return_value={'baseline_backend':{},'file_sha256':{},'metrics':[]}),patch.object(sp,'source_manifest',return_value={}):
                with self.assertRaisesRegex(ValueError,'before full training'):sp.freeze_scientific_plan()


if __name__=='__main__':unittest.main()
