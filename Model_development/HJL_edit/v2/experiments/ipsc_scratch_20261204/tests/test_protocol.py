"""The pre-training iPSC contract rejects source and split substitutions."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import ipsc_protocol as protocol


class ProtocolTests(unittest.TestCase):
    def fixture(self,root):
        for directory in ('data','assets','reports'):(root/directory).mkdir()
        for directory in ('data','assets'):
            (root/directory/'preparation_manifest.json').write_text('{"complete":true}')
        (root/'data/preparation_manifest.json').write_text(json.dumps({'complete':True,
            'source':{'path':'/external/ipsc-only-source.h5ad'},'shape':[100,3],
            'no_brain_RNA_or_learned_model_used':True,'train_only_feature_selection':True}))
        (root/'data/expression.npz').write_bytes(b'RNA cache placeholder; protocol hashes, loader validates numeric contents')
        genes=['ENSG00000000001','ENSG00000000002','ENSG00000000003']
        (root/'data/genes.json').write_text(json.dumps(genes))
        (root/'data/names.json').write_text('{}')
        np.savez(root/'assets/knowledge.npz',genes=np.asarray(genes),disease_labels=np.asarray(['SCZ']),
            gene_text=np.ones((3,256),np.float32),disease_text=np.ones((1,256),np.float32))
        fold=np.r_[np.repeat(2,69),np.repeat(1,21),np.repeat(0,10)]
        metadata={'fold':fold,'donor':np.arange(100),'split_group':np.arange(100)}
        np.savez(root/'data/metadata.npz',**metadata)
        settings={'data_manifest':'data/preparation_manifest.json','knowledge_manifest':'assets/preparation_manifest.json',
            'knowledge':'assets/knowledge.npz','n_genes':3,'source_expected_cells':100,
            'source_h5ad':'/external/ipsc-only-source.h5ad',
            'experiment':'fixture','reuse_brain_RNA':False,'reuse_trained_HJL_weights':False,
            'test_policy':'validation selection first','checkpoint_selection':'validation AUROC','output':'results'}
        return settings,metadata

    def test_expected_donor_split_and_sources_are_hash_bound(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);settings,_=self.fixture(root)
            with patch.object(protocol,'ROOT',root):
                bound=protocol._ready_inputs(settings)
            self.assertEqual(bound[str(root/'data/expression.npz')],protocol.sha(root/'data/expression.npz'))
            self.assertIn(str(root/'assets/knowledge.npz'),bound)

    def test_coculture_component_cannot_cross_splits_even_with_distinct_donors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);settings,metadata=self.fixture(root)
            metadata['split_group'][69]=metadata['split_group'][0]
            np.savez(root/'data/metadata.npz',**metadata)
            with patch.object(protocol,'ROOT',root):
                with self.assertRaisesRegex(ValueError,'split_group|component|co-culture'):
                    protocol._ready_inputs(settings)

    def test_selected_gene_order_and_true_scz_node_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);settings,_=self.fixture(root)
            genes=json.loads((root/'data/genes.json').read_text())
            with patch.object(protocol,'ROOT',root):
                np.savez(root/'assets/knowledge.npz',genes=np.asarray(genes[::-1]),disease_labels=np.asarray(['SCZ']),
                    gene_text=np.ones((3,256),np.float32),disease_text=np.ones((1,256),np.float32))
                with self.assertRaisesRegex(ValueError,'gene orders differ'):protocol._ready_inputs(settings)
                np.savez(root/'assets/knowledge.npz',genes=np.asarray(genes),disease_labels=np.asarray(['ASD']),
                    gene_text=np.ones((3,256),np.float32),disease_text=np.ones((1,256),np.float32))
                with self.assertRaisesRegex(ValueError,'SCZ'):protocol._ready_inputs(settings)

    def test_brain_rna_or_trained_hjl_flags_reject_before_preparation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);settings,_=self.fixture(root);config=root/'config.json'
            for key in ('reuse_brain_RNA','reuse_trained_HJL_weights'):
                config.write_text(json.dumps({**settings,key:True}))
                with patch.object(protocol,'ROOT',root),patch.object(protocol,'CONFIG',config),patch.object(protocol,'PLAN',root/'reports/scientific_plan.json'):
                    with self.assertRaisesRegex(ValueError,'iPSC-only fresh training'):protocol.freeze_plan()


if __name__=='__main__':unittest.main()
