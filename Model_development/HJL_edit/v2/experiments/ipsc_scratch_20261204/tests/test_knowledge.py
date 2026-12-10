"""External-source parsing, exact alignment and HJL v2 graph compatibility."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT.parents[1]/'src'))
from ipsc_knowledge import (RELATIONS, assemble, collectri_tf, gene_descriptions,
                            map_ppi, parse_map_weight, scz_associations, write_tsv)
from hjl_v2.graph_objective import MAPGraphContrastiveLoss


class KnowledgeTests(unittest.TestCase):
    def test_pinned_map_parser_preserves_confidence_and_rejects_unrecognized(self):
        self.assertEqual(parse_map_weight('directly interacts with (with confidence: 0.925)'),.925)
        self.assertEqual(parse_map_weight('encodes a protein that engages with high confidence (0.563) in a protein–protein interaction with the protein encoded by'),.563)
        for bad in ['activates transcription of','directly interacts with (with confidence: nan)','directly interacts with (with confidence: -1)']:
            with self.assertRaises(ValueError):parse_map_weight(bad)

    def test_ppi_induced_from_all_source_rows_with_max_duplicate_score(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'ppi.csv'
            with path.open('w',newline='') as h:
                writer=csv.writer(h);writer.writerow(['Gene stable ID 1','Gene stable ID 2','relation'])
                for a,b,w in [('g1','g2',.4),('g2','g1',.8),('g1','g1',1),('g2','g3',0),('outside','g3',1)]:
                    writer.writerow([a,b,f'directly interacts with (with confidence: {w})'])
            pairs,counts=map_ppi(['g3','g1','g2'],path)
            self.assertEqual(pairs,{(1,2):.8})
            self.assertEqual(counts['raw_source_rows'],5)
            self.assertEqual(counts['self_records_omitted'],1)
            self.assertEqual(counts['zero_confidence_omitted'],1)

    def test_tf_exact_symbols_and_conflicting_signs(self):
        selected=[{'source_symbol':s} for s in ['A','B','C','D']]
        fields=['source_genesymbol','target_genesymbol','is_stimulation','is_inhibition','sources','is_directed']
        rows=[dict(zip(fields,row)) for row in [('A','B','True','False','CollecTRI','True'),('A','B','False','True','CollecTRI','True'),('B','C','False','True','CollecTRI','True'),('C','D','True','False','CollecTRI2','True'),('D','A','True','False','CollecTRI','False'),('COMPLEX:A-B','C','True','False','CollecTRI','True')]]
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'tf.tsv';write_tsv(path,fields,rows)
            result,counts=collectri_tf(selected,path)
        self.assertEqual(result,[(0,1,5,1.),(1,2,3,1.)])
        self.assertEqual(counts['retained_source_rows'],3)

    def test_scz_uses_own_ontology_and_whitelisted_real_edges(self):
        with tempfile.TemporaryDirectory() as temporary:
            assets=Path(temporary)
            write_tsv(assets/'disease_nodes.tsv',['class_label','disease_id','description'],[{'class_label':'SCZ','disease_id':'MONDO_0005090','description':'External schizophrenia text.'}])
            rows=[{'class_label':'SCZ','disease_id':'MONDO_0005090','gene_id':'g1','weight':'.3','datasource_scores':'[{"id":"eva","score":0.3}]'}, {'class_label':'ASD','disease_id':'MONDO_0005258','gene_id':'g2','weight':'1','datasource_scores':'[{"id":"eva","score":1}]'}]
            write_tsv(assets/'disease_gene_edges.tsv',list(rows[0]),rows)
            (assets/'manifest.json').write_text(json.dumps({'allowed_datasources':{'eva':'genetic'}}))
            node,retained,counts=scz_associations(['g2','g1','g3'],assets)
            self.assertEqual(node['class_label'],'SCZ');self.assertEqual(retained[0]['gene_index'],1)
            self.assertEqual(counts['external_SCZ_associations'],1)
            rows[0]['datasource_scores']='[{"id":"expression_atlas","score":0.3}]'
            write_tsv(assets/'disease_gene_edges.tsv',list(rows[0]),rows)
            with self.assertRaisesRegex(ValueError,'non-whitelisted'):scz_associations(['g2','g1','g3'],assets)

    def test_description_availability_uses_new_external_text_not_identifier_only(self):
        selected=[{'gene_id':'g0','source_symbol':'A'},{'gene_id':'g1','source_symbol':'B'},{'gene_id':'g2','source_symbol':'C'}]
        rows=gene_descriptions(selected,{'A':'Gene Symbol A','B':'Gene Symbol B A protein transports ions.'},lambda x:(x,0))
        self.assertEqual([r['description_available'] for r in rows],[False,True,False])
        self.assertEqual(rows[1]['gene_id'],'g1')

    def test_assembled_scz_only_graph_matches_hjl_v2_target_contract(self):
        rng=np.random.default_rng(4)
        genes=['g3','g1','g2','g4']
        gene_text=rng.normal(size=(4,256)).astype(np.float32)
        have=np.array([True,False,True,True])
        gene_text[~have]=0
        disease=rng.normal(size=(1,256)).astype(np.float32)
        relations=rng.normal(size=(9,256)).astype(np.float32)
        scz=[{'gene_index':0,'weight':'.2'},{'gene_index':2,'weight':'.8'}]
        arrays=assemble(genes,gene_text,have,disease,relations,{(0,1):.5},[(1,2,1,1.)],scz)
        self.assertEqual(arrays['disease_labels'].tolist(),['SCZ'])
        self.assertEqual(arrays['genes'].tolist(),genes)
        self.assertEqual(arrays['dg_gene'].tolist(),[0,2])
        module=MAPGraphContrastiveLoss({**{k:arrays[k] for k in ['src','dst','etype','weight']},'n_rel':9},arrays['rel_text'],4,1,d=8)
        self.assertEqual(module.dg_positive_counts.tolist(),[2])
        torch.testing.assert_close(module.dg_targets,torch.tensor([[.5,0,.5,0]]))
        values=torch.randn(5,8,requires_grad=True);output=module(values,generator=torch.Generator().manual_seed(1))
        output['loss'].backward()
        self.assertTrue(torch.isfinite(values.grad).all())
        self.assertEqual(arrays['node_text'].shape,(5,256))


if __name__=='__main__':unittest.main()
