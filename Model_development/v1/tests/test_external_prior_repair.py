"""Prove tied API pages cannot silently omit canonical disease-gene priors."""
import importlib.util
import json
from pathlib import Path
import re
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('external_prior_assets', ROOT / 'scripts/prepare_disease_assets.py')
assets = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = assets
spec.loader.exec_module(assets)

A, B, C, OUTSIDE = [f'ENSG{i:011d}' for i in (1, 2, 3, 99)]
NODE = {'class_index': 1, 'class_label': 'ASD', 'disease_id': 'fixture_disease',
        'mapping_status': 'synthetic_fixture'}


def row(gene, datasource='clingen', score=.8):
    return {'target': {'id': gene, 'approvedSymbol': gene},
            'datasourceScores': [{'id': datasource, 'score': score},
                                 {'id': 'europepmc', 'score': 1.}],
            'datatypeScores': []}


class TiedPages:
    def __init__(self, *, wrong_partition=False, second_source='gene_burden'):
        self.requests = []
        self.wrong_partition = wrong_partition
        self.second_source = second_source

    def query(self, label, query):
        self.requests.append((label, query))
        if 'Bs:' not in query:
            result = {'count': 2, 'rows': [row(A), row(A)]}
        else:
            ids = json.loads(re.search(r'Bs:(\[[^\]]*\])', query).group(1))
            assert ids == [B, C]  # A was observed; only unseen exact Ensembl IDs remain.
            result = {'count': 1, 'rows': [row(OUTSIDE if self.wrong_partition else B,
                datasource=self.second_source, score=.6)]}
        return {'disease': {'associatedTargets': result}}, f'raw/{label}.json'


def test_tied_page_hole_is_recovered_without_changing_source_policy():
    snapshot = TiedPages()
    edges, evidence, coverage = assets.collect_edges(snapshot, NODE, {A, B, C, 'SYMBOL::fixture'})
    assert {r['gene_id'] for r in edges} == {A, B}
    assert {r['datasource_id'] for r in evidence} == {'clingen', 'gene_burden'}
    assert {r['gene_id']: r['weight'] for r in edges} == {A: .8, B: .6}
    assert coverage['initial_duplicate_rows'] == 1
    assert coverage['repair_targets_recovered'] == 1
    assert coverage['canonical_gene_partition_complete'] is True
    assert coverage['global_targets_still_unobserved_outside_master'] == 0


def test_expression_only_recovered_target_is_not_added_to_genetic_prior():
    snapshot = TiedPages(second_source='expression_atlas')
    edges, evidence, coverage = assets.collect_edges(snapshot, NODE, {A, B, C})
    assert [r['gene_id'] for r in edges] == [A]
    assert [r['datasource_id'] for r in evidence] == ['clingen']
    assert coverage['canonical_gene_partition_complete'] is True


def test_server_must_honor_explicit_id_filter_before_claiming_completeness():
    with pytest.raises(ValueError, match='Bs filter'):
        assets.collect_edges(TiedPages(wrong_partition=True), NODE, {A, B, C})


def test_unmapped_disease_keeps_explicit_absence_instead_of_invented_gene_edges():
    node = {**NODE, 'disease_id': '', 'class_label': 'MS'}
    snapshot = TiedPages()
    edges, evidence, coverage = assets.collect_edges(snapshot, node, {A, B, C})
    assert edges == evidence == []
    assert snapshot.requests == []
    assert coverage['coverage_status'] == 'no_exact_ontology_mapping'
    assert coverage['canonical_gene_partition_complete'] is False
