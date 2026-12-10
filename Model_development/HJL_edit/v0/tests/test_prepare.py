"""Small exact-ID cases that guard against graph/text row misalignment."""
import numpy as np
import pytest

from hjl_edit.prepare import assemble_knowledge


def fixtures():
    graph = dict(genes=np.array(['G1', 'G2', 'G3']), src=np.array([0]), dst=np.array([1]),
                 etype=np.array([0]), weight=np.array([0.9]), rel_names=np.array(['ppi']))
    text = dict(genes=np.array(['G3', 'G1']), emb=np.array([[3., 0.], [1., 0.]]),
                rel_names=np.array(['ppi']), rel_emb=np.array([[1., 0.]]))
    nodes = [dict(class_label='ASD', disease_id='D1'), dict(class_label='Dup15q', disease_id='D2')]
    edges = [dict(class_label='ASD', disease_id='D1', gene_id='G3', weight='0.8'),
             dict(class_label='ASD', disease_id='D1', gene_id='G3', weight='0.4'),
             dict(class_label='ASD', disease_id='D1', gene_id='OUTSIDE', weight='1'),
             dict(class_label='Dup15q', disease_id='D2', gene_id='G1', weight='0.7')]
    return graph, text, nodes, edges


def test_exact_alignment_typed_offsets_and_original_weights():
    graph, text, nodes, edges = fixtures()
    arrays, rows = assemble_knowledge(['G1', 'G2', 'G3'], graph, text, nodes, edges,
                                    np.eye(2), np.eye(2))
    np.testing.assert_array_equal(arrays['gene_text'], [[1., 0.], [0., 0.], [3., 0.]])
    np.testing.assert_array_equal(arrays['gene_has_text'], [True, False, True])
    np.testing.assert_array_equal(arrays['src'], [0, 3, 4, 2, 0])
    np.testing.assert_array_equal(arrays['dst'], [1, 2, 0, 3, 4])
    np.testing.assert_array_equal(arrays['etype'], [0, 1, 1, 2, 2])
    np.testing.assert_allclose(arrays['weight'], [.9, .8, .7, .8, .7])
    np.testing.assert_array_equal(arrays['dg_disease'], [0, 1])
    np.testing.assert_array_equal(arrays['dg_gene'], [2, 0])
    assert len(rows) == 2
    assert arrays['node_text'].shape == (5, 2)
    assert arrays['n_rel'] == 3


def test_graph_gene_order_must_not_be_silently_reassigned():
    graph, text, nodes, edges = fixtures()
    with pytest.raises(ValueError, match='graph gene order'):
        assemble_knowledge(['G2', 'G1', 'G3'], graph, text, nodes, edges, np.eye(2), np.eye(2))


def test_ontology_ids_and_positive_scores_are_validated():
    graph, text, nodes, edges = fixtures()
    edges[0]['disease_id'] = 'WRONG'
    with pytest.raises(ValueError, match='ontology ID'):
        assemble_knowledge(['G1', 'G2', 'G3'], graph, text, nodes, edges, np.eye(2), np.eye(2))
    edges[0]['disease_id'] = 'D1'
    edges[0]['weight'] = '0'
    with pytest.raises(ValueError, match='finite and positive'):
        assemble_knowledge(['G1', 'G2', 'G3'], graph, text, nodes, edges, np.eye(2), np.eye(2))
