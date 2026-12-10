"""Scientific controls and bounded, resumable full-cell readouts."""
import importlib.util
from pathlib import Path
import sys

import h5py
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import run_full_master_ablations as module


def test_text_shuffle_is_a_reproducible_derangement_of_all_genes():
    values = module.no_fixed_point_permutation(100, 71)
    assert np.array_equal(np.sort(values), np.arange(100))
    assert np.all(values != np.arange(100))
    np.testing.assert_array_equal(values, module.no_fixed_point_permutation(100, 71))
    with pytest.raises(ValueError):
        module.no_fixed_point_permutation(1, 71)


def test_rewire_keeps_gene_degrees_isolates_and_edge_weight_multiset():
    graph = nx.barabasi_albert_graph(50, 3, seed=4)
    graph.add_nodes_from([50, 51, 52])
    edges = torch.tensor(sorted(tuple(sorted(e)) for e in graph.edges()), dtype=torch.long).T
    weights = torch.linspace(.1, 1, edges.shape[1])
    changed, actual, audit = module.rewired_graph(edges, weights, 53, 54)
    np.testing.assert_array_equal(torch.bincount(edges.flatten(), minlength=53),
                                  torch.bincount(changed.flatten(), minlength=53))
    np.testing.assert_allclose(np.sort(weights.numpy()), np.sort(actual.numpy()))
    assert audit['original_edge_overlap'] < edges.shape[1]
    assert audit['weight_multiset_preserved'] and not audit['weighted_degree_preserved']
    assert len(np.unique(changed[0].numpy()*53+changed[1].numpy())) == edges.shape[1]


def test_stable_train_only_moments_ignore_held_out_outlier():
    x = np.array([[1e5, 3], [1e5+.002, 7], [1e5+.005, 9], [1e10, 1e10]])
    w = np.array([.2, .3, .5, 0.])
    state = None
    for a,b in [(0,1),(1,3),(3,4)]:
        state = module.weighted_moments_update(state, x[a:b], w[a:b])
    expected_mean = (x[:3]*w[:3,None]).sum(0)
    expected_variance = ((x[:3]-expected_mean)**2*w[:3,None]).sum(0)
    assert state[0] == 1
    np.testing.assert_allclose(state[1], expected_mean, rtol=1e-12)
    np.testing.assert_allclose(state[2], expected_variance, rtol=1e-7, atol=1e-12)


@pytest.mark.parametrize('resume', [False, True])
def test_joint_readouts_resume_without_double_counting_or_test_scaling(tmp_path, resume):
    counts = sparse.csr_matrix([[1,2,0,0,0], [0,1,3,0,0], [1,0,1,4,0], [0,0,1,0,8]], dtype=np.int32)
    master = tmp_path / 'master.h5ad'
    with h5py.File(master, 'w') as handle:
        x=handle.create_group('X')
        for name,data in [('data',counts.data),('indices',counts.indices.astype(np.int64)),('indptr',counts.indptr.astype(np.int64))]:
            x.create_dataset(name,data=data)
        x.attrs['shape']=counts.shape
    priors = {'a':np.random.default_rng(4).normal(size=(5,128)).astype(np.float32),
              'b':np.random.default_rng(5).normal(size=(5,128)).astype(np.float32)}
    normalized=np.log1p(counts.toarray()*10000/np.asarray(counts.sum(1)))
    expected={name:normalized@features/normalized.sum(1)[:,None] for name,features in priors.items()}
    weights=np.array([.4,.6,0,0])
    merge={'shape':list(counts.shape),'nnz':counts.nnz,'raw_count_sum':int(counts.sum())}
    if resume:
        binding=module.bind_identity(tmp_path/'joint_readout_identity.json',
            module.joint_readout_identity(master,priors,weights,merge))
        moments={}
        for name in priors:
            folder=tmp_path/name;folder.mkdir()
            x=np.lib.format.open_memmap(folder/'readouts.npy.partial',mode='w+',dtype=np.float32,shape=(4,128))
            x[:2]=expected[name][:2];x.flush();del x
            state=module.weighted_moments_update(None,expected[name][:2],weights[:2])
            moments[name]={'mass':state[0],'mean':state[1].tolist(),'m2':state[2].tolist()}
        module.save(tmp_path/'readouts_progress.json',{'processed_cells':2,'variants':list(priors),
            'joint_readout_identity_sha256':binding,
            'observed_nnz':counts[:2].nnz,'observed_count_sum':int(counts[:2].sum()),'moments':moments})
    module.joint_readouts(master,priors,tmp_path,weights,merge,'cpu',lambda *a,**k:None)
    for name in priors:
        x=np.load(tmp_path/name/'readouts.npy')
        np.testing.assert_allclose(x,expected[name],rtol=3e-6,atol=3e-7)
        mean=(expected[name][:2]*weights[:2,None]).sum(0)
        std=np.maximum(np.sqrt(((expected[name][:2]-mean)**2*weights[:2,None]).sum(0)),.001)
        np.testing.assert_allclose(np.load(tmp_path/name/'train_mean.npy'),mean,rtol=3e-6,atol=3e-7)
        np.testing.assert_allclose(np.load(tmp_path/name/'train_std.npy'),std,rtol=1e-4,atol=3e-7)
    # A same-shaped changed prior cannot reuse either completed outputs or a
    # previously saved prefix, even though variant names are unchanged.
    changed={name:value.copy() for name,value in priors.items()};changed['a'][0,0]+=1
    with pytest.raises(ValueError,match='identity mismatch'):
        module.joint_readouts(master,changed,tmp_path,weights,merge,'cpu',lambda *a,**k:None)
    (tmp_path/'readouts_manifest.json').unlink()
    checkpoint=__import__('json').loads((tmp_path/'readouts_progress.json').read_text())
    checkpoint['joint_readout_identity_sha256']='another-code-or-input'
    module.save(tmp_path/'readouts_progress.json',checkpoint)
    with pytest.raises(ValueError,match='identity differ'):
        module.joint_readouts(master,priors,tmp_path,weights,merge,'cpu',lambda *a,**k:None)


def test_ce_only_updates_encoder_without_training_projection_or_prior():
    rng=np.random.default_rng(54)
    features=rng.normal(size=(96,8)).astype(np.float32)
    rows=[]
    for donor in range(4):
        for j in range(24):
            rows.append({'master_row':donor*24+j,'donor_id':str(donor),'class_index':donor//2,
                         'broad_cell_type':'Astrocyte','coarse_region':'Cortex','model_split':'train','supcon_eligible':True})
    model=module.AllBrainDiseaseModel(rng.normal(size=(5,8)).astype(np.float32),np.zeros(8),np.ones(8),
        num_classes=2,disease_dim=8,projection_dim=4,dropout=0)
    model.projection_head.requires_grad_(False)
    initial={k:v.clone() for k,v in model.state_dict().items()}
    sampler=module.training.DonorBagSampler(features,pd.DataFrame(rows),num_classes=2,seed=3)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01)
    result=module.training.disease_update(model,sampler,optimizer,'cpu',module.training.TrainingSettings(
        max_updates=1,validation_every=1,contrastive_weight=0))
    assert result['valid_contrastive_anchors']>0
    assert result['loss']==result['classification_loss']
    for k,v in model.state_dict().items():
        if k.startswith(('prior.','projection_head.')):
            assert torch.equal(initial[k],v)
    assert any(not torch.equal(initial[k],v) for k,v in model.state_dict().items() if k.startswith('disease_encoder.'))


def test_completed_E2_rejects_changed_input_binding_before_reuse(tmp_path):
    expected={'variant':'control','prior_sha':'original'}
    module.save(tmp_path/'run_manifest.json',{'complete':True,'execution_identity_sha256':module.digest_json(expected)})
    with pytest.raises(ValueError,match='another input/code identity'):
        module.cached_run_valid(tmp_path/'run_manifest.json',{**expected,'prior_sha':'changed'},['g1'])


def test_real_selected_checkpoint_retains_exact_gene_ids(tmp_path):
    rng=np.random.default_rng(18);features=rng.normal(size=(192,8)).astype(np.float32)
    prior=rng.normal(size=(5,8)).astype(np.float32);genes=('g3','g1','g5','g2','g4')
    model=module.AllBrainDiseaseModel(prior,np.zeros(8),np.ones(8),num_classes=2,disease_dim=8,projection_dim=4,dropout=0)
    module.assign_gene_ids(model,genes)
    rows=[]
    for donor in range(8):
        for cell in range(24):rows.append({'master_row':donor*24+cell,'donor_id':f'd{donor}',
            'class_index':donor//2 if donor<4 else donor%2,'broad_cell_type':'Astrocyte','coarse_region':'Cortex',
            'model_split':'train' if donor<4 else 'val' if donor<6 else 'test','supcon_eligible':True})
    frame=pd.DataFrame(rows)
    sampler=module.training.DonorBagSampler(features,frame,num_classes=2,seed=8)
    settings=module.training.TrainingSettings(max_updates=2,validation_every=1,patience=3)
    result=module.training.optimize_model(model,features,frame,tmp_path,device='cpu',seed=8,settings=settings,sampler=sampler)
    saved=torch.load(tmp_path/'best_model.pt',map_location='cpu',weights_only=False)
    assert tuple(saved['gene_ids'])==genes
    assert result['updates_completed']==2
    assert torch.equal(saved['state_dict']['prior.gene_embeddings'],torch.from_numpy(prior))
