"""Synthetic regression checks for donor training, selection and export."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('v0_train_model',ROOT/'scripts/train_model.py')
trainer=importlib.util.module_from_spec(spec);sys.modules[spec.name]=trainer;spec.loader.exec_module(trainer)


def fixture_data():
    rng=np.random.default_rng(42);rows=[];values=[]
    for label in range(3):
        for split,n in [('train',5),('val',2),('test',2)]:
            for donor in range(n):
                for kind in ['Exc','Ast']:
                    for cell in range(5):
                        i=len(rows)
                        rows.append({'master_row':i,'cell_id':f'cell{i}',
                            'donor_id':f'{label}_{split}_{donor}','class_index':label,
                            'broad_cell_type':kind,'coarse_region':'Cortex','model_split':split,
                            'supervised_eligible':True,'supcon_eligible':True,'dataset':f'study{label%2}'})
                        value=rng.normal(size=6).astype(np.float32)*.1;value[label]+=2
                        values.append(value)
    return np.stack(values),pd.DataFrame(rows)


def make_model(classes=3):
    return trainer.AllBrainDiseaseModel(np.eye(6,dtype=np.float32),np.zeros(6),np.ones(6),
        num_classes=classes,disease_dim=12,projection_dim=6,dropout=0)


def test_core_import_is_local_and_binary_decoder_has_two_logits():
    assert str(ROOT/'src') in str(trainer.objectives.__file__)
    model=make_model(classes=2)
    output=model.forward_readout_bags(torch.ones(4,3,6))
    assert output['logits'].shape==(4,2)
    restored=trainer.AllBrainDiseaseModel.from_checkpoint({'state_dict':model.state_dict(),
        'architecture':model.architecture})
    torch.testing.assert_close(restored.forward_readout_cells(torch.ones(2,6))['cell_embedding'],
        model.forward_readout_cells(torch.ones(2,6))['cell_embedding'])


def test_sampler_covers_all_training_donors_and_valid_contrastive_pairs():
    values,metadata=fixture_data()
    view=trainer.training_view(metadata,3)
    sampler=trainer.DonorBagSampler(values,view,num_classes=3,seed=4,cells_per_bag=3,
        classification_min_cells=3,contrastive_min_cells=3)
    seen=set()
    for _ in range(sampler.cycle_updates):
        batch=sampler.classification_batch();seen.update(batch['donor_ids'])
        assert len(batch['donor_ids'])==len(set(batch['donor_ids']))
    assert seen==set(metadata.loc[metadata.model_split.eq('train'),'donor_id'])
    cl=sampler.contrastive_batch()
    masks=trainer.objectives.donor_contrastive_masks(cl['labels'],cl['donor_ids'],cl['cell_types'],cl['contexts'],3)
    assert masks['valid_anchors'].all()
    assert not masks['candidates'].diag().any()
    state=sampler.state_dict();first=sampler.classification_batch()
    sampler.load_state_dict(state);again=sampler.classification_batch()
    assert first['donor_ids']==again['donor_ids']
    torch.testing.assert_close(first['readouts'],again['readouts'])


def test_unknown_group_is_classification_only_and_donor_split_leakage_raises():
    values,metadata=fixture_data()
    metadata.loc[metadata.donor_id.eq('0_train_0'),'broad_cell_type']='Unknown'
    metadata.loc[metadata.donor_id.eq('0_train_0'),'supcon_eligible']=False
    sampler=trainer.DonorBagSampler(values,trainer.training_view(metadata,3),num_classes=3,seed=0,
        contrastive_min_cells=3)
    assert '0_train_0' in sampler.donor_groups
    assert all('Unknown' not in key for key in sampler.strata)
    metadata.loc[0,'model_split']='test'
    with pytest.raises(ValueError,match='multiple model splits'):trainer.training_view(metadata,3)


def test_joint_update_changes_only_disease_modules_and_preserves_fixed_readouts():
    trainer.set_seed(5);values,metadata=fixture_data();before=values.copy()
    model=make_model();prior=model.prior.gene_embeddings.clone()
    modules={name:[p.detach().clone() for p in getattr(model,name).parameters()]
        for name in ['disease_encoder','projection_head','diagnosis_decoder']}
    sampler=trainer.DonorBagSampler(values,metadata,num_classes=3,seed=5,contrastive_min_cells=3)
    settings=trainer.TrainingSettings(4,2)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
    result=trainer.disease_update(model,sampler,optimizer,'cpu',settings)
    assert result['valid_contrastive_anchors']==6 and np.isfinite(result['loss'])
    assert model.prior.training is False and not list(model.prior.parameters())
    torch.testing.assert_close(prior,model.prior.gene_embeddings)
    np.testing.assert_array_equal(before,values)
    for name,old in modules.items():
        assert any(not torch.equal(a,b) for a,b in zip(old,getattr(model,name).parameters()))


def test_full_group_evaluation_is_chunk_invariant_and_uses_donor_unit():
    trainer.set_seed(1);values,metadata=fixture_data();model=make_model()
    groups=trainer.evaluation_groups(metadata,'test')
    metrics,donors,_=trainer.evaluate_groups(model,values,groups,device='cpu',cell_chunk=2)
    other,other_donors,_=trainer.evaluate_groups(model,values,groups,device='cpu',cell_chunk=100)
    assert metrics['donors']==6 and metrics['donor_counts_by_class']=={'0':2,'1':2,'2':2}
    np.testing.assert_allclose(donors.filter(like='probability'),other_donors.filter(like='probability'),rtol=1e-6,atol=1e-6)
    assert metrics['confusion_matrix']==other['confusion_matrix']


def test_training_validation_selection_checkpoint_reload_and_export(tmp_path):
    trainer.set_seed(7);values,metadata=fixture_data();model=make_model()
    sampler=trainer.DonorBagSampler(values,metadata,num_classes=3,seed=7,contrastive_min_cells=3)
    settings=trainer.TrainingSettings(max_updates=8,validation_every=2,patience=10,learning_rate=.001)
    result=trainer.optimize_model(model,values,metadata,tmp_path,device='cpu',seed=7,settings=settings,sampler=sampler)
    history=json.loads((tmp_path/'validation_history.json').read_text())
    assert result['best_update']==min(history,key=lambda x:x['macro_donor_class_ce'])['update']
    assert result['test_used_for_selection'] is False and result['prior_gene_vectors_unchanged'] is True
    assert result['source_only_baseline']['available'] is True
    assert result['splits']['test']['donors']==6
    restored=trainer.AllBrainDiseaseModel.from_checkpoint(torch.load(tmp_path/'best_model.pt',map_location='cpu'))
    model.eval();restored.eval()
    report=trainer.export_cell_embeddings(restored,values,tmp_path/'all_cells.npy',device='cpu',chunk_rows=13)
    encoded=np.load(tmp_path/'all_cells.npy')
    with torch.no_grad():expected=model.forward_readout_cells(torch.tensor(values))['cell_embedding'].numpy()
    np.testing.assert_allclose(encoded,expected,rtol=2e-6,atol=2e-6)
    assert report['shape']==[len(metadata),12]
    with pytest.raises(FileExistsError):trainer.export_cell_embeddings(model,values,tmp_path/'all_cells.npy',device='cpu')


def test_incomplete_final_master_blocks_before_gpu_or_readout_access(tmp_path):
    config={'model_name':'v0','physical_gpu':0,'master_h5ad':str(tmp_path/'missing.h5ad'),
        'master_manifest':str(tmp_path/'incomplete.json')}
    (tmp_path/'incomplete.json').write_text(json.dumps({'complete':False}))
    (tmp_path/'config.json').write_text(json.dumps(config))
    (tmp_path/'prepared.json').write_text('{}')
    with pytest.raises(ValueError,match='manifest.complete'):
        trainer.train_run(tmp_path/'config.json',tmp_path/'prepared.json',tmp_path/'output',1,device='cpu')
    assert not (tmp_path/'output').exists()


def test_interrupted_training_resumes_rng_optimizer_and_donor_queues(tmp_path):
    values,metadata=fixture_data()
    settings=trainer.TrainingSettings(max_updates=6,validation_every=2,patience=10,learning_rate=.001)
    def run(output,progress=None):
        trainer.set_seed(19);model=make_model()
        # Enable dropout so RNG-state restoration affects the result.
        model.disease_encoder[3].p=.2
        sampler=trainer.DonorBagSampler(values,metadata,num_classes=3,seed=19,contrastive_min_cells=3)
        result=trainer.optimize_model(model,values,metadata,output,device='cpu',seed=19,
            settings=settings,sampler=sampler,progress=progress)
        return model,result
    uninterrupted,full=run(tmp_path/'full')
    def interrupt(value):
        if value.get('update')==2:raise RuntimeError('simulated connection-independent worker interruption')
    with pytest.raises(RuntimeError,match='simulated'):run(tmp_path/'resume',interrupt)
    resumed,report=run(tmp_path/'resume')
    assert report['best_update']==full['best_update']
    for key,value in uninterrupted.state_dict().items():torch.testing.assert_close(resumed.state_dict()[key],value,rtol=0,atol=0)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path/'full/training.tsv',sep='\t'),
        pd.read_csv(tmp_path/'resume/training.tsv',sep='\t'))


def test_real_training_rejects_cpu_and_nonzero_gpu(monkeypatch):
    for device in ['cpu','cuda:1']:
        with pytest.raises(ValueError,match='physical GPU0'):trainer.require_gpu0(device)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','1')
    with pytest.raises(ValueError,match='CUDA_VISIBLE_DEVICES=0'):trainer.require_gpu0('cuda:0')


def test_changed_metadata_policy_configuration_blocks_before_master_or_gpu(tmp_path):
    config={'model_name':'v0','physical_gpu':0,'minimum_class_donors':10}
    path=tmp_path/'config.json';path.write_text(json.dumps(config))
    prepared=tmp_path/'prepared.json'
    prepared.write_text(json.dumps({'metadata_policy':{'config_path':str(path),
        'config_sha256':trainer.file_sha(path)}}))
    # Changing class support would invalidate the prepared class list and splits.
    config['minimum_class_donors']=20;path.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='prepared metadata/split configuration'):
        trainer.train_run(path,prepared,tmp_path/'output',1,device='cpu')
    assert not (tmp_path/'output').exists()
