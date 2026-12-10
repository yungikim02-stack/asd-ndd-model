"""Check native training integration and exact clinical aggregation."""
from pathlib import Path
import copy
import json
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parents[2]
sys.path.insert(0,str(ROOT/'src'))
from scvi3000_comparison import workflow as run


def test_fixed_comparison_rejects_wrong_expression_or_latent_input():
    config=run.read(ROOT/'config.json')
    run.validate(config)
    for changes in ({'use_sysvi':True},{'E1_retrained':True},
                    {'input_expression_mode':'raw_counts'},{'E2_updates':1000},
                    {'cells_per_bag':8},{'versions':['v0','v3']}):
        other=copy.deepcopy(config);other.update(changes)
        try:run.validate(other)
        except ValueError:pass
        else:raise AssertionError(changes)


def test_source_group_prediction_uses_mean_embedding_before_nonlinear_head():
    class Toy(torch.nn.Module):
        def diagnosis_decoder(self,x):
            return torch.stack((x[:,0]**2,-x[:,0]**2,torch.zeros_like(x[:,0])),1)
    metadata=pd.DataFrame(dict(master_row=range(6),model_split=['test']*6,
        donor_id=['d']*6,dataset=['a']*3+['b']*3,broad_cell_type=['t']*6,
        coarse_region=['r']*6,class_index=[0]*6))
    embedding=np.array([[-3],[0],[3],[1],[2],[3]],dtype=np.float32)
    model=Toy()
    donors,groups=run.dataset_donor_predictions(model,embedding,metadata,'test','cpu',
        dict(np=np,pd=pd,torch=torch))
    a=donors.loc[donors.dataset.eq('a')].iloc[0]
    assert abs(a.probability_0-1/3)<1e-6
    cell_prob=torch.softmax(model.diagnosis_decoder(torch.from_numpy(embedding[:3])),dim=1).mean(0)[0]
    assert float(cell_prob)>0.7
    assert len(donors)==2 and len(groups)==2


def test_all_native_models_train_select_export_and_pair_sampler_on_cpu():
    deps=run.dependencies(PROJECT,ROOT)
    training=deps['training']
    old_threads=torch.get_num_threads();torch.set_num_threads(2)
    records=[]
    for split in ('train','val','test'):
        for label in range(3):
            for donor in range(2):
                for cell in range(20):
                    i=len(records)
                    records.append(dict(master_row=i,cell_id=f'c{i}',donor_id=f'{split}_{label}_{donor}',
                        dataset='one_source',class_index=label,model_split=split,
                        broad_cell_type='L2/3 IT',coarse_region='PFC',
                        supervised_eligible=True,supcon_eligible=True))
    metadata=pd.DataFrame(records)
    view=training.training_view(metadata,3)
    rng=np.random.default_rng(19)
    gene=rng.normal(size=(11,128)).astype('float32')
    disease=rng.normal(size=(2,128)).astype('float32')
    expected=run.sampler_protocol(training,view,77,2)['final_state']
    settings=training.TrainingSettings(max_updates=2,validation_every=1,patience=3,
        learning_rate=1e-4,contrastive_weight=.1,temperature=.1)
    with tempfile.TemporaryDirectory() as tmp:
        for version in run.VERSIONS:
            width=384 if version=='v2' else 128
            cache=rng.normal(size=(len(view),width)).astype('float32')
            model=deps['models'].make_classifier(version,gene,disease,np.zeros(width),np.ones(width))
            sampler=training.DonorBagSampler(cache,view,num_classes=3,seed=77,
                cells_per_bag=32,classification_min_cells=3,contrastive_min_cells=20,donors_per_class=2)
            folder=Path(tmp)/version/'seed_77'
            report=training.optimize_model(model,cache,view,folder,device='cpu',seed=77,
                settings=settings,sampler=sampler)
            assert report['updates_completed']==2
            assert run.digest(sampler.state_dict())==run.digest(expected)
            state=torch.load(folder/'best_model.pt',map_location='cpu',weights_only=False)
            assert state['use_sysvi'] is False
            assert 'no second log' in state['input_preprocessing']
            restored=deps['models'].make_classifier(version,gene,disease,np.zeros(width),np.ones(width))
            restored.load_state_dict(state['state_dict']);model.eval();restored.eval()
            with torch.no_grad():
                probe=torch.from_numpy(cache[:4])
                assert torch.equal(model.forward_readout_cells(probe)['cell_embedding'],
                                   restored.forward_readout_cells(probe)['cell_embedding'])
    torch.set_num_threads(old_threads)


def test_detached_launcher_uses_the_new_study_and_physical_gpu0():
    config=run.read(ROOT/'config.json')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);path=root/'config.json';path.write_text(json.dumps(config))
        with patch.object(run.subprocess,'Popen',return_value=SimpleNamespace(pid=918273)) as popen:
            assert run.main(['--root',str(root),'--config',str(path),'--detach'])==0
        argv=popen.call_args.args[0];kwargs=popen.call_args.kwargs
        assert kwargs['start_new_session'] is True
        assert kwargs['env']['CUDA_VISIBLE_DEVICES']==config['physical_gpu_uuid']
        assert str(root/'scripts/02_run.py') in argv
        assert run.read(root/'reports/launch.json')['expected_runs']==15
