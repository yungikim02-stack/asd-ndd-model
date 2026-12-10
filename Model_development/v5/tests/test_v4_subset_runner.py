"""Protect source reuse, fixed training protocol and bounded GPU coexistence."""
from pathlib import Path
import json
import os
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from v4_subset import workflow as w

@pytest.fixture
def settings():return w.config(ROOT/'configs/v4_subset_comparison_20261202.json')

def test_exact_cohort_and_independent_fits(settings):
    assert settings['retained_cells']==69740
    assert settings['retained_genes']==30031
    assert settings['arms']==['v3_original','v5_repaired']
    assert len(settings['seeds'])==3
    assert settings['E1_retrained_per_seed'] is True
    assert settings['donor_split_counts']==dict(train=55,val=19,test=19)
    assert settings['GG_edges']==151194 and settings['DG_edges']==918

@pytest.mark.parametrize('key,value',[('retained_genes',512),('physical_gpu',1),('gpu_memory_fraction',.9),('arms',['v5_repaired']),('E2_updates',500),('retained_cells',73340)])
def test_protocol_drift_rejected(tmp_path,settings,key,value):
    settings[key]=value;p=tmp_path/'bad.json';p.write_text(json.dumps(settings))
    with pytest.raises(ValueError):w.config(p)

def gpu_runner(settings,processes='',memory=614,free=23962,util=0,uuid=None):
    def run(command):
        if '--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu' in command:
            return f'0, {uuid or settings["physical_gpu_uuid"]}, {memory}, {free}, {util}\n'
        return processes
    return run

def test_idle_selected_gpu_is_eligible(settings):
    x=w.shared_gpu_probe(settings,runner=gpu_runner(settings))
    assert x['available'] and x['physical_gpu']==0

def test_only_pinned_existing_process_eligible(settings,monkeypatch):
    p=settings['allowed_external_process'];expected={k:p[k] for k in ('pid','starttime_ticks','cmdline_sha256')}
    monkeypatch.setattr(w,'process_record',lambda pid:expected)
    processes=f'{p["pid"]}, {settings["physical_gpu_uuid"]}\n'
    x=w.shared_gpu_probe(settings,runner=gpu_runner(settings,processes))
    assert x['available'] and x['external_pids']==[p['pid']]

def test_pid_reuse_is_blocked(settings,monkeypatch):
    p=settings['allowed_external_process'];changed={k:p[k] for k in ('pid','starttime_ticks','cmdline_sha256')};changed['starttime_ticks']='DIFFERENT'
    monkeypatch.setattr(w,'process_record',lambda pid:changed)
    x=w.shared_gpu_probe(settings,runner=gpu_runner(settings,f'{p["pid"]}, {settings["physical_gpu_uuid"]}\n'))
    assert not x['available'] and x['unexpected_pids']==[p['pid']]

def test_unknown_pid_blocks(settings,monkeypatch):
    monkeypatch.setattr(w,'process_record',lambda pid:dict(pid=pid))
    x=w.shared_gpu_probe(settings,runner=gpu_runner(settings,f'999999, {settings["physical_gpu_uuid"]}\n'))
    assert not x['available'] and x['unexpected_pids']==[999999]

@pytest.mark.parametrize('kwargs',[dict(memory=2049),dict(free=16383),dict(util=31),dict(uuid='GPU-other')])
def test_memory_utilization_identity_bounds(settings,kwargs):
    assert not w.shared_gpu_probe(settings,runner=gpu_runner(settings,**kwargs))['available']

def test_query_failure_blocks(settings):
    def failed(command):raise RuntimeError('nvidia-smi failed')
    assert not w.shared_gpu_probe(settings,runner=failed)['available']

def test_current_process_ignored(settings):
    x=w.shared_gpu_probe(settings,runner=gpu_runner(settings,f'{os.getpid()}, {settings["physical_gpu_uuid"]}\n'))
    assert x['available'] and not x['external_pids']

def test_outputs_cannot_escape_named_experiment(tmp_path,settings):
    settings['output']='results/elsewhere'
    with pytest.raises(ValueError):w.paths(tmp_path,settings)

def test_binding_rejects_changed_protocol(tmp_path):
    f=tmp_path/'bound.json';w.bind(f,{'seed':1})
    assert w.bind(f,{'seed':1})==w.digest({'seed':1})
    with pytest.raises(ValueError):w.bind(f,{'seed':2})
