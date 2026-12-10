"""Route frozen predictors using declared encoder provenance, never file guesses."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from .data import PROJECT

SCGAE_TORCH_BACKEND='spektral_equations_torch_v1'
SCGAE_TORCH_SCALED_BACKEND='spektral_equations_torch_scaled_v2'
SCGAE_TORCH_BACKENDS=frozenset({SCGAE_TORCH_BACKEND,SCGAE_TORCH_SCALED_BACKEND})
SCGAE_SCALED_PREPROCESSING='scgae_global_zscore_v1'


def run_encoder_backend(run_dir,manifest=None):
    if manifest is None:
        manifest=json.loads((Path(run_dir)/'manifest.json').read_text())
    primary=manifest.get('encoder_backend')
    secondary=manifest.get('backend')
    # Execution backends such as bounded_cuda describe the device/wrapper, not
    # a replacement encoder. Only the explicitly declared mathematical port is
    # a routing signal.
    if primary in SCGAE_TORCH_BACKENDS:return primary
    if secondary in SCGAE_TORCH_BACKENDS:return secondary
    return str(primary or 'native_source_encoder')


def is_torch_scgae_run(run_dir,manifest=None):
    if manifest is None:
        manifest=json.loads((Path(run_dir)/'manifest.json').read_text())
    port=run_encoder_backend(run_dir,manifest) in SCGAE_TORCH_BACKENDS
    if port and (manifest.get('model')!='scgae' or manifest.get('pipeline','P2')!='P2'):
        raise ValueError('The verified scGAE Torch encoder backend is only declared for P2 scGAE.')
    return port


def run_preprocessing_backend(run_dir,manifest=None):
    if manifest is None:
        manifest=json.loads((Path(run_dir)/'manifest.json').read_text())
    return str(manifest.get('preprocessing_backend','native_input_recipe_or_not_recorded'))


def load_p1_runtime(run_dir,prepared_dir=None,device='cpu'):
    """Keep legacy native runs readable and route the explicit scale correction."""
    run=Path(run_dir);manifest=json.loads((run/'manifest.json').read_text())
    if manifest.get('pipeline','P1')!='P1':
        raise ValueError('Requested P1 runtime disagrees with the saved pipeline.')
    source=str(PROJECT/'GNN_pilot/P1/src')
    if source not in sys.path:sys.path.insert(0,source)
    if run_preprocessing_backend(run,manifest)==SCGAE_SCALED_PREPROCESSING:
        if manifest.get('model')!='scgae':
            raise ValueError('The scGAE z-score preprocessing backend is only declared for scGAE.')
        from gnn_p1.scgae_scaled import load_runtime
        return load_runtime(run,prepared_dir,device=device)
    from gnn_p1.training import load_runtime
    return load_runtime(run,prepared_dir,device=device)


def load_run_predictor(run_dir,prepared_dir,pipeline,device='cpu'):
    """Return the original callback or the explicitly declared P2 scGAE port."""
    run=Path(run_dir)
    if pipeline not in {'P1','P2'}:raise ValueError(pipeline)
    manifest=json.loads((run/'manifest.json').read_text())
    if manifest.get('pipeline',pipeline)!=pipeline:
        raise ValueError('Requested pipeline disagrees with the saved training manifest.')
    source=str(PROJECT/'GNN_pilot'/pipeline/'src')
    if source not in sys.path:sys.path.insert(0,source)
    if is_torch_scgae_run(run,manifest):
        if pipeline!='P2':raise ValueError('The scGAE Torch backend is not a P1 native-TF run.')
        from gnn_p2.scgae_torch_training import load_predictor
        return load_predictor(run,prepared_dir,device=device)
    if pipeline=='P1':
        return load_p1_runtime(run,prepared_dir,device=device).reencode
    from gnn_p2.training import load_predictor
    return load_predictor(run,prepared_dir,device=device)
