"""CPU evaluation readouts for GPU-trained checkpoints, with immutable provenance.

Training manifests and model sources are never edited. The original GPU readout
is retained byte-for-byte, and only the derived evaluation embedding is replaced.
"""
from __future__ import annotations

import fcntl
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from .data import PROJECT,sha256_file,write_json
from .loaders import (is_torch_scgae_run,load_run_predictor,run_encoder_backend,
                      load_p1_runtime,run_preprocessing_backend,SCGAE_SCALED_PREPROCESSING)


def _atomic_array(path,array):
    path=Path(path)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    try:
        with temporary.open('wb') as stream:
            np.save(stream,np.asarray(array,dtype=np.float32),allow_pickle=False)
            stream.flush();os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _metadata(path):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return {}


def _device_records(run,manifest):
    records=[]
    if manifest.get('device') is not None:
        records.append({'source':'manifest.json','device':str(manifest['device'])})
    # P1 historically omitted the device from its manifest. Its dispatcher must
    # therefore record the actual command/device separately, without rewriting it.
    for name in ['training_device.json','dispatch_device.json','actual_device.json']:
        path=run/name
        if path.exists():
            value=_metadata(path)
            device=value.get('device',value.get('training_device',value.get('actual_device')))
            if device is not None:records.append({'source':name,'device':str(device),'sha256':sha256_file(path)})
    return records


def _checkpoint_hashes(run):
    names=['checkpoint.pt','encoder.weights.h5','head.npz']
    return {name:sha256_file(run/name) for name in names if (run/name).is_file()}


def _loader_sources(pipeline,run=None):
    sources=[Path(__file__),PROJECT/'Common/src/asd_ndd/gnn_benchmark/encoders.py',
             PROJECT/'Common/src/asd_ndd/gnn_benchmark/loaders.py']
    package='gnn_p1' if pipeline=='P1' else 'gnn_p2'
    for name in ['training.py','runtime.py']:
        path=PROJECT/'GNN_pilot'/pipeline/'src'/package/name
        if path.exists():sources.append(path)
    if run is not None and is_torch_scgae_run(run):
        for path in [PROJECT/'Common/src/asd_ndd/gnn_benchmark/scgae_torch.py',
                     PROJECT/'GNN_pilot/P2/src/gnn_p2/scgae_torch_training.py']:
            if path.exists():sources.append(path)
    if run is not None and pipeline=='P1' and run_preprocessing_backend(run)==SCGAE_SCALED_PREPROCESSING:
        path=PROJECT/'GNN_pilot/P1/src/gnn_p1/scgae_scaled.py'
        if path.exists():sources.append(path)
    if run is not None and run_preprocessing_backend(run)==SCGAE_SCALED_PREPROCESSING:
        path=PROJECT/'Common/src/asd_ndd/gnn_benchmark/scgae_scaling.py'
        if path.exists():sources.append(path)
    return {str(path.relative_to(PROJECT)):sha256_file(path) for path in sources}


def _add_pipeline_source(pipeline):
    source=str(PROJECT/'GNN_pilot'/pipeline/'src')
    if source not in sys.path:sys.path.insert(0,source)


def _extract_cpu_embedding(run,prepared,pipeline,model):
    # Set before importing either framework. Explicit CPU devices below also
    # protect a caller that imported a framework earlier in this process.
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    _add_pipeline_source(pipeline)
    if pipeline=='P1':
        if model=='scgae':
            import tensorflow as tf
            with tf.device('/CPU:0'):
                runtime=load_p1_runtime(run,prepared,device='cpu')
                return np.asarray(runtime.encode_all(),dtype=np.float32)
        runtime=load_p1_runtime(run,prepared,device='cpu')
        return np.asarray(runtime.encode_all(),dtype=np.float32)
    if is_torch_scgae_run(run):
        import torch
        predictor=load_run_predictor(run,prepared,'P2',device='cpu')
        encoder=predictor.encoder
        if hasattr(encoder,'eval'):encoder.eval()
        if hasattr(encoder,'parameters') and any(t.device.type!='cpu' for t in list(encoder.parameters())+list(encoder.buffers())):
            raise ValueError('The verified scGAE Torch port retained a non-CPU tensor.')
        with torch.no_grad():
            if callable(getattr(predictor,'encode_all',None)):
                result=predictor.encode_all()
            elif callable(getattr(encoder,'encode_all',None)):
                result=encoder.encode_all()
            else:
                result=encoder(predictor.data['x'])
        if hasattr(result,'detach'):result=result.detach().cpu().numpy()
        return np.asarray(result,dtype=np.float32)
    from gnn_p2.training import load_predictor
    if model=='scgae':
        import tensorflow as tf
        with tf.device('/CPU:0'):
            predictor=load_predictor(run,prepared,device='cpu')
            result=predictor.encoder(predictor.data['x'],training=False)
            return np.asarray(result.numpy(),dtype=np.float32)
    import torch
    predictor=load_predictor(run,prepared,device='cpu')
    predictor.encoder.eval()
    if any(t.device.type!='cpu' for t in list(predictor.encoder.parameters())+list(predictor.encoder.buffers())):
        raise ValueError('CPU canonicalization found a non-CPU encoder tensor.')
    with torch.no_grad():
        return predictor.encoder(predictor.data['x']).detach().cpu().numpy().astype(np.float32)


def _validate_cpu_reencoding(run,prepared,pipeline,model):
    """Reload the callback after replacement; P2 explicitly bypasses its cache."""
    _add_pipeline_source(pipeline)
    if pipeline=='P2':
        if is_torch_scgae_run(run):
            predictor=load_run_predictor(run,prepared,pipeline,device='cpu')
            if 'force' not in inspect.signature(predictor.reencode).parameters:
                raise ValueError('The scGAE Torch predictor must support a forced, uncached re-encoding check.')
            baseline=np.load(run/'embedding.npy',allow_pickle=False)
            selected=[]
            for _,positions in predictor.data['obs'].groupby('cell_type',observed=True,sort=True).indices.items():
                selected.extend(list(positions[:2]))
            selected.extend([int(predictor.data['contexts'][-1]['indices'][0]),len(baseline)-1])
            rows=[]
            for q in sorted(set(map(int,selected))):
                actual=predictor.reencode(q,predictor.data['counts'].getrow(q),'library_fixed',force=True)
                if hasattr(actual,'detach'):actual=actual.detach().cpu().numpy()
                actual=np.asarray(actual,dtype=np.float64)
                rows.append({'query_index':q,'max_abs_error':float(np.max(np.abs(actual-baseline[q]))),
                             'l2_error':float(np.linalg.norm(actual-baseline[q])),
                             'passed':bool(np.allclose(actual,baseline[q],atol=2e-5,rtol=2e-4))})
            return {'passed':all(r['passed'] for r in rows),'atol':2e-5,'rtol':2e-4,
                    'unchanged_row_cache_bypassed':True,'encoder_backend':run_encoder_backend(run),'queries':rows}
        from gnn_p2.training import load_predictor
        from gnn_p2.runtime import validate_frozen_predictor
        if model=='scgae':
            import tensorflow as tf
            with tf.device('/CPU:0'):
                predictor=load_predictor(run,prepared,device='cpu')
                return validate_frozen_predictor(predictor,atol=2e-5,rtol=2e-4)
        predictor=load_predictor(run,prepared,device='cpu')
        return validate_frozen_predictor(predictor,atol=2e-5,rtol=2e-4)
    runtime=load_p1_runtime(run,prepared,device='cpu')
    baseline=np.load(run/'embedding.npy',allow_pickle=False)
    indices=[]
    for _,positions in runtime.data['obs'].groupby('cell_type',observed=True,sort=True).indices.items():
        indices.extend(list(positions[:2]))
    indices.extend([int(runtime.contexts[-1]['indices'][0]),len(baseline)-1])
    records=[]
    for q in sorted(set(map(int,indices))):
        original=runtime.data['counts'].getrow(q)
        actual=np.asarray(runtime.reencode(q,original,'library_fixed'),dtype=np.float64)
        repeat=np.asarray(runtime.reencode(q,original,'library_fixed'),dtype=np.float64)
        expected=np.asarray(baseline[q],dtype=np.float64)
        records.append({'query_index':q,'max_abs_error':float(np.max(np.abs(actual-expected))),
                        'l2_error':float(np.linalg.norm(actual-expected)),
                        'repeat_max_abs_error':float(np.max(np.abs(actual-repeat))),
                        'passed':bool(np.allclose(actual,expected,atol=2e-5,rtol=2e-4))})
    return {'passed':all(r['passed'] for r in records),'atol':2e-5,'rtol':2e-4,
            'unchanged_row_cache_bypassed':True,'queries':records}


def ensure_cpu_canonical(run_dir,prepared_dir,pipeline):
    """Idempotently replace GPU readouts with CPU readouts of identical weights.

    A CUDA/GPU device may come from manifest.json or the dispatcher's separate
    training_device.json. CPU jobs return without altering any embedding.
    """
    run,prepared=Path(run_dir).resolve(),Path(prepared_dir).resolve()
    if pipeline not in {'P1','P2'}:raise ValueError(pipeline)
    manifest_path=run/'manifest.json'
    manifest=_metadata(manifest_path)
    if not manifest or not (run/'embedding.npy').is_file():
        raise FileNotFoundError('A completed training manifest and embedding.npy are required.')
    if manifest.get('status') not in {'complete','completed'}:
        raise ValueError('CPU canonicalization requires a finalized training checkpoint.')
    output=run/'cpu_canonicalization.json'
    observed=_device_records(run,manifest)
    if not output.exists() and not any('cuda' in r['device'].lower() or 'gpu' in r['device'].lower() for r in observed):
        return {'status':'skipped_cpu_training','pipeline':pipeline,'run_dir':str(run),
                'device_records':observed,'device_detection':'cpu_default_if_manifest_and_sidecars_omit_device'}
    with (run/'.cpu_canonicalization.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        old=_metadata(output)
        weights=_checkpoint_hashes(run)
        if old.get('status')=='complete':
            if sha256_file(run/'embedding.npy')!=old['cpu_embedding_sha256']:
                raise ValueError('CPU canonical embedding changed since its recorded extraction.')
            if sha256_file(run/'embedding_gpu_training.npy')!=old['gpu_embedding_sha256']:
                raise ValueError('Preserved GPU training embedding changed.')
            if weights!=old['checkpoint_sha256'] or sha256_file(manifest_path)!=old['original_manifest_sha256']:
                raise ValueError('Training weights or manifest changed; preserve this run and use a new output.')
            return old
        devices=_device_records(run,manifest)
        gpu=any('cuda' in r['device'].lower() or 'gpu' in r['device'].lower() for r in devices)
        if not gpu:
            return {'status':'skipped_cpu_training','pipeline':pipeline,'run_dir':str(run),
                    'device_records':devices,'device_detection':'cpu_default_if_manifest_and_sidecars_omit_device'}
        if not weights:raise FileNotFoundError('No trained checkpoint was found.')
        source_hash=sha256_file(manifest_path)
        sources=_loader_sources(pipeline,run)
        gpu_copy=run/'embedding_gpu_training.npy'
        if not gpu_copy.exists():
            temporary=gpu_copy.with_name(gpu_copy.name+f'.{os.getpid()}.tmp')
            shutil.copyfile(run/'embedding.npy',temporary)
            temporary.replace(gpu_copy)
        original=np.load(gpu_copy,allow_pickle=False)
        if original.ndim!=2 or not np.isfinite(original).all():
            raise ValueError('Preserved training embedding is not a finite N×D array.')
        record={'status':'running','pipeline':pipeline,'model':manifest.get('model'),
                'encoder_backend':run_encoder_backend(run,manifest),
                'preprocessing_backend':run_preprocessing_backend(run,manifest),
                'canonicalization_protocol':'cpu_readout_v1',
                'run_dir':str(run),'prepared_dir':str(prepared),'training_device_records':devices,
                'canonical_device':'cpu','gpu_embedding_file':'embedding_gpu_training.npy',
                'gpu_embedding_sha256':sha256_file(gpu_copy),'original_manifest_sha256':source_hash,
                'checkpoint_sha256':weights,'canonicalizer_source_sha256':sources,
                'original_training_manifest_modified':False,'weights_retrained':False,
                'head_scores_file_modified':False,'started_at_unix':time.time()}
        write_json(output,record)
        try:
            canonical=_extract_cpu_embedding(run,prepared,pipeline,manifest.get('model'))
            if canonical.shape!=original.shape or canonical.ndim!=2 or not np.isfinite(canonical).all():
                raise ValueError('CPU readout does not preserve finite, full-cohort embedding shape.')
            difference=np.asarray(canonical,dtype=np.float64)-np.asarray(original,dtype=np.float64)
            _atomic_array(run/'embedding.npy',canonical)
            validation=_validate_cpu_reencoding(run,prepared,pipeline,manifest.get('model'))
            if not validation.get('passed') or not validation.get('unchanged_row_cache_bypassed'):
                raise ValueError('Reloaded CPU callback failed actual cache-bypassed re-encoding validation.')
            if sha256_file(manifest_path)!=source_hash or _checkpoint_hashes(run)!=weights:
                raise ValueError('Training provenance changed during CPU canonicalization.')
            record.update(status='complete',cpu_embedding_file='embedding.npy',
                          cpu_embedding_sha256=sha256_file(run/'embedding.npy'),embedding_shape=list(canonical.shape),
                          gpu_vs_cpu_max_abs_error=float(np.max(np.abs(difference))),
                          gpu_vs_cpu_mean_abs_error=float(np.mean(np.abs(difference))),
                          gpu_vs_cpu_rms_error=float(np.sqrt(np.mean(np.square(difference)))),
                          gpu_vs_cpu_max_cell_l2=float(np.max(np.linalg.norm(difference,axis=1))),
                          cpu_callback_validation=validation,finished_at_unix=time.time())
            write_json(output,record)
            return record
        except Exception as error:
            record.update(status='failed',error=f'{type(error).__name__}: {error}',finished_at_unix=time.time())
            write_json(output,record)
            raise
