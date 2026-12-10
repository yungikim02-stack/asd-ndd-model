#!/usr/bin/env python3
"""Fit SysVI to the fixed, QC-filtered ASD-core v0 cells and genes.

The existing source counts, donor splits and the unrelated 20M-cell master are
read-only inputs. SysVI receives log1p CP10k, computed using all 30,031 genes.
Its supported integrated output is the latent embedding, not corrected counts.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback


NAS = Path('/inputs/collaborator-model')
DATA = Path('/workspace/asd-ndd-model/Data')


def json_write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n')
    temporary.replace(path)


def digest_names(values) -> str:
    return hashlib.sha256(('\n'.join(map(str, values)) + '\n').encode()).hexdigest()


def file_sha256(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-h5ad', type=Path, default=NAS / 'data/processed/integrated/v0_neurons.h5ad')
    parser.add_argument('--genes', type=Path, default=NAS / 'model/v0/inputs/genes.txt')
    parser.add_argument('--split', type=Path, default=NAS / 'data/processed/integrated/v0_split.tsv')
    parser.add_argument('--out-dir', type=Path, default=DATA / 'integrated/sysvi_asd_core_neurons_20261201')
    parser.add_argument('--max-epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--n-latent', type=int, default=30)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--gpu', type=int, default=0, help='CUDA-visible device index')
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'model/model.pt').exists() or (out / 'sysvi_integrated.h5ad').exists():
        raise SystemExit(f'Refusing to overwrite existing training artifacts: {out}')
    start = time.monotonic()
    status = {'stage': 'loading', 'complete': False, 'pid': os.getpid(), 'started_unix': time.time()}
    json_write(out / 'status.json', status)
    try:
        import anndata as ad
        from anndata.io import write_elem
        import h5py
        import numpy as np
        import pandas as pd
        import scipy.sparse as sp
        import scvi
        import torch
        from lightning.pytorch.callbacks import Callback, ModelCheckpoint
        from scvi.external import SysVI

        torch.set_num_threads(args.threads)
        torch.set_float32_matmul_precision('high')
        if not torch.cuda.is_available():
            raise RuntimeError('A CUDA GPU is required for this run.')
        scvi.settings.seed = args.seed
        genes = [s.strip() for s in args.genes.read_text().splitlines() if s.strip()]
        if len(genes) != 3000 or len(set(genes)) != 3000:
            raise ValueError('Expected the original 3,000 unique model genes.')
        full = ad.read_h5ad(args.source_h5ad)
        if full.shape != (73340, 30031) or not full.obs_names.is_unique or not full.var_names.is_unique:
            raise ValueError(f'Unexpected source dimensions or duplicate IDs: {full.shape}')
        datasets = sorted(full.obs['dataset'].astype(str).unique().tolist())
        if datasets != ['perez2025', 'velmeshev2019', 'wamsley2024']:
            raise ValueError(f'Unexpected datasets: {datasets}')
        if set(full.obs['cell_type'].astype(str).unique()) != {'L2/3 IT', 'L4-5 IT', 'Pvalb'}:
            raise ValueError('The source is not the fixed three-neuron v0 subset.')
        donor_key = 'donor' if 'donor' in full.obs else 'donor_uid'
        split = pd.read_csv(args.split, sep='\t', dtype={'donor': str})
        if split['donor'].duplicated().any() or len(split) != 96:
            raise ValueError('Expected exactly one split per 96 donors.')
        split_map = split.set_index('donor')['split']
        full.obs['split'] = full.obs[donor_key].astype(str).map(split_map)
        if full.obs['split'].isna().any():
            raise ValueError('Some source donors do not occur in the original split.')
        if split['split'].value_counts().to_dict() != {'train': 57, 'test': 20, 'val': 19}:
            raise ValueError('Original donor split has changed.')
        total = np.asarray(full.X.sum(axis=1)).ravel().astype(np.float64)
        if not np.isfinite(total).all() or np.any(total <= 0):
            raise ValueError('Nonfinite or zero library size in the source counts.')
        model_data = full[:, genes].copy()
        counts = sp.csr_matrix(model_data.X, dtype=np.float32)
        if not np.isfinite(counts.data).all() or np.any(counts.data < 0):
            raise ValueError('Invalid source count values.')
        model_data.layers['counts'] = counts
        normalized = counts.multiply((1e4 / total).astype(np.float32)[:, None]).tocsr()
        normalized.data = np.log1p(normalized.data)
        # 73k x 3k float32 fits in RAM and avoids sparse-to-dense work per batch.
        model_data.X = normalized.toarray().astype(np.float32, copy=False)
        model_data.obs['library_size_all_genes'] = total
        model_data.uns['log1p'] = {'base': None}
        for key in ['dataset', 'cell_type', 'split']:
            model_data.obs[key] = model_data.obs[key].astype(str).astype('category')
        model_data.var['model_gene_order'] = np.arange(3000)
        versions = {name: importlib.metadata.version(name) for name in
                    ['scvi-tools', 'torch', 'anndata', 'scanpy', 'numpy', 'pandas', 'lightning', 'harmonypy']}
        config = {
            'method': 'sysVI', 'source_h5ad': str(args.source_h5ad),
            'source_size_bytes': args.source_h5ad.stat().st_size,
            'source_sha256': file_sha256(args.source_h5ad),
            'genes_source': str(args.genes), 'genes_sha256': file_sha256(args.genes),
            'split_source': str(args.split), 'split_sha256': file_sha256(args.split),
            'cell_ids_sha256': digest_names(full.obs_names),
            'model_gene_ids_sha256': digest_names(genes),
            'n_cells': full.n_obs, 'n_source_genes': full.n_vars, 'n_model_genes': len(genes),
            'n_donors': int(full.obs[donor_key].nunique()), 'donor_column': donor_key,
            'dataset_cell_counts': full.obs['dataset'].value_counts().to_dict(),
            'cell_type_counts': full.obs['cell_type'].value_counts().to_dict(),
            'region_cell_counts': full.obs['region'].value_counts().to_dict(),
            'donor_split_counts': split['split'].value_counts().to_dict(),
            'input_expression': 'log1p(10000 * selected_gene_count / all_30031_gene_counts)',
            'batch_key': 'dataset', 'extra_covariates': [], 'diagnosis_used_for_training': False,
            'fit_scope': 'transductive: all 96 donors in the integration pool; internal 90/10 cell validation',
            'gene_selection_scope': 'fixed original train-donor-only 3000-gene list',
            'primary_output': 'latent embedding; original raw count matrix retained in integrated H5AD',
            'decoded_expression_exported': False,
            'hyperparameters': {'seed': args.seed, 'max_epochs': args.max_epochs,
                'batch_size': args.batch_size, 'n_latent': args.n_latent, 'prior': 'vamp',
                'n_prior_components': 5, 'cycle_weight': 5.0, 'kl_weight': 1.0,
                'train_size': 0.9, 'validation_size': 0.1},
            'versions': versions, 'python': sys.version,
            'gpu': torch.cuda.get_device_name(args.gpu),
            'official_tutorial': 'https://docs.scvi-tools.org/en/1.4.3/tutorials/notebooks/scrna/sysVI.html',
        }
        json_write(out / 'run_config.json', config)
        (out / 'genes.txt').write_text('\n'.join(genes) + '\n')
        model_data.obs.to_csv(out / 'obs.tsv', sep='\t', index_label='cell_id')
        model_data.var.to_csv(out / 'genes.tsv', sep='\t', index_label='gene_id')
        shutil.copy2(args.split, out / 'donor_split.tsv')
        shutil.copy2(__file__, out / 'run_sysvi_asd_core.py')

        class Progress(Callback):
            def on_train_epoch_end(self, trainer, pl_module):
                epoch = trainer.current_epoch + 1
                metrics = {}
                for key, value in trainer.callback_metrics.items():
                    try:
                        value = float(value.detach().cpu()) if hasattr(value, 'detach') else float(value)
                    except (TypeError, ValueError):
                        continue
                    if not np.isfinite(value):
                        raise FloatingPointError(f'Nonfinite training metric {key}: {value}')
                    metrics[key] = value
                status.update(stage='training', epoch=epoch, max_epochs=args.max_epochs,
                              elapsed_seconds=round(time.monotonic() - start, 1), metrics=metrics)
                json_write(out / 'status.json', status)
                with (out / 'epoch_metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(status, default=str) + '\n')
                if epoch == 1 or epoch % 5 == 0:
                    print('SYSVI_PROGRESS ' + json.dumps(status), flush=True)

        SysVI.setup_anndata(model_data, batch_key='dataset')
        model_data.write_h5ad(out / 'model_input.h5ad', compression='lzf')
        model = SysVI(model_data, n_latent=args.n_latent, prior='vamp', n_prior_components=5)
        checkpoint = ModelCheckpoint(dirpath=out / 'checkpoints', filename='epoch-{epoch:03d}',
                                     every_n_epochs=50, save_last=True, save_top_k=-1)
        status.update(stage='training', epoch=0)
        json_write(out / 'status.json', status)
        print('SYSVI_CONFIG ' + json.dumps(config, ensure_ascii=False), flush=True)
        model.train(max_epochs=args.max_epochs, accelerator='gpu', devices=[args.gpu],
                    batch_size=args.batch_size, train_size=0.9, validation_size=0.1,
                    check_val_every_n_epoch=1, early_stopping=False,
                    enable_progress_bar=False, enable_checkpointing=True, log_every_n_steps=50,
                    default_root_dir=str(out / 'training_logs'),
                    callbacks=[Progress(), checkpoint],
                    plan_kwargs={'kl_weight': 1.0, 'z_distance_cycle_weight': 5.0})
        status.update(stage='exporting', elapsed_seconds=round(time.monotonic() - start, 1))
        json_write(out / 'status.json', status)
        model.module.eval()
        with torch.inference_mode():
            latent = np.asarray(model.get_latent_representation(give_mean=True, batch_size=1024), dtype=np.float32)
        if latent.shape != (73340, args.n_latent) or not np.isfinite(latent).all():
            raise ValueError(f'Invalid latent matrix: {latent.shape}')
        np.save(out / 'embeddings.npy', latent)
        model.save(str(out / 'model'), overwrite=False, save_anndata=False)
        history = []
        for name, value in model.history.items():
            frame = pd.DataFrame(value)
            for column in frame:
                history.append(frame[column].rename(name if len(frame.columns) == 1 else f'{name}/{column}'))
        pd.concat(history, axis=1).rename_axis('epoch').to_csv(out / 'history.tsv', sep='\t')
        np.save(out / 'internal_training_indices.npy', model.train_indices)
        np.save(out / 'internal_validation_indices.npy', model.validation_indices)
        full.obsm['X_sysvi'] = latent
        full.uns['sysvi'] = {'method': 'SysVI', 'batch_key': 'dataset', 'n_latent': args.n_latent,
            'seed': args.seed, 'model_gene_ids': np.asarray(genes, dtype=str),
            'input_normalization': config['input_expression'], 'fit_scope': config['fit_scope'],
            'model_input_path': str(out / 'model_input.h5ad'), 'run_config_path': str(out / 'run_config.json'),
            'raw_counts_preserved_in_X': True}
        model_data.obsm['X_sysvi'] = latent
        with h5py.File(out / 'model_input.h5ad', 'r+') as handle:
            write_elem(handle['obsm'], 'X_sysvi', latent, dataset_kwargs={'compression': 'lzf'})
        # Copy the compressed raw matrix verbatim, then add only metadata and
        # embeddings instead of recompressing every original count value.
        shutil.copyfile(args.source_h5ad, out / 'sysvi_integrated.h5ad')
        with h5py.File(out / 'sysvi_integrated.h5ad', 'r+') as handle:
            write_elem(handle, 'obs', full.obs)
            write_elem(handle['obsm'], 'X_sysvi', latent, dataset_kwargs={'compression': 'lzf'})
            write_elem(handle['uns'], 'sysvi', full.uns['sysvi'])
        # Reload output data and model; verify identity and deterministic inference.
        restored_data = ad.read_h5ad(out / 'model_input.h5ad')
        restored_model = SysVI.load(str(out / 'model'), adata=restored_data, accelerator='gpu', device=[args.gpu])
        restored_model.module.eval()
        # Keep inference batching identical: TF32 kernels can differ numerically
        # when a full export batch is compared to a small sampled batch.
        with torch.inference_mode():
            again = restored_model.get_latent_representation(give_mean=True, batch_size=1024)
        max_error = float(np.max(np.abs(latent - again)))
        if not np.allclose(latent, again, rtol=1e-5, atol=1e-5):
            raise ValueError(f'Saved model reload changed latent means: max error {max_error}')
        check = ad.read_h5ad(out / 'sysvi_integrated.h5ad', backed='r')
        assert check.shape == full.shape
        assert check.obs_names.equals(full.obs_names) and check.var_names.equals(full.var_names)
        assert np.array_equal(check.obsm['X_sysvi'], latent)
        for offset in range(0, full.n_obs, 4096):
            saved = check.X[offset:offset + 4096]
            original = full.X[offset:offset + 4096]
            if sp.issparse(original):
                assert (saved != original).nnz == 0, 'Raw count values changed during export'
            else:
                assert np.array_equal(saved, original), 'Raw count values changed during export'
        check.file.close()
        config.update(actual_epochs=int(len(model.history['elbo_train'])),
                      elapsed_seconds=round(time.monotonic() - start, 1),
                      saved_model_reload_max_abs_error=max_error,
                      export_and_reload_inference_batch_size=1024,
                      raw_counts_full_reload_verified=True,
                      latent_min=float(latent.min()), latent_max=float(latent.max()))
        json_write(out / 'run_config.json', config)
        status.update(stage='trained_and_exported', complete=True, epochs=config['actual_epochs'],
                      elapsed_seconds=config['elapsed_seconds'], model_reload_verified=True)
        json_write(out / 'status.json', status)
        print('SYSVI_COMPLETE ' + json.dumps(status), flush=True)
    except BaseException as error:
        status.update(stage='failed', complete=False, error=repr(error),
                      elapsed_seconds=round(time.monotonic() - start, 1))
        json_write(out / 'status.json', status)
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
