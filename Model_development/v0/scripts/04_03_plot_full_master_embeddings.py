#!/usr/bin/env python3
"""CPU-only descriptive UMAP of a frozen, identical sample before/after E2.

Reads only sampled embedding rows and streams selected metadata columns. This
does not train, select, or evaluate a model and never reads the raw master H5AD.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('NUMBA_NUM_THREADS', '2')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import umap

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {'path': str(path), 'bytes': stat.st_size,
            'mtime_ns': stat.st_mtime_ns, 'inode': stat.st_ino}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-cells', type=int, default=15000)
    parser.add_argument('--seed', type=int, default=20261126)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.sample_cells < 50:
        parser.error('at least 50 sampled cells required')
    output = root / 'reports/full_master_20261126/extended'
    figures = output / 'figures'; figures.mkdir(parents=True, exist_ok=True)
    tables = output / 'tables'; tables.mkdir(parents=True, exist_ok=True)
    prepared = root / 'results/prepared_20261126'
    run_dir = root / f'results/disease_20261126/seed_{args.seed}'
    config = json.loads((root / 'configs/run_20261126.json').read_text())
    if args.seed != config['primary_seed']:
        raise ValueError('descriptive figure must use the prespecified primary seed')
    preparation = json.loads((prepared / 'preparation_manifest.json').read_text())
    run = json.loads((run_dir / 'run_manifest.json').read_text())
    if preparation.get('complete') is not True or run.get('complete') is not True:
        raise ValueError('only completed frozen outputs may be visualized')
    started = time.monotonic()
    metadata_path = prepared / 'metadata.tsv.gz'
    paths = {'frozen_E1_readouts': prepared / 'readouts.npy',
             'diagnosis_trained_E2': run_dir / 'cell_embeddings.npy'}
    identities = {key: identity(path) for key, path in paths.items()}
    arrays = {key: np.load(path, mmap_mode='r', allow_pickle=False)
              for key, path in paths.items()}
    expected = (preparation['cells'], preparation['readout_dim'])
    if any(value.shape != expected for value in arrays.values()):
        raise ValueError('input embedding shapes differ from the complete preparation')
    indices = np.sort(np.random.default_rng(args.seed).choice(
        expected[0], size=min(args.sample_cells, expected[0]), replace=False))
    np.savetxt(tables / 'umap_sample_master_rows.tsv', indices,
               fmt='%d', header='master_row', comments='')
    usecols = ['master_row', 'cell_id', 'donor_id', 'dataset', 'study_id',
               'diagnosis', 'class_label', 'broad_cell_type', 'coarse_region',
               'model_split', 'supervised_eligible']
    extracted = []; offset = 0
    print(json.dumps({'stage': 'streaming_metadata', 'sample_cells': len(indices)}), flush=True)
    for chunk in pd.read_csv(metadata_path, sep='\t', usecols=usecols,
                             dtype=str, keep_default_na=False, chunksize=100000):
        stop = offset + len(chunk)
        selected = indices[np.searchsorted(indices, offset):np.searchsorted(indices, stop)]
        if len(selected):
            subset = chunk.iloc[selected - offset].copy()
            np.testing.assert_array_equal(subset.master_row.astype(np.int64), selected)
            extracted.append(subset)
        offset = stop
    if offset != expected[0]:
        raise ValueError('metadata row count differs from saved embeddings')
    metadata = pd.concat(extracted, ignore_index=True)
    np.testing.assert_array_equal(metadata.master_row.astype(np.int64), indices)
    metadata.to_csv(tables / 'umap_sample_metadata.tsv', sep='\t', index=False)
    coordinates = metadata[['master_row', 'cell_id']].copy()
    for key, array in arrays.items():
        values = np.asarray(array[indices], dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f'non-finite sampled values: {key}')
        print(json.dumps({'stage': 'fitting_descriptive_UMAP', 'space': key,
                          'sample_cells': len(indices)}), flush=True)
        reducer = umap.UMAP(n_components=2, n_neighbors=30, min_dist=.3,
                            metric='cosine', random_state=args.seed, n_jobs=1)
        coords = reducer.fit_transform(values)
        coordinates[key + '_UMAP1'] = coords[:, 0]
        coordinates[key + '_UMAP2'] = coords[:, 1]
        del values
    coordinates.to_csv(tables / 'umap_sample_coordinates.tsv', sep='\t', index=False)
    top_sources = metadata.dataset.value_counts().head(8).index.tolist()
    source_labels = metadata.dataset.where(metadata.dataset.isin(top_sources),
                                           'Other sources (pooled)')
    groups = [('Harmonized clinical label', metadata.class_label.replace('', 'Unassigned clinical label')),
              ('Broad cell type', metadata.broad_cell_type.replace('', 'Unknown')),
              ('Source dataset (top 8 + pooled others)', source_labels),
              ('Frozen model split', metadata.model_split.replace('', 'Unassigned'))]
    fig, axes = plt.subplots(len(groups), len(paths), figsize=(18.5, 21), squeeze=False)
    keys = list(paths)
    titles = ['Frozen E1 expression-weighted readouts', 'E2 after diagnosis CE + donor SupCon']
    for row, (label, assignments) in enumerate(groups):
        categories = sorted(assignments.unique(), key=str)
        cmap = plt.get_cmap('tab20', max(20, len(categories)))
        colors = {category: cmap(i) for i, category in enumerate(categories)}
        for col, key in enumerate(keys):
            ax = axes[row, col]
            for category in categories:
                mask = assignments.eq(category).to_numpy()
                ax.scatter(coordinates.loc[mask, key + '_UMAP1'],
                           coordinates.loc[mask, key + '_UMAP2'],
                           s=2.4, alpha=.65, c=[colors[category]],
                           edgecolors='none', rasterized=True)
            ax.set(title=f'{titles[col]}\nColor: {label}', xlabel='UMAP 1', ylabel='UMAP 2')
            ax.set_xticks([]); ax.set_yticks([])
            if col == 1:
                handles = [Line2D([0], [0], marker='o', color='none',
                                  markerfacecolor=colors[c], markeredgewidth=0,
                                  markersize=5, label=f'{c} (n={assignments.eq(c).sum():,})')
                           for c in categories]
                ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.01, .5),
                          fontsize=7, frameon=False)
    fig.suptitle(f'v0 descriptive cell embedding UMAP | same {len(indices):,} uniformly sampled master rows\n'
                 f'Primary seed {args.seed}; independent UMAP fits; all frozen splits included',
                 fontsize=14, y=.998)
    fig.text(.01, .004,
             'Plots describe the saved representations; they are not held-out performance tests. '
             'Different panels/spaces have independent coordinates; separation is not proof of disease biology.',
             fontsize=8)
    fig.tight_layout(rect=(0, .015, .995, .975))
    image_paths = []
    for suffix in ['png', 'pdf']:
        destination = figures / f'embedding_umap_E1_E2.{suffix}'
        fig.savefig(destination, dpi=180, bbox_inches='tight')
        image_paths.append(str(destination))
    plt.close(fig)
    if identities != {key: identity(path) for key, path in paths.items()}:
        raise ValueError('frozen input embeddings changed during descriptive visualization')
    manifest = {
        'complete': True,
        'created_KST': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
        'purpose': 'descriptive visualization only, no model fitting/selection or performance evaluation',
        'primary_seed': args.seed, 'sample_seed': args.seed,
        'sample_selection': 'uniform random master row sample without replacement, independent of labels/metrics',
        'master_cells': expected[0], 'sampled_cells': len(indices),
        'same_rows_in_both_spaces': True,
        'input_identities': identities,
        'input_hash_note': 'embedding full-file hashes not recomputed; identities checked before/after and original manifests retained',
        'preparation_manifest_sha256': sha(prepared / 'preparation_manifest.json'),
        'run_manifest_sha256': sha(run_dir / 'run_manifest.json'),
        'sample_rows_sha256': sha(tables / 'umap_sample_master_rows.tsv'),
        'UMAP': {'n_neighbors': 30, 'min_dist': .3, 'metric': 'cosine',
                 'random_state': args.seed, 'n_jobs': 1, 'independent_fit_per_space': True},
        'space_definitions': {
            'frozen_E1_readouts': 'saved, unstandardized expression-weighted gene-prior readouts',
            'diagnosis_trained_E2': 'trained E2 embeddings after train-only feature standardization',
            'comparison_scope': 'descriptive full-pipeline representations, not an isolated E2-loss ablation'},
        'versions': {'umap-learn': umap.__version__, 'numpy': np.__version__,
                     'pandas': pd.__version__, 'matplotlib': matplotlib.__version__},
        'sample_counts': {column: {str(k): int(v) for k, v in metadata[column].value_counts(dropna=False).items()}
                          for column in ['class_label', 'diagnosis', 'broad_cell_type', 'model_split', 'dataset']},
        'source_colors': {'top_n': 8, 'named_datasets': top_sources,
                          'other_label': 'Other sources (pooled)'},
        'figures': image_paths,
        'tables': [str(tables / name) for name in ['umap_sample_master_rows.tsv', 'umap_sample_metadata.tsv', 'umap_sample_coordinates.tsv']],
        'limitations': [
            'uniform cell sampling inherits cohort/source/cell-type size imbalance and may omit rare groups',
            'all train/val/test/readout-only cells are included for description; test labels were not used for model selection',
            'UMAP fits are independent; coordinate orientation/scales and 2D distances are not comparable across spaces',
            'clinical label is the harmonized class label, with blank/multi/unknown groups shown as unassigned',
            'source color pools all but the eight largest sampled datasets',
            'visual disease separation cannot establish graph/text effects or remove source confounding'],
        'elapsed_seconds': time.monotonic() - started,
        'GPU_used': False, 'raw_master_opened': False,
        'metadata_streaming_chunk_rows': 100000,
    }
    (output / 'embedding_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'complete': True, 'manifest': str(output / 'embedding_manifest.json'),
                      'sampled_cells': len(indices), 'elapsed_seconds': manifest['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
