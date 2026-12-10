#!/usr/bin/env python3
"""Encode externally sourced disease descriptions without opening patient data."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
V0 = ROOT.parent / 'v0'
sys.path.insert(0, str(V0 / 'scripts'))
sys.path.insert(0, str(V0 / 'src'))
from prepare_prior import verify_biobert_assets
from biobert_graph_contrastive.priors import encode_descriptions

RELATION_TEXTS = [
    'The proteins encoded by these genes physically interact, associate, or colocalize.',
    'This gene has an externally supported association with this disease. Association does not specify causality or expression direction.',
]


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def encode(assets, *, device='cpu'):
    assets = Path(assets).resolve()
    nodes_path = assets / 'disease_nodes.tsv'
    nodes = pd.read_csv(nodes_path, sep='\t', keep_default_na=False).sort_values('class_index')
    required = {'class_index', 'class_label', 'name', 'description'}
    if not required <= set(nodes) or nodes.class_index.tolist() != list(range(1, 14)):
        raise ValueError('need all thirteen declared non-Control classes in original order')
    if nodes.class_label.duplicated().any() or nodes.name.str.strip().eq('').any():
        raise ValueError('disease class labels and names must be explicit and unique')
    model_path = V0 / 'archive/initial_prototype_20261126/assets/biobert_base_cased_v1_2'
    verified = verify_biobert_assets(model_path)
    texts = [f'{row.name}. {row.description}'.strip() for row in nodes.itertuples(index=False)]
    names = nodes.name.astype(str).tolist()
    identifiers = [f'DISEASE::{value}' for value in nodes.class_label]
    binding = {'disease_nodes_sha256': sha(nodes_path), 'encoder_assets': verified,
        'code_sha256': sha(__file__), 'relation_texts': RELATION_TEXTS,
        'class_indices': nodes.class_index.tolist(), 'class_labels': nodes.class_label.tolist(),
        'patient_data_opened': False, 'raw_description_texts_sha256':
        hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()}
    manifest_path = assets / 'text_features_manifest.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous.get('complete') and previous.get('binding') == binding:
            for name, record in previous['outputs'].items():
                if sha(assets / name) != record['sha256']:
                    raise ValueError('completed text cache bytes changed')
            return previous
        raise ValueError('disease text cache binding changed; preserve original run')
    torch.set_num_threads(2)
    vectors, metadata = encode_descriptions(
        identifiers + [f'NAME::{value}' for value in nodes.class_label] + ['RELATION::GG', 'RELATION::DG'],
        texts + names + RELATION_TEXTS, model_name_or_path=model_path,
        batch_size=16, max_length=256, device=device, local_files_only=True,
        do_lower_case=False,
    )
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or np.any(norms <= 0):
        raise ValueError('nonfinite or zero disease text feature')
    vectors = np.asarray(vectors / norms, dtype=np.float32)
    outputs = {}
    for name, array in [('disease_text_features.npy', vectors[:13]),
                        ('disease_name_features.npy', vectors[13:26]),
                        ('relation_text_features.npy', vectors[26:])]:
        path = assets / name
        temporary = path.with_name(path.name + '.partial')
        with temporary.open('wb') as handle:
            np.save(handle, array, allow_pickle=False)
            handle.flush(); os.fsync(handle.fileno())
        temporary.replace(path)
        outputs[name] = {'shape': list(array.shape), 'dtype': 'float32', 'sha256': sha(path)}
    result = {'complete': True, 'binding': binding, 'outputs': outputs,
        'encoder_metadata': metadata, 'row_L2_normalized': True,
        'disease_name_features_used_in_training': False,
        'alignment_semantics': 'GNN node view vs fixed input description-text view; not name-description alignment'}
    atomic_json(manifest_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=ROOT / 'assets/disease_prior_20261201')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    result = encode(args.assets, device=args.device)
    print(json.dumps({'complete': result['complete'], 'outputs': result['outputs']}))


if __name__ == '__main__':
    main()
