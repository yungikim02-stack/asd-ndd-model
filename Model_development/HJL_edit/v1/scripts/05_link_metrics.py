#!/usr/bin/env python3
"""Supplemental training-link AUROC/AP for one frozen HJL model, on CPU."""
from pathlib import Path
import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=('v0', 'v1'), required=True)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import numpy as np
    import torch
    from torch.nn import functional as F
    from sklearn.metrics import average_precision_score, roc_auc_score

    root = ROOT.parent / args.kind
    configuration = root / 'configs' / f'{args.kind}_transformer_raw.json'
    settings = read(configuration)
    output = root / settings['output']
    while not (output / 'metrics.json').exists():
        if not args.wait:
            raise FileNotFoundError('The frozen model has not completed')
        status = root / settings['report'] / 'status.json'
        if status.exists() and read(status).get('stage') == 'failed':
            raise RuntimeError(read(status).get('error'))
        time.sleep(15)
    if not read(output / 'metrics.json').get('complete'):
        raise ValueError('Frozen-model metrics are not complete')
    torch.set_num_threads(4)
    sys.path.insert(0, str(root / 'src'))
    workflow = importlib.import_module('hjl_edit.workflow' if args.kind == 'v0' else 'hjl_v1.workflow')
    workflow.activate_vendor()
    checkpoint_path = output / 'best.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state = checkpoint['model']
    data = SimpleNamespace(cell_type=np.arange(state['cls_head.weight'].shape[0]),
        region=np.arange(state['cond.region.weight'].shape[0]),
        species=np.arange(state['cond.species.weight'].shape[0]),
        dataset=np.arange(state['cond.dataset.weight'].shape[0]))
    knowledge_path = root / settings['knowledge']
    with np.load(knowledge_path, allow_pickle=False) as archive:
        knowledge = {name: archive[name] for name in archive.files}
    model = workflow.build_model(settings, knowledge, data, 'cpu')
    model.load_state_dict(state, strict=True)
    model.eval()
    with torch.no_grad():
        joint = model.prior.forward_joint()
        if args.kind == 'v0':
            objective = model.dg_objective
            relation = objective.relation_projector(objective.relation_text).expand(objective.n_diseases, -1)
            query = objective.query_mlp(torch.cat((joint[objective.n_genes:], relation), dim=-1))
            scores = (F.normalize(query.float(), dim=-1) @ F.normalize(joint[:objective.n_genes].float(), dim=-1).T).numpy()
        else:
            scores = model.graph_objective.disease_gene_scores(joint).numpy()
    targets = np.zeros_like(scores, dtype=bool)
    targets[knowledge['dg_disease'], knowledge['dg_gene']] = True
    per_disease = {}
    for index, name in enumerate(knowledge['disease_labels'].astype(str)):
        y, s = targets[index], scores[index]
        if not np.isfinite(s).all() or not y.any() or y.all():
            raise ValueError('Training-link scores or class support are invalid')
        per_disease[name] = {'AUROC': float(roc_auc_score(y, s)),
            'AP': float(average_precision_score(y, s)), 'positive_genes': int(y.sum()),
            'unobserved_candidates': int((~y).sum()), 'positive_prevalence': float(y.mean())}
    result = {'complete': True, 'model': args.kind, 'evaluation_set': 'training_links',
        'not_held_out_link_prediction': True,
        'definition': 'All 3000 genes ranked by each model source-plus-relation disease query; known external DG training membership is positive.',
        'macro_AUROC': float(np.mean([row['AUROC'] for row in per_disease.values()])),
        'macro_AP': float(np.mean([row['AP'] for row in per_disease.values()])),
        'by_disease': per_disease, 'selected_epoch': checkpoint['epoch'],
        'selected_step': checkpoint['step'], 'device': 'cpu', 'dtype': 'float32',
        'source_sha256': {str(checkpoint_path): sha(checkpoint_path), str(knowledge_path): sha(knowledge_path)}}
    folder = ROOT / 'reports/v0_vs_v1/supplemental'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{args.kind}_training_links.json'
    workflow.save_json(path, result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
