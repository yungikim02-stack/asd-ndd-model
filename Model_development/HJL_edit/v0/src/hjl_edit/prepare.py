"""Prepare collaborator v2's exact gene prior plus external disease associations.

Only fixed external knowledge is read here. Patient RNA and diagnosis labels
are handled separately by the original v2 data loader.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile

import numpy as np


PROJECT = Path('/workspace/asd-ndd-model')
BACKUP = Path('/inputs/collaborator-model')
DEFAULT_PRIOR = BACKUP / 'model/v0/inputs'
DEFAULT_DISEASES = PROJECT / 'Model_development/v1/assets/disease_prior_20261201'
DEFAULT_CHECKPOINT = PROJECT / 'LLM_pilot/assets/LangCell/ckpt'
DEFAULT_TOKENIZER = PROJECT / 'LLM_pilot/assets/LangCell/tokenizer'
DISEASE_LABELS = ('ASD', 'Dup15q')
NEW_RELATIONS = (
    ('disease_gene_association', 'has an external human genetic association with this gene'),
    ('gene_disease_association', 'has an external human genetic association with this disease'),
)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _record(path):
    path = Path(path).resolve()
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': _sha(path)}


def _read_tsv(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def _write_tsv(path, fields, rows):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t', extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def _load_npz(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def assemble_knowledge(genes, graph, gene_text_payload, disease_nodes, disease_edges,
                       disease_text, additional_relation_text):
    """Align exact Ensembl IDs and append typed disease→gene/reverse edges.

    Disease indices used by the loss are local (0..D-1), while message-passing
    edges use the joint node order [all genes, all diseases].
    """
    genes = tuple(map(str, genes))
    if not genes or len(genes) != len(set(genes)):
        raise ValueError('canonical genes must be nonempty and unique')
    if tuple(map(str, graph['genes'])) != genes:
        raise ValueError('original graph gene order differs from genes.txt')
    gene_index = {gene: index for index, gene in enumerate(genes)}
    nodes = list(disease_nodes)
    labels = tuple(str(row['class_label']) for row in nodes)
    if not nodes or len(set(labels)) != len(labels):
        raise ValueError('disease labels must be nonempty and unique')
    if any(not row.get('disease_id') for row in nodes):
        raise ValueError('each selected disease needs an external ontology ID')
    label_index = {label: index for index, label in enumerate(labels)}
    disease_text = np.asarray(disease_text, dtype=np.float32)
    if disease_text.ndim != 2 or disease_text.shape[0] != len(nodes):
        raise ValueError('disease embeddings must match the selected disease order')
    dimension = disease_text.shape[1]

    text_ids = tuple(map(str, gene_text_payload['genes']))
    text_values = np.asarray(gene_text_payload['emb'], dtype=np.float32)
    if len(set(text_ids)) != len(text_ids) or not set(text_ids).issubset(gene_index):
        raise ValueError('gene text IDs must be unique canonical gene IDs')
    if text_values.shape != (len(text_ids), dimension):
        raise ValueError('gene and disease text embedding dimensions differ')
    aligned = np.zeros((len(genes), dimension), dtype=np.float32)
    has_text = np.zeros(len(genes), dtype=bool)
    positions = np.asarray([gene_index[gene] for gene in text_ids], dtype=np.int64)
    aligned[positions] = text_values
    has_text[positions] = True

    original_rel_names = tuple(map(str, graph['rel_names']))
    if tuple(map(str, gene_text_payload['rel_names'])) != original_rel_names:
        raise ValueError('graph and text relation order differ')
    original_rel_text = np.asarray(gene_text_payload['rel_emb'], dtype=np.float32)
    extra = np.asarray(additional_relation_text, dtype=np.float32)
    if original_rel_text.shape != (len(original_rel_names), dimension) or extra.shape != (2, dimension):
        raise ValueError('relation text embedding shape mismatch')
    relation_count = len(original_rel_names)

    src = np.asarray(graph['src'], dtype=np.int64)
    dst = np.asarray(graph['dst'], dtype=np.int64)
    etype = np.asarray(graph['etype'], dtype=np.int64)
    weight = np.asarray(graph['weight'], dtype=np.float32)
    if not (src.ndim == 1 and src.shape == dst.shape == etype.shape == weight.shape):
        raise ValueError('original graph arrays must have equal one-dimensional shapes')
    if src.size and (min(src.min(), dst.min(), etype.min()) < 0 or
                     max(src.max(), dst.max()) >= len(genes) or etype.max() >= relation_count):
        raise ValueError('original graph endpoint or relation is outside its declared universe')
    if not np.isfinite(weight).all() or (weight <= 0).any():
        raise ValueError('original graph weights must be finite and positive')

    # Existing external associations are canonicalized by exact typed IDs.
    # Duplicate source evidence is merged by its original maximum score.
    selected = {}
    for row in disease_edges:
        if row['class_label'] not in label_index or row['gene_id'] not in gene_index:
            continue
        disease = label_index[row['class_label']]
        if row.get('disease_id') != nodes[disease]['disease_id']:
            raise ValueError('association ontology ID disagrees with its disease node')
        value = float(row['weight'])
        if not np.isfinite(value) or value <= 0:
            raise ValueError('disease association weights must be finite and positive')
        key = disease, gene_index[row['gene_id']]
        if key not in selected or value > selected[key][0]:
            selected[key] = value, dict(row)
    pairs = sorted(selected)
    if not pairs or {disease for disease, _ in pairs} != set(range(len(nodes))):
        raise ValueError('every selected disease must have retained external gene associations')
    dg_disease = np.asarray([disease for disease, _ in pairs], dtype=np.int64)
    dg_gene = np.asarray([gene for _, gene in pairs], dtype=np.int64)
    dg_weight = np.asarray([selected[pair][0] for pair in pairs], dtype=np.float32)
    disease_joint = dg_disease + len(genes)
    count = len(pairs)
    arrays = {
        'genes': np.asarray(genes, dtype=str),
        'gene_text': aligned,
        'gene_has_text': has_text,
        'disease_text': disease_text,
        'disease_labels': np.asarray(labels, dtype=str),
        'disease_ids': np.asarray([row['disease_id'] for row in nodes], dtype=str),
        'src': np.concatenate((src, disease_joint, dg_gene)),
        'dst': np.concatenate((dst, dg_gene, disease_joint)),
        'etype': np.concatenate((etype, np.full(count, relation_count, dtype=np.int64),
                                 np.full(count, relation_count + 1, dtype=np.int64))),
        'weight': np.concatenate((weight, dg_weight, dg_weight)),
        'rel_text': np.concatenate((original_rel_text, extra), axis=0),
        'rel_names': np.asarray(original_rel_names + tuple(name for name, _ in NEW_RELATIONS), dtype=str),
        'dg_disease': dg_disease,
        'dg_gene': dg_gene,
        'dg_weight': dg_weight,
        'n_rel': np.asarray(relation_count + 2, dtype=np.int64),
        'node_text': np.concatenate((aligned, disease_text), axis=0),
        'node_has_text': np.concatenate((has_text, np.ones(len(nodes), dtype=bool))),
    }
    for name, values in arrays.items():
        if values.dtype.kind == 'f' and not np.isfinite(values).all():
            raise ValueError(f'nonfinite prepared feature or weight: {name}')
    retained_rows = []
    for disease, gene in pairs:
        row = dict(selected[(disease, gene)][1])
        row.update(disease_index=disease, gene_index=gene,
                   graph_disease_index=len(genes) + disease,
                   weight=selected[(disease, gene)][0])
        retained_rows.append(row)
    return arrays, retained_rows


def encode_external_text(root, texts, checkpoint=DEFAULT_CHECKPOINT, tokenizer=DEFAULT_TOKENIZER):
    """Use the exact vendored collaborator v2 CLS→projection256→L2 encoder on CPU."""
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    source = Path(root) / 'vendor/collaborator_v2/scripts/prior/build_text_emb.py'
    spec = importlib.util.spec_from_file_location('hjl_original_text_encoder', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.TOKENIZER = str(Path(tokenizer).resolve())
    tok, model, projection = module.load_encoder(str(Path(checkpoint).resolve()), device='cpu')
    emb, cls, token_counts = module.encode(list(texts), tok, model, projection, device='cpu', batch_size=4)
    if emb.shape != (len(texts), 256) or cls.shape != (len(texts), 768):
        raise ValueError('LangCell did not produce the original v2 feature dimensions')
    if not np.isfinite(emb).all() or not np.allclose(np.linalg.norm(emb, axis=1), 1, atol=1e-5):
        raise ValueError('LangCell projected embeddings must be finite unit vectors')
    return np.asarray(emb, dtype=np.float32), np.asarray(token_counts, dtype=np.int64)


def prepare_knowledge(root, *, prior_inputs=DEFAULT_PRIOR, disease_assets=DEFAULT_DISEASES,
                      checkpoint=DEFAULT_CHECKPOINT, tokenizer=DEFAULT_TOKENIZER, force=False):
    root = Path(root).resolve()
    output = root / 'assets'
    output.mkdir(parents=True, exist_ok=True)
    prior_inputs, disease_assets = Path(prior_inputs), Path(disease_assets)
    checkpoint, tokenizer = Path(checkpoint), Path(tokenizer)
    encoder_source = root / 'vendor/collaborator_v2/scripts/prior/build_text_emb.py'
    paths = {
        'genes': prior_inputs / 'genes.txt',
        'original_graph': prior_inputs / 'graph.npz',
        'original_gene_text': prior_inputs / 'text_emb_strip.npz',
        'external_disease_nodes': disease_assets / 'disease_nodes.tsv',
        'external_disease_edges': disease_assets / 'disease_gene_edges.tsv',
        'original_encoder_code': encoder_source,
        'langcell_config': checkpoint / 'text_bert/config.json',
        'langcell_weights': checkpoint / 'text_bert/pytorch_model.bin',
        'langcell_projection': checkpoint / 'text_proj.bin',
        'tokenizer_vocabulary': tokenizer / 'vocab.txt',
        'tokenizer_config': tokenizer / 'tokenizer_config.json',
        'tokenizer_special_tokens': tokenizer / 'special_tokens_map.json',
        'tokenizer_added_tokens': tokenizer / 'added_tokens.json',
    }
    print(json.dumps({'stage': 'hashing_knowledge_sources', 'source_count': len(paths)}), flush=True)
    sources = {key: _record(path) for key, path in paths.items()}
    manifest_path = output / 'knowledge_manifest.json'
    if manifest_path.exists() and not force:
        previous = json.loads(manifest_path.read_text())
        if previous.get('sources') != sources or previous.get('disease_labels') != list(DISEASE_LABELS):
            raise ValueError('prepared knowledge sources changed; choose a new output or explicitly force rebuild')
        if previous.get('preparation_code_sha256') != _sha(__file__):
            raise ValueError('knowledge preparation code changed; explicitly force rebuild')
        for name, record in previous['outputs'].items():
            if _sha(output / name) != record['sha256']:
                raise ValueError(f'prepared knowledge output changed: {name}')
        print(json.dumps({'stage': 'knowledge_cache_verified', 'arrays': previous['shapes']}), flush=True)
        return previous

    genes = tuple(line.strip() for line in paths['genes'].read_text().splitlines() if line.strip())
    if len(genes) != 3000:
        raise ValueError('collaborator v2 production knowledge must retain exactly the original 3000 genes')
    all_nodes = {row['class_label']: row for row in _read_tsv(paths['external_disease_nodes'])}
    selected_nodes = [all_nodes[label] for label in DISEASE_LABELS]
    descriptions = [row['description'] for row in selected_nodes]
    relation_descriptions = [description for _, description in NEW_RELATIONS]
    print(json.dumps({'stage': 'encoding_external_disease_and_relation_text', 'device': 'cpu',
                      'disease_labels': DISEASE_LABELS, 'text_count': len(descriptions) + 2}), flush=True)
    embeddings, tokens = encode_external_text(root, descriptions + relation_descriptions, checkpoint, tokenizer)
    arrays, retained = assemble_knowledge(
        genes, _load_npz(paths['original_graph']), _load_npz(paths['original_gene_text']),
        selected_nodes, _read_tsv(paths['external_disease_edges']), embeddings[:len(selected_nodes)],
        embeddings[len(selected_nodes):])

    # Preserve all source evidence fields in the readable, exact-gene-filtered table.
    edge_fields = ['disease_index', 'gene_index', 'graph_disease_index', 'class_label',
                   'disease_id', 'gene_id', 'weight', 'relation', 'datasource_scores', 'raw_response']
    _write_tsv(output / 'disease_gene_edges.tsv', edge_fields, retained)
    node_rows = []
    for index, row in enumerate(selected_nodes):
        node_rows.append(dict(row, disease_index=index, graph_node_index=len(genes) + index,
                             text_tokens=int(tokens[index]),
                             retained_gene_associations=int((arrays['dg_disease'] == index).sum())))
    _write_tsv(output / 'disease_nodes.tsv', ['disease_index', 'graph_node_index', 'class_index',
        'class_label', 'disease_id', 'name', 'description', 'source_url', 'mapping_status',
        'mapping_note', 'text_tokens', 'retained_gene_associations'], node_rows)
    with tempfile.NamedTemporaryFile(dir=output, prefix='knowledge.', suffix='.npz', delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(output / 'knowledge.npz')
    finally:
        temporary.unlink(missing_ok=True)
    outputs = {name: _record(output / name) for name in
               ('knowledge.npz', 'disease_nodes.tsv', 'disease_gene_edges.tsv')}
    manifest = {
        'schema_version': 1, 'complete': True, 'sources': sources, 'outputs': outputs,
        'preparation_code_sha256': _sha(__file__),
        'disease_labels': list(DISEASE_LABELS),
        'genes': len(genes), 'diseases': len(selected_nodes),
        'node_order': 'all 3000 genes in original genes.txt order, then ASD, Dup15q',
        'gene_text_present': int(arrays['gene_has_text'].sum()),
        'gene_text_missing': int((~arrays['gene_has_text']).sum()),
        'original_gene_graph_edges': int(len(arrays['src']) - 2 * len(retained)),
        'disease_gene_associations': len(retained),
        'association_counts': {label: int((arrays['dg_disease'] == index).sum())
                               for index, label in enumerate(DISEASE_LABELS)},
        'total_message_passing_edges': len(arrays['src']), 'relation_types': arrays['rel_names'].tolist(),
        'shapes': {name: list(values.shape) for name, values in arrays.items()},
        'dtypes': {name: str(values.dtype) for name, values in arrays.items()},
        'text_encoder': 'Frozen original collaborator v2 LangCell text encoder; CLS → learned-pretrained text_proj256 → L2',
        'new_texts': descriptions + relation_descriptions,
        'new_text_token_counts': tokens.tolist(), 'text_encoding_device': 'cpu',
        'external_association_scope': 'Existing Open Targets snapshot: direct disease ontology associations, original human genetics/curated source whitelist',
        'gene_mapping': 'Exact unchanged Ensembl IDs only; no symbol aliases or patient-derived graph edges',
        'weight_policy': 'Retain original positive source score; max only for duplicate typed disease-gene IDs',
        'message_passing': 'Original GG edges unchanged; append disease→gene relation and a distinct gene→disease inverse relation',
        'negative_policy': 'Unobserved disease-gene associations are contrastive candidates, not experimentally confirmed biological negatives',
        'control_node': False, 'patient_expression_used': False, 'patient_diagnosis_used': False,
    }
    _atomic_json(manifest_path, manifest)
    print(json.dumps({'stage': 'knowledge_ready', 'genes': len(genes), 'diseases': len(selected_nodes),
                      'associations': manifest['association_counts'],
                      'message_passing_edges': manifest['total_message_passing_edges']}), flush=True)
    return manifest
