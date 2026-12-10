"""External-only knowledge for an iPSC-selected, freshly initialized HJL v2.

No brain RNA, HJL checkpoint, learned prior export or v3 readout is loaded.
Gene IDs/order come exclusively from the iPSC training-gene selection table.
"""
from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path('/workspace/asd-ndd-model')
MODEL_ROOT = PROJECT / 'Model_development'
GENE_SUMMARIES = PROJECT / 'LLM_pilot/assets/GenePT/official/NCBI_UniProt_summary_of_genes.json'
MAP_SOURCE = MODEL_ROOT / 'v0/archive/initial_prototype_20261126/assets/mapkg_20261126/source/GENE-GENE_filtered_by_existing_genes.csv'
MAP_SOURCE_SHA256 = '742bbd685f1100e9168e4e6df75171b8a9917561d71e46d640908b1c16a2fd95'
DISEASE_ASSETS = MODEL_ROOT / 'v1/assets/disease_prior_20261201'
LANGCELL = PROJECT / 'LLM_pilot/assets/LangCell'
ENCODER_CODE = MODEL_ROOT / 'HJL_edit/v2/vendor/collaborator_v2/scripts/prior/build_text_emb.py'
GPU_UUID = 'GPU-00000000-0000-4000-8000-000000000002'
SCZ_ID = 'MONDO_0005090'
RELATIONS = [
    ('ppi', 'physically interacts with'),
    ('tf_act', 'activates transcription of'),
    ('tf_act_rev', 'is transcriptionally activated by'),
    ('tf_rep', 'represses transcription of'),
    ('tf_rep_rev', 'is transcriptionally repressed by'),
    ('tf_unk', 'regulates transcription of'),
    ('tf_unk_rev', 'is transcriptionally regulated by'),
    ('disease_gene_association', 'has an external human genetic association with this gene'),
    ('gene_disease_association', 'has an external human genetic association with this disease'),
]


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def record(path):
    path = Path(path).resolve()
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def read_tsv(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def write_tsv(path, fields, rows):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t', extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def parse_map_weight(relation):
    suffix = re.fullmatch(r'(.*?)\s*\(with confidence:\s*([^()]+)\)', relation.strip())
    inside = re.fullmatch(r'encodes a protein that engages with high confidence \(([^()]+)\) in a protein–protein interaction with the protein encoded by', relation.strip())
    allowed = {'is in the same protein complex or physically associated with', 'directly interacts with', 'colocalizes with'}
    if suffix and suffix.group(1).strip() in allowed:
        weight = float(suffix.group(2))
    elif inside:
        weight = float(inside.group(1))
    else:
        raise ValueError(f'Unrecognized external MAP physical-interaction relation: {relation}')
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError('MAP source confidence is outside [0,1]')
    return weight


def map_ppi(genes, source=MAP_SOURCE):
    """Induce from the complete public source, not a brain-selected graph."""
    index = {gene: number for number, gene in enumerate(genes)}
    pairs = {}; counts = {'raw_source_rows': 0, 'retained_positive_records': 0, 'self_records_omitted': 0, 'zero_confidence_omitted': 0}
    with Path(source).open(newline='') as handle:
        for row in csv.DictReader(handle):
            counts['raw_source_rows'] += 1
            first, second = row['Gene stable ID 1'], row['Gene stable ID 2']
            # Parse every source row so malformed evidence cannot be hidden by
            # the selected-gene intersection.
            weight = parse_map_weight(row['relation'])
            if first not in index or second not in index:
                continue
            if first == second:
                counts['self_records_omitted'] += 1; continue
            if weight == 0:
                counts['zero_confidence_omitted'] += 1; continue
            pair = tuple(sorted((index[first], index[second])))
            pairs[pair] = max(weight, pairs.get(pair, 0.))
            counts['retained_positive_records'] += 1
    counts['unique_undirected_pairs'] = len(pairs)
    return pairs, counts


def truth(value):
    text = str(value).strip().lower()
    if text in ('1', 'true', 'yes'): return True
    if text in ('0', 'false', 'no', ''): return False
    raise ValueError(f'Unexpected external boolean: {value}')


def collectri_tf(selected, source):
    """Exact selected-symbol matches; conflicting sign evidence stays unknown."""
    symbol_to_index = {}
    for number, row in enumerate(selected):
        symbol = row['source_symbol']
        if symbol in symbol_to_index:
            raise ValueError('Selected source symbols must be unambiguous')
        symbol_to_index[symbol] = number
    pairs = {}; counts = {'raw_source_rows': 0, 'retained_source_rows': 0}
    if source is None:
        return [], {**counts, 'status': 'unavailable_no_TF_edges_added'}
    with Path(source).open(newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        required = {'source_genesymbol', 'target_genesymbol', 'is_stimulation', 'is_inhibition', 'sources'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('CollecTRI source schema is incomplete')
        for row in reader:
            counts['raw_source_rows'] += 1
            if 'CollecTRI' not in row['sources'].split(';'):
                continue
            if 'is_directed' in row and not truth(row['is_directed']):
                continue
            first, second = row['source_genesymbol'], row['target_genesymbol']
            if first not in symbol_to_index or second not in symbol_to_index or first == second:
                continue
            pair = symbol_to_index[first], symbol_to_index[second]
            previous = pairs.get(pair, (False, False))
            pairs[pair] = (previous[0] or truth(row['is_stimulation']), previous[1] or truth(row['is_inhibition']))
            counts['retained_source_rows'] += 1
    rows = []
    for (first, second), (stimulation, inhibition) in sorted(pairs.items()):
        relation = 1 if stimulation and not inhibition else 3 if inhibition and not stimulation else 5
        rows.append((first, second, relation, 1.))
    counts.update(unique_directed_TF_pairs=len(rows), act=sum(row[2] == 1 for row in rows), rep=sum(row[2] == 3 for row in rows), unk=sum(row[2] == 5 for row in rows))
    return rows, counts


def scz_associations(genes, assets=DISEASE_ASSETS):
    assets = Path(assets)
    nodes = [row for row in read_tsv(assets / 'disease_nodes.tsv') if row['class_label'] == 'SCZ']
    if len(nodes) != 1 or nodes[0]['disease_id'] != SCZ_ID or not nodes[0]['description'].strip():
        raise ValueError('SCZ must have its own exact external ontology node and text')
    allowed = set(json.loads((assets / 'manifest.json').read_text())['allowed_datasources'])
    index = {gene: number for number, gene in enumerate(genes)}
    pairs = {}; total = 0
    for row in read_tsv(assets / 'disease_gene_edges.tsv'):
        if row['class_label'] != 'SCZ': continue
        total += 1
        if row['disease_id'] != SCZ_ID:
            raise ValueError('SCZ association ontology mismatch')
        if row['gene_id'] not in index: continue
        sources = json.loads(row['datasource_scores'])
        if not sources or any(item['id'] not in allowed for item in sources):
            raise ValueError('SCZ edge includes a non-whitelisted external datasource')
        weight = float(row['weight'])
        if not math.isfinite(weight) or not 0 < weight <= 1:
            raise ValueError('SCZ association score must be finite and positive')
        number = index[row['gene_id']]
        if number not in pairs or weight > float(pairs[number]['weight']):
            pairs[number] = {**row, 'gene_index': number, 'disease_index': 0}
    if not 0 < len(pairs) < len(genes):
        raise ValueError('SCZ must retain positives and unlinked candidates in the selected iPSC genes')
    return nodes[0], [pairs[number] for number in sorted(pairs)], {'external_SCZ_associations': total, 'retained_SCZ_associations': len(pairs), 'allowed_datasources': sorted(allowed)}


def import_original_encoder():
    spec = importlib.util.spec_from_file_location('ipsc_frozen_langcell_encoder', ENCODER_CODE)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.TOKENIZER = str(LANGCELL / 'tokenizer')
    return module


def gene_descriptions(selected, summaries, strip_disease):
    rows = []
    for row in selected:
        symbol = row['source_symbol']
        original = summaries.get(symbol, '')
        if not isinstance(original, str): raise ValueError('GenePT summary must be a string')
        cleaned, removed = strip_disease(original)
        identifier = f'Gene Symbol {symbol}'
        functional = cleaned.strip()
        if functional.startswith(identifier): functional = functional[len(identifier):].strip(' .;')
        available = bool(functional)
        rows.append({'selected_index': len(rows), 'gene_id': row['gene_id'], 'symbol': symbol,
                     'description_available': available, 'external_summary': original,
                     'text': cleaned.strip() if available else '', 'disease_sentences_removed': removed})
    return rows


def assemble(genes, gene_text, has_text, disease_text, relation_text, ppi, tf, scz_rows):
    genes = list(genes); n = len(genes)
    if len(set(genes)) != n or gene_text.shape != (n, 256) or has_text.shape != (n,):
        raise ValueError('Selected-gene order/feature schema mismatch')
    if disease_text.shape != (1, 256) or relation_text.shape != (9, 256):
        raise ValueError('SCZ/relation LangCell feature schema mismatch')
    records = []
    for (first, second), weight in sorted(ppi.items()):
        records += [(first, second, 0, weight), (second, first, 0, weight)]
    for first, second, relation, weight in tf:
        records += [(first, second, relation, weight), (second, first, relation + 1, weight)]
    dg = np.asarray([row['gene_index'] for row in scz_rows], dtype=np.int64)
    dg_weight = np.asarray([float(row['weight']) for row in scz_rows], dtype=np.float32)
    for gene, weight in zip(dg, dg_weight):
        records += [(n, int(gene), 7, float(weight)), (int(gene), n, 8, float(weight))]
    arrays = np.asarray(records, dtype=np.float64)
    result = {'genes': np.asarray(genes, dtype=str), 'gene_text': np.asarray(gene_text, np.float32),
              'gene_has_text': has_text.astype(bool), 'disease_text': np.asarray(disease_text, np.float32),
              'disease_labels': np.asarray(['SCZ']), 'disease_ids': np.asarray([SCZ_ID]),
              'src': arrays[:, 0].astype(np.int64), 'dst': arrays[:, 1].astype(np.int64),
              'etype': arrays[:, 2].astype(np.int64), 'weight': arrays[:, 3].astype(np.float32),
              'rel_text': np.asarray(relation_text, np.float32), 'rel_names': np.asarray([name for name, _ in RELATIONS]),
              'n_rel': np.asarray(9, np.int64), 'dg_gene': dg, 'dg_disease': np.zeros(len(dg), np.int64), 'dg_weight': dg_weight,
              'node_text': np.concatenate((gene_text, disease_text)).astype(np.float32),
              'node_has_text': np.r_[has_text, True].astype(bool)}
    if any(not np.isfinite(value).all() for value in result.values() if value.dtype.kind == 'f'):
        raise ValueError('External knowledge contains nonfinite values')
    return result


def prepare(root=ROOT, *, device='cuda:0', batch_size=16, allow_missing_tf=False):
    root = Path(root).resolve(); assets = root / 'assets'; assets.mkdir(parents=True, exist_ok=True)
    status = assets / 'knowledge_progress.json'
    def progress(stage, **facts):
        write_json(status, {'stage': stage, 'complete': False, 'pid': os.getpid(), 'updated_KST': now(), **facts})
    selected_path = root / 'data/selected_genes.tsv'
    selected = read_tsv(selected_path)
    genes = [row['gene_id'] for row in selected]
    if len(genes) != 3000 or len(set(genes)) != 3000:
        raise ValueError('Expected exactly 3000 unique iPSC train-selected Ensembl genes')
    if any(re.fullmatch(r'ENSG[0-9]{11}', gene) is None for gene in genes):
        raise ValueError('Only exact stable human Ensembl IDs are eligible for external knowledge')
    if sha(MAP_SOURCE) != MAP_SOURCE_SHA256:
        raise ValueError('Pinned universal MAP-KG physical-interaction source changed')
    progress('building_external_graph', genes=len(genes))
    ppi, ppi_counts = map_ppi(genes)
    tf_path = assets / 'raw/collectri_omnipath_human.tsv'
    if not tf_path.exists() and not allow_missing_tf:
        raise FileNotFoundError('Official CollecTRI snapshot not downloaded; use explicit --allow-missing-tf only if unavailable')
    tf, tf_counts = collectri_tf(selected, tf_path if tf_path.exists() else None)
    disease, scz_rows, scz_counts = scz_associations(genes)
    module = import_original_encoder()
    summaries = json.loads(GENE_SUMMARIES.read_text())
    descriptions = gene_descriptions(selected, summaries, module.strip_disease)
    have = np.asarray([row['description_available'] for row in descriptions], dtype=bool)
    texts = [row['text'] for row in descriptions if row['description_available']] + [disease['description']] + [text for _, text in RELATIONS]
    sources = [selected_path, GENE_SUMMARIES, MAP_SOURCE, DISEASE_ASSETS / 'disease_nodes.tsv', DISEASE_ASSETS / 'disease_gene_edges.tsv', DISEASE_ASSETS / 'manifest.json', ENCODER_CODE,
               LANGCELL / 'ckpt/text_bert/config.json', LANGCELL / 'ckpt/text_bert/pytorch_model.bin', LANGCELL / 'ckpt/text_proj.bin', LANGCELL / 'tokenizer/vocab.txt', Path(__file__), root / 'scripts/02_prepare_knowledge.py']
    if tf_path.exists(): sources += [tf_path, assets / 'raw/collectri_source.json']
    identity = {'sources': [record(path) for path in sources], 'genes_sha256_newline': hashlib.sha256(('\n'.join(genes)+'\n').encode()).hexdigest(),
                'text_policy': 'exact GenePT symbol match; original HJL disease-sentence stripping; no identifier-only embeddings',
                'encoder': 'frozen official LangCell CLS768 -> pretrained text_proj256 -> L2; no HJL weights',
                'no_brain_RNA_or_trained_HJL_weights_read': True}
    identity_sha = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    manifest_path = assets / 'knowledge_manifest.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous['identity_sha256'] != identity_sha:
            raise ValueError('Knowledge inputs changed; use a fresh experiment rather than overwriting frozen assets')
        for name, expected in previous['outputs'].items():
            if sha(assets / name) != expected: raise ValueError(f'Completed knowledge asset changed: {name}')
        progress('complete', complete=True, retained_SCZ_genes=len(scz_rows)); return previous
    write_tsv(assets / 'gene_descriptions.tsv', list(descriptions[0]), descriptions)
    write_tsv(assets / 'disease_nodes.tsv', list(disease), [disease])
    write_tsv(assets / 'disease_gene_edges.tsv', list(scz_rows[0]), scz_rows)
    progress('encoding_frozen_external_text', total_texts=len(texts), completed_texts=0)
    import torch
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    if device.startswith('cuda'):
        if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID or not torch.cuda.is_available():
            raise RuntimeError('Select physical GPU1 UUID before importing torch')
        torch.cuda.set_per_process_memory_fraction(.2, 0)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    tokenizer, encoder, projection = module.load_encoder(str(LANGCELL / 'ckpt'), device=device)
    for component in (encoder, projection):
        for parameter in component.parameters(): parameter.requires_grad_(False)
    vectors = []; token_counts = []; started = time.monotonic()
    for begin in range(0, len(texts), batch_size):
        emb, _, counts = module.encode(texts[begin:begin+batch_size], tokenizer, encoder, projection, device=device, batch_size=batch_size)
        vectors.append(emb); token_counts.extend(counts.tolist())
        progress('encoding_frozen_external_text', completed_texts=min(begin+batch_size,len(texts)),total_texts=len(texts),elapsed_seconds=time.monotonic()-started)
    vectors = np.concatenate(vectors).astype(np.float32)
    if vectors.shape != (len(texts), 256) or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-5):
        raise ValueError('Frozen LangCell outputs must be finite unit 256-vectors')
    gene_text = np.zeros((len(genes),256),np.float32); gene_text[have] = vectors[:int(have.sum())]
    disease_text = vectors[int(have.sum()):int(have.sum())+1]; relation_text = vectors[-9:]
    knowledge = assemble(genes,gene_text,have,disease_text,relation_text,ppi,tf,scz_rows)
    target = assets / 'knowledge.npz'; temporary = assets / 'knowledge.partial.npz'
    np.savez_compressed(temporary,**knowledge); temporary.replace(target)
    np.savez_compressed(assets / 'frozen_text_features.npz', genes=np.asarray(genes),emb=gene_text,has_text=have,disease_text=disease_text,rel_emb=relation_text,token_counts=np.asarray(token_counts,np.int64))
    manifest = {'complete': True,'completed_KST':now(),'identity_sha256':identity_sha,**identity,
                'encoder_runtime':{'python':sys.executable,'torch':str(torch.__version__),'numpy':np.__version__,
                    'transformers':__import__('transformers').__version__,'device':device,'physical_gpu_uuid':GPU_UUID if device.startswith('cuda') else None,
                    'dtype':'float32','autocast':False,'TF32':False,'all_encoder_parameters_frozen':True,'batch_size':batch_size},
                'gene_count':len(genes),'gene_text_available':int(have.sum()),'gene_text_missing':int((~have).sum()),
                'SCZ_ontology':disease,'PPI':ppi_counts,'TF':tf_counts,'DG':scz_counts,
                'source_scope':'External human gene descriptions, physical interactions, transcription-factor regulation and direct SCZ genetic associations only',
                'PPI_policy':'Complete pinned public MAP-KG physical interactions induced directly on iPSC train-selected genes; canonical maximum positive source confidence, reciprocal graph entries',
                'TF_policy':'Official human OmniPath collectri dataset; exact CollecTRI resource token and selected source-symbol matches; integrated stimulation/inhibition flags, conflicting signs unknown; unit weights are not confidence probabilities',
                'DG_policy':'Direct exact SCZ ontology associations from the cached Open Targets genetic/curated datasource whitelist; no patient RNA or disease labels construct edges',
                'no_patient_expression_or_diagnosis_in_knowledge':True,'brain_trained_weights_reused':False,
                'pretrained_text_encoder_reused':True,'new_HJL_trainable_parameters_initialized_by_training_workflow':True,
                'shapes':{key:list(value.shape) for key,value in knowledge.items()},
                'outputs':{name:sha(assets/name) for name in ['knowledge.npz','frozen_text_features.npz','gene_descriptions.tsv','disease_nodes.tsv','disease_gene_edges.tsv']}}
    write_json(manifest_path,manifest); progress('complete',complete=True,retained_SCZ_genes=len(scz_rows),knowledge=str(target)); return manifest
