#!/usr/bin/env python3
"""Prepare frozen, separately encoded names and real external attributes.

All writes are confined to v5. The original RNA master is never opened. Existing
20,044 validated functional embeddings are reused, and only 718 source summaries
whose exact canonical ID mapping is recoverable are newly encoded. Symbols or
unresolved IDs are never used to guess a functional assignment.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAME = 'attribute_repair_20261202'


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def atomic_npy(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('wb') as handle:
        np.save(handle, value, allow_pickle=False)
        handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def table(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def write_table(path, rows, columns=None):
    temporary = Path(path).with_name(Path(path).name + '.partial')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or list(rows[0]), delimiter='\t')
        writer.writeheader(); writer.writerows(rows)
        handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def real_attribute(text, name):
    """Reject placeholders and same-name strings; provenance is checked apart."""
    text, name = str(text).strip(), str(name).strip()
    if not text or 'functional description unavailable' in text.lower():
        return False
    clean = lambda v: re.sub(r'\W+', '', v).lower()
    if clean(text) in {clean(name), clean('Gene Symbol ' + name), ''}:
        return False
    without_identifiers = re.sub(r'\bGene ID\s+[A-Za-z0-9:._-]+', '', text, flags=re.I)
    without_identifiers = re.sub(r'\bGene Symbol\s+' + re.escape(name), '',
                                 without_identifiers, flags=re.I)
    if not clean(without_identifiers):
        return False
    return True


def encode_cached(texts, destination, model_path, *, device, batch_size,
                  progress=None, max_length=256):
    """Resume exact row prefixes of a frozen BioBERT cache after interruption."""
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    destination = Path(destination)
    identity = {'texts_sha256': digest(texts), 'rows': len(texts), 'columns': 768,
                'model_path': str(model_path), 'pooling': 'attention_mask_mean_including_special_tokens',
                'max_length': max_length, 'row_L2_normalized': True,
                'frozen': True, 'do_lower_case': False}
    complete_path = destination.with_suffix('.json')
    if complete_path.exists():
        complete = json.loads(complete_path.read_text())
        if complete.get('complete'):
            if complete['identity'] != identity or sha(destination) != complete['sha256']:
                raise ValueError(f'completed text cache identity changed: {destination}')
            return np.load(destination, mmap_mode='r', allow_pickle=False), complete
    if not texts:
        array = np.empty((0, 768), dtype=np.float32)
        atomic_npy(destination, array)
        record = {'complete': True, 'identity': identity, 'sha256': sha(destination)}
        atomic_json(complete_path, record)
        return array, record
    partial = destination.with_name(destination.name + '.partial.npy')
    status_path = destination.with_name(destination.name + '.progress.json')
    start = 0
    if status_path.exists():
        status = json.loads(status_path.read_text())
        if status['identity'] != identity:
            raise ValueError(f'partial text cache identity changed: {destination}')
        start = int(status['completed_rows'])
        values = np.load(partial, mmap_mode='r+', allow_pickle=False)
        if values.shape != (len(texts), 768):
            raise ValueError('partial feature-cache dimensions changed')
    else:
        values = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32,
                                          shape=(len(texts), 768))
        atomic_json(status_path, {'identity': identity, 'completed_rows': 0})
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, do_lower_case=False)
    model = AutoModel.from_pretrained(model_path, local_files_only=True)
    if model.config.hidden_size != 768:
        raise ValueError('expected original 768-dimensional BioBERT')
    model.requires_grad_(False); model.eval(); model.to(device)
    if progress:
        progress('E1_asset_encoding', cache=destination.name, rows_done=start, rows_total=len(texts))
    with torch.inference_mode():
        for offset in range(start, len(texts), batch_size):
            batch = tokenizer(texts[offset:offset + batch_size], padding=True,
                              truncation=True, max_length=max_length, return_tensors='pt')
            batch = {key: value.to(device) for key, value in batch.items()}
            hidden = model(**batch).last_hidden_state
            mask = batch['attention_mask'].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            pooled = torch.nn.functional.normalize(pooled, dim=1)
            result = pooled.cpu().numpy().astype(np.float32, copy=False)
            if not np.isfinite(result).all():
                raise ValueError('BioBERT returned nonfinite vectors')
            end = offset + len(result)
            values[offset:end] = result
            # At most eight name batches are repeated after a hard interruption.
            if end == len(texts) or (end - start) % (batch_size * 8) == 0:
                values.flush()
                atomic_json(status_path, {'identity': identity, 'completed_rows': end,
                                         'updated_KST': now()})
                if progress:
                    progress('E1_asset_encoding', cache=destination.name,
                             rows_done=end, rows_total=len(texts))
    values.flush(); del values
    partial.replace(destination)
    record = {'complete': True, 'identity': identity, 'sha256': sha(destination),
              'torch_version': torch.__version__, 'transformers_version': transformers.__version__,
              'device': str(device), 'created_KST': now()}
    atomic_json(complete_path, record)
    status_path.unlink(missing_ok=True)
    del model, tokenizer
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return np.load(destination, mmap_mode='r', allow_pickle=False), record


def prepare(root=ROOT, *, device='cpu', progress=None, ms_definition_path=None):
    root = Path(root).resolve()
    if root.name != 'v5':
        raise ValueError('v5 assets may only be written under the v5 version root')
    output = root / 'assets' / NAME
    output.mkdir(parents=True, exist_ok=True)
    project = root.parent.parent
    v0, v1 = root.parent / 'v0', root.parent / 'v1'
    source_nodes = v0 / 'assets/full_master_prior_20261126/nodes.tsv'
    source_features = v0 / 'assets/text_encoder_controls_20261130/biobert/harmonized_features.npy'
    source_feature_manifest = source_features.with_name('harmonized_features_manifest.json')
    source_diseases = v1 / 'assets/disease_prior_20261201/disease_nodes.tsv'
    source_disease_names = source_diseases.with_name('disease_name_features.npy')
    summaries_path = project / 'LLM_pilot/assets/GenePT/official/NCBI_UniProt_summary_of_genes.json'
    reference_path = project / 'Data/metadata/frozen_gene_reference_20261126.json'
    model_path = v0 / 'archive/initial_prototype_20261126/assets/biobert_base_cased_v1_2'
    ms_definition_path = Path(ms_definition_path) if ms_definition_path else output / 'ms_definition_source.json'
    sources = {'original_nodes': source_nodes, 'original_function_features': source_features,
               'original_function_manifest': source_feature_manifest,
               'original_diseases': source_diseases, 'original_disease_names': source_disease_names,
               'gene_summaries': summaries_path, 'gene_reference': reference_path,
               'GG': v0 / 'assets/full_master_prior_20261126/edges.tsv',
               'DG': v1 / 'assets/disease_prior_20261201/disease_gene_edges.tsv',
               'preparation_code': Path(__file__).resolve()}
    if ms_definition_path.exists():
        sources['MS_definition'] = ms_definition_path
    source_identity = {key: {'path': str(path), 'sha256': sha(path)} for key, path in sources.items()}
    binding = {'sources': source_identity, 'nodes': 78414, 'diseases': 13,
               'pooling': 'attention_mask_mean_including_special_tokens', 'max_length': 256,
               'frozen_BioBERT': True, 'canonical_representation': 'name_path',
               'recovery_policy': 'only exact canonical ENSG with unique frozen symbol-to-ID mapping',
               'patient_RNA_or_individual_labels_opened': False}
    manifest_path = output / 'asset_manifest.json'
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing.get('complete'):
            if existing['binding'] != binding:
                raise ValueError('completed v5 assets differ from current sources/code; preserve provenance')
            for filename, record in existing['files'].items():
                if sha(output / filename) != record['sha256']:
                    raise ValueError(f'completed v5 asset changed: {filename}')
            return existing
    atomic_json(output / 'preparation_identity.json', binding)
    sys.path.insert(0, str(v0 / 'scripts'))
    from prepare_prior import verify_biobert_assets
    biobert_provenance = verify_biobert_assets(model_path)
    import torch
    torch.set_num_threads(4)
    original = table(source_nodes)
    if len(original) != 78414 or len({r['gene_id'] for r in original}) != 78414:
        raise ValueError('original full-master gene universe changed')
    genes = [row['gene_id'] for row in original]
    # Match the original v3/master order convention: separators, no terminal LF.
    gene_order = hashlib.sha256('\n'.join(genes).encode()).hexdigest()
    summaries = json.loads(summaries_path.read_text())
    reference = json.loads(reference_path.read_text())['symbol_to_ids']
    name_texts, attribute_texts = [], []
    gene_mask = np.zeros(len(genes), dtype=bool)
    recovered = np.zeros(len(genes), dtype=bool)
    name_sources, attribute_sources = [], []
    for index, row in enumerate(original):
        gene, symbol = row['gene_id'], row['symbol'].strip()
        name = symbol if symbol else gene
        name_texts.append(name)
        name_sources.append('original_symbol' if symbol else 'canonical_identifier_fallback')
        functional = row['description_available'].lower() == 'true'
        text = row['description'] if functional else ''
        source = row['description_source'] if functional else 'unavailable'
        if (not functional and row['description_source'] == 'ambiguous_symbol_in_master'
                and re.fullmatch(r'ENSG\d{11}', gene)
                and reference.get(symbol) == [gene]
                and real_attribute(summaries.get(symbol, ''), symbol)):
            text = summaries[symbol].strip(); functional = True
            recovered[index] = True
            source = 'recovered_exact_frozen_ENSG_mapping_despite_master_symbol_alias'
        if functional and not real_attribute(text, name):
            raise ValueError(f'claimed real attribute is an empty/repeated-name placeholder: {gene}')
        gene_mask[index] = functional
        attribute_texts.append(text)
        attribute_sources.append(source)
    if int(gene_mask.sum()) != 20762 or int(recovered.sum()) != 718:
        raise ValueError('audited original20044 + exact-ID-recovered718 coverage changed')
    # Encode each distinct name once. Duplicate names retain the same fixed
    # input representation; they are not invented attributes or duplicated data.
    unique_names = list(dict.fromkeys(name_texts))
    lookup = {name: i for i, name in enumerate(unique_names)}
    name_rows = np.asarray([lookup[value] for value in name_texts], dtype=np.int64)
    unique_vectors, name_provenance = encode_cached(unique_names, output / 'gene_unique_name_features.npy',
        model_path, device=device, batch_size=256, progress=progress)
    name_path = output / 'gene_name_features.npy'
    name_values = np.lib.format.open_memmap(name_path.with_suffix('.partial.npy'), mode='w+',
                                          dtype=np.float32, shape=(len(genes), 768))
    for start in range(0, len(genes), 4096):
        name_values[start:start + 4096] = unique_vectors[name_rows[start:start + 4096]]
    name_values.flush(); del name_values
    name_path.with_suffix('.partial.npy').replace(name_path)
    feature_record = json.loads(source_feature_manifest.read_text())
    if not feature_record.get('complete') or feature_record['features_sha256'] != source_identity['original_function_features']['sha256']:
        raise ValueError('original functional feature cache failed manifest validation')
    old_features = np.load(source_features, mmap_mode='r', allow_pickle=False)
    if old_features.shape != (78414, 768):
        raise ValueError('original BioBERT feature order/shape changed')
    old_mask = np.asarray([row['description_available'].lower() == 'true' for row in original])
    attribute_values = np.zeros((len(genes), 768), dtype=np.float32)
    attribute_values[old_mask] = old_features[old_mask]
    recovery_indices = np.flatnonzero(recovered)
    recovery_vectors, recovery_provenance = encode_cached(
        [attribute_texts[index] for index in recovery_indices], output / 'recovered_gene_attribute_features.npy',
        model_path, device=device, batch_size=32, progress=progress)
    attribute_values[recovery_indices] = recovery_vectors
    atomic_npy(output / 'gene_attribute_features.npy', attribute_values)
    atomic_npy(output / 'gene_attribute_mask.npy', gene_mask)
    del attribute_values, old_features
    diseases = sorted(table(source_diseases), key=lambda row: int(row['class_index']))
    if [int(row['class_index']) for row in diseases] != list(range(1, 14)):
        raise ValueError('original disease class order changed')
    disease_mask, disease_texts, disease_rows, disease_records = [], [], [], []
    for index, row in enumerate(diseases):
        text, source = row['description'].strip(), 'original_external_ontology_definition'
        is_recovered = False
        if row['class_label'] == 'MS' and ms_definition_path.exists():
            fixed = json.loads(ms_definition_path.read_text())
            if (fixed.get('name', '').lower() != 'multiple sclerosis'
                    or fixed.get('patient_data_used') is not False
                    or not fixed.get('source_url', '').startswith('https://www.ebi.ac.uk/ols4/')
                    or fixed.get('disease_id') not in {'MONDO:0005301', 'MONDO_0005301'}):
                raise ValueError('MS definition repair is not verified exact external ontology input')
            text = str(fixed.get('description', '')).strip()
            source = 'recovered_exact_MONDO_0005301_definition_no_new_DG_edges'
            is_recovered = True
        valid = (real_attribute(text, row['name']) and text.lower() != row['class_label'].lower())
        if is_recovered and not valid:
            raise ValueError('MS repair did not supply an actual additional definition')
        disease_mask.append(valid)
        if valid:
            disease_rows.append(index); disease_texts.append(text)
        disease_records.append({**row, 'name_text': row['name'], 'attribute_text': text if valid else '',
                                'attribute_available': valid, 'attribute_source': source if valid else 'unavailable',
                                'attribute_recovered': is_recovered})
    disease_values, disease_provenance = encode_cached(disease_texts,
        output / 'valid_disease_attribute_features.npy', model_path, device=device,
        batch_size=16, progress=progress)
    all_disease_attributes = np.zeros((13, 768), dtype=np.float32)
    all_disease_attributes[disease_rows] = disease_values
    atomic_npy(output / 'disease_attribute_features.npy', all_disease_attributes)
    atomic_npy(output / 'disease_attribute_mask.npy', np.asarray(disease_mask, dtype=bool))
    atomic_npy(output / 'disease_name_features.npy', np.load(source_disease_names, allow_pickle=False))
    # Relations are unchanged. These sets only audit which nodes have direct
    # positive relation support; no patient expression enters this audit.
    csv.field_size_limit(16 << 20)
    gg_nodes = set()
    with sources['GG'].open() as handle:
        for row in csv.DictReader(handle, delimiter='\t'):
            gg_nodes.update((row['source'], row['target']))
    dg_genes, dg_diseases = set(), set()
    with sources['DG'].open() as handle:
        for row in csv.DictReader(handle, delimiter='\t'):
            dg_genes.add(row['gene_id']); dg_diseases.add(row['class_label'])
    gene_records, audit = [], []
    for index, row in enumerate(original):
        gene = row['gene_id']
        record = {**row, 'name_text': name_texts[index], 'attribute_text': attribute_texts[index],
                  'attribute_available': bool(gene_mask[index]), 'attribute_source': attribute_sources[index],
                  'attribute_recovered': bool(recovered[index])}
        gene_records.append(record)
        audit.append({'node_id': gene, 'node_type': 'gene', 'attribute_available': bool(gene_mask[index]),
                      'name_source': name_sources[index], 'has_GG': gene in gg_nodes,
                      'has_DG': gene in dg_genes, 'attribute_source': attribute_sources[index],
                      'attribute_recovered': bool(recovered[index])})
    for row in disease_records:
        audit.append({'node_id': 'DISEASE::' + row['class_label'], 'node_type': 'disease',
                      'attribute_available': row['attribute_available'], 'name_source': 'original_disease_name',
                      'has_GG': False, 'has_DG': row['class_label'] in dg_diseases,
                      'attribute_source': row['attribute_source'],
                      'attribute_recovered': row['attribute_recovered']})
    write_table(output / 'nodes.tsv', gene_records)
    write_table(output / 'disease_nodes.tsv', disease_records)
    write_table(output / 'node_audit.tsv', audit)
    coverage = {'genes': 78414, 'diseases': 13, 'gene_real_attributes': int(gene_mask.sum()),
                'original_gene_real_attributes': int(old_mask.sum()),
                'gene_attributes_recovered_by_exact_ID': int(recovered.sum()),
                'disease_real_attributes': int(sum(disease_mask)),
                'gene_no_attribute_with_relation': sum(not r['attribute_available'] and (r['has_GG'] or r['has_DG']) for r in audit if r['node_type'] == 'gene'),
                'gene_no_attribute_no_relation': sum(not r['attribute_available'] and not (r['has_GG'] or r['has_DG']) for r in audit if r['node_type'] == 'gene'),
                'gene_real_attribute_with_relation': sum(r['attribute_available'] and (r['has_GG'] or r['has_DG']) for r in audit if r['node_type'] == 'gene')}
    filenames = ['gene_name_features.npy', 'gene_attribute_features.npy', 'gene_attribute_mask.npy',
                 'disease_name_features.npy', 'disease_attribute_features.npy', 'disease_attribute_mask.npy',
                 'nodes.tsv', 'disease_nodes.tsv', 'node_audit.tsv']
    files = {}
    for filename in filenames:
        record = {'sha256': sha(output / filename), 'bytes': (output / filename).stat().st_size}
        if filename.endswith('.npy'):
            value = np.load(output / filename, mmap_mode='r', allow_pickle=False)
            record.update(shape=list(value.shape), dtype=str(value.dtype))
        files[filename] = record
    result = {'complete': True, 'created_KST': now(), 'binding': binding,
              'canonical_gene_order_sha256': gene_order, 'coverage': coverage, 'files': files,
              'biobert_provenance': biobert_provenance,
              'encoding': {'names': name_provenance, 'recovered_gene_attributes': recovery_provenance,
                           'disease_attributes': disease_provenance},
              'attribute_semantics': 'separate genuine functional summary or disease definition, not same-input two-projection alignment',
              'existing_functional_text_policy': 'reuse original validated functional-summary features verbatim; some summaries include a name prefix',
              'canonical_export': 'shared projection of NAME features',
              'all_RNA_genes_retained': True, 'graphs_changed': False,
              'patient_data_used': False, 'new_functional_text_generated': False,
              'maximum_tokens': 256, 'invalid_attribute_rows_are_zero': True}
    atomic_json(manifest_path, result)
    if progress:
        progress('E1_assets_complete', **coverage)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--ms-definition', type=Path)
    args = parser.parse_args()
    def progress(stage, **detail):
        print(json.dumps({'stage': stage, **detail, 'time_KST': now()}, ensure_ascii=False), flush=True)
    record = prepare(args.root, device=args.device, progress=progress,
                     ms_definition_path=args.ms_definition)
    print(json.dumps({'complete': record['complete'], 'coverage': record['coverage']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
