"""Task/input invariants for the five public atlases; no real data or GPU."""
import bz2
import csv
from dataclasses import asdict
import gzip
import io
import json
from pathlib import Path
import stat
import sys
import tarfile
import zipfile

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import atlas_inputs as inp
import common_qc


@pytest.mark.parametrize('offset', [2**31 - 2, 2**31 + 1])
def test_merged_count_writer_preserves_pointers_across_int32_nnz_boundary(offset):
    """Exercise real append arithmetic without allocating billions of entries."""
    class StoredVector:
        def __init__(self):
            self.writes = []
        def resize(self, shape):
            self.shape = shape
        def __setitem__(self, key, value):
            self.writes.append((key, np.array(value, copy=True)))

    writer = inp._CountWriter.__new__(inp._CountWriter)
    writer.obs = pd.DataFrame(index=['cell_a', 'cell_b'])
    writer.var = pd.DataFrame(index=['gene_a', 'gene_b'])
    writer.rows = 0; writer.nnz = offset; writer.count_sum = 0
    writer.data = StoredVector(); writer.indices = StoredVector(); writer.indptr = StoredVector()
    block = sparse.csr_matrix([[2, 3], [5, 7]], dtype=np.int32)
    assert block.indptr.dtype == np.int32
    writer.append(block)
    stored = writer.indptr.writes[-1][1]
    assert stored.dtype == np.int64
    np.testing.assert_array_equal(stored, [offset + 2, offset + 4])
    assert writer.nnz == offset + 4 and writer.count_sum == 17


def test_count_writer_refuses_nonmonotonic_pointers_before_completion(tmp_path):
    output = tmp_path / 'invalid.h5ad'
    writer = inp._CountWriter(output, pd.DataFrame(index=['a', 'b']),
                              pd.DataFrame(index=['gene']), 'synthetic')
    try:
        writer.append(sparse.csr_matrix([[2], [3]], dtype=np.int32))
        writer.indptr[1] = -1
        with pytest.raises(RuntimeError, match='CSR pointers'):
            writer.finish()
        assert not output.exists()
    finally:
        writer.close()


def config(tmp_path, key, classes):
    root = tmp_path / inp.SOURCE_DIRS[key]
    (root / 'source').mkdir(parents=True); (root / 'metadata').mkdir()
    ds = {'id': inp.SOURCE_DIRS[key], 'key': key, 'task': 'synthetic_authorized_task',
          'class_names': classes, 'source_root': str(root),
          'prepared_data_dir': str(root / 'processed'), 'target_authorized': True,
          'marker_fallback_authorized': key in {'notaras', 'nrxn1'}}
    global_config = {'target_authorized': True, 'globals': {
        'qc': asdict(inp.QCConfig()), 'staging_root': str(tmp_path / 'local_staging'),
        'max_chunk_nnz': 100_000, 'chunk_rows': 128}}
    return ds, global_config, root


def genes(n=500):
    return [f'ENSG{i:011d}' for i in range(1, n + 1)], ['GAD1', 'GAD2'] + [f'G{i}' for i in range(2, n)]


@pytest.fixture
def fixed_doublet_scores(monkeypatch):
    # Keep genuine HJL metrics, MAD and eligibility logic; avoid fitting a
    # random statistical detector to uniform synthetic expression.
    monkeypatch.setattr(common_qc, 'scrublet_scores',
        lambda counts, **kwargs: common_qc.DoubletScores(np.zeros(counts.shape[0])))


def notaras_source(tmp_path, *, n_cells=301, classes=('Control', 'SCZ')):
    ds, glob, root = config(tmp_path, 'notaras', ['Control', 'SCZ'])
    ids, symbols = genes()
    pd.DataFrame({'gene_id': ids, 'gene_symbol': symbols}).to_csv(
        root / 'metadata/gene_id_to_symbol_from_GSM7118654.tsv', sep='\t', index=False)
    records = []
    for number, label in enumerate(classes):
        gsm = f'GSM{number + 1:07d}'; barcodes = [f'BC{i}-1' for i in range(n_cells)]
        with bz2.open(root / 'source' / f'{gsm}_counts.csv.bz2', 'wt', newline='') as f:
            writer = csv.writer(f); writer.writerow([''] + barcodes)
            for gene in ids: writer.writerow([gene] + [2] * n_cells)
        records.append({'GSM': gsm, 'donor_id': f'person_{number}', 'diagnosis': label,
                        'culture_time': '35to40d_unknown_exact_day', 'material': 'donor_iPSC', 'sex': ''})
    pd.DataFrame(records).to_csv(root / 'metadata/library_clinical_mapping.tsv', sep='\t', index=False)
    return ds, glob, root


def test_notaras_end_to_end_preserves_counts_cells_and_authorized_labels(tmp_path, fixed_doublet_scores, monkeypatch):
    ds, glob, root = notaras_source(tmp_path)
    report = inp.prepare_dataset(ds, glob)
    assert report['complete'] and report['shape'] == [602, 500]
    assert report['source_input_cells'] == report['QC_pass_cells'] == 602
    assert report['class_counts_supervised'] == {'Control': 301, 'SCZ': 301}
    assert report['capture_count'] == 2 and report['original_genes_dropped'] == 0
    data = ad.read_h5ad(report['output'])
    meta = pd.read_csv(report['metadata_path'], sep='\t', keep_default_na=False)
    assert data.obs_names.tolist() == meta.cell_id.tolist()
    assert data.var_names.tolist() == genes()[0]
    np.testing.assert_array_equal(data.X.data, np.full(301000, 2))
    assert set(meta.cell_type) == {'GABA_neuron'}
    assert set(meta.cell_type_source) == {'marker_derived_broad_v1'}
    assert meta.supervision_eligible.all() and meta.contrastive_eligible.all()
    assert meta.identity_id.nunique() == 2 and meta.cell_id.is_unique
    assert report['gene_order_sha256'] == inp.order_sha(data.var_names)
    monkeypatch.setattr(inp, 'run_common_qc', lambda *args, **kwargs: pytest.fail('verified cache reran QC'))
    assert inp.prepare_dataset(ds, glob)['output_identity'] == report['output_identity']


def test_target_authorization_and_fixed_HJL_policy_required(tmp_path):
    ds, glob, root = notaras_source(tmp_path, classes=['Control'])
    ds['target_authorized'] = False
    with pytest.raises(ValueError, match='authorized'): inp.prepare_dataset(ds, glob)
    assert not Path(ds['prepared_data_dir']).exists()
    ds['target_authorized'] = True; glob['globals']['qc']['maximum_mito_percent'] = 15
    with pytest.raises(ValueError, match='unchanged HJL'): inp.prepare_dataset(ds, glob)
    assert not (Path(ds['prepared_data_dir']) / 'dataset_manifest.json').exists()


def test_below_minimum_capture_is_not_called_a_prepared_dataset(tmp_path, fixed_doublet_scores):
    ds, glob, root = notaras_source(tmp_path, n_cells=299, classes=['Control'])
    with pytest.raises(ValueError, match='no cells pass'): inp.prepare_dataset(ds, glob)
    assert not (Path(ds['prepared_data_dir']) / 'dataset_manifest.json').exists()
    capture = json.loads((Path(ds['prepared_data_dir']) / 'captures/GSM0000001/capture_manifest.json').read_text())
    assert capture['QC_summary']['status'] == 'excluded_insufficient_pre_doublet_cells'
    assert capture['shape'] == [0, 500]
    status = json.loads((Path(ds['prepared_data_dir']) / 'preparation_status.json').read_text())
    assert status['stage'] == 'failed' and not status['complete']


def test_fixed_markers_keep_ambiguous_and_mixed_cells_unknown():
    var = pd.DataFrame({'symbol': ['GAD1', 'GAD2', 'SLC17A6', 'SLC17A7', 'SOX2', 'NES']})
    counts = sparse.csr_matrix([[2, 2, 0, 0, 0, 0], [0, 0, 2, 2, 0, 0],
                                [2, 2, 2, 2, 0, 0], [2, 2, 0, 0, 2, 2],
                                [0, 0, 0, 0, 2, 2], [0, 0, 0, 0, 0, 0]])
    actual = inp.broad_marker_labels(counts, var)
    assert actual.cell_type.tolist() == ['GABA_neuron', 'Glut_neuron', 'Unknown', 'Unknown', 'Neural_progenitor', 'Unknown']
    separate = [inp.broad_marker_labels(counts[i:i + 1], var).cell_type.iloc[0] for i in range(counts.shape[0])]
    assert separate == actual.cell_type.tolist()


def test_alias_gene_aggregation_preserves_all_original_count_mass(tmp_path):
    reference = tmp_path / inp.SOURCE_DIRS['notaras'] / 'metadata'; reference.mkdir(parents=True)
    pd.DataFrame({'gene_id': ['ENSG00000000001', 'ENSG00000000001', 'ENSG00000000002'],
                  'gene_symbol': ['A', 'AliasA', 'B']}).to_csv(reference / 'gene_id_to_symbol_from_GSM7118654.tsv', sep='\t', index=False)
    ds, glob, root = config(tmp_path, 'ndd', ['Healthy', 'Epilepsy'])
    with gzip.open(root / 'source/counts_features.tsv.gz', 'wt') as f: f.write('A\tA\nAliasA\tAliasA\nB\tB\nUnmapped\tUnmapped\n')
    var = inp.inspect_gene_universe(ds)
    assert list(var.index) == ['ENSG00000000001', 'ENSG00000000002', 'SYMBOL::Unmapped']
    axes = inp._axes('ndd', str(root.resolve()))
    mapped = inp._map_counts(sparse.csr_matrix([[1, 2, 3, 4]]), axes)
    np.testing.assert_array_equal(mapped.toarray(), [[3, 3, 4]])
    assert mapped.sum() == 10 and axes[2].shape[0] == 4


def test_nonclinical_targets_do_not_create_clinical_donor_labels(tmp_path):
    ndd = {'id': 'ndd', 'key': 'ndd', 'class_names': ['Healthy', 'Epilepsy']}
    frame = inp._base_obs(ndd, 'sample', ['barcode'], 'Ctrl_1', 'rna_sample_unverified_donor',
                         'Healthy', 'oRG', 'author_annotation', 'DIV52')
    assert frame.donor_id.eq('').all() and frame.identity_id.eq('Ctrl_1').all()
    assert frame.identity_kind.eq('rna_sample_unverified_donor').all()
    assert frame.supervision_eligible.all()
    jerber = {'id': 'jerber', 'key': 'jerber', 'class_names': ['NONE', 'ROT']}
    earlier = inp._base_obs(jerber, 'cap', ['bc'], 'line', 'iPSC_line', 'NONE', 'DA',
                            'author_annotation', 'D30', 'NONE', pool='pool7')
    assert not earlier.supervision_eligible.any() and earlier.split_group_id.eq('pool7').all()
    assert earlier.context_id.eq('DA|D30').all()
    engineered = {'id': 'nrxn1', 'key': 'nrxn1', 'class_names': ['Control', 'SCZ']}
    x = inp._base_obs(engineered, 'cap', ['bc'], 'hESC_background', 'engineered_hESC_background',
                      'Unknown', 'Unknown', 'pending', 'd23')
    assert not x.supervision_eligible.any() and x.donor_id.eq('').all()


def raw_h5(path, values):
    with h5py.File(path, 'w') as f:
        node = f.create_group('raw/X'); node.attrs.update({'encoding-type': 'csr_matrix', 'shape': [2, 3]})
        node.create_dataset('data', data=np.asarray(values, dtype=np.float32))
        node.create_dataset('indices', data=[0, 2, 1]); node.create_dataset('indptr', data=[0, 2, 3])
    return path


def test_full_jerber_raw_scan_rejects_fractional_values_after_prefix(tmp_path):
    good = raw_h5(tmp_path / 'good.h5', [1, 2, 3])
    with h5py.File(good, 'r') as f:
        report = inp.validate_jerber_raw(f, chunk_nnz=1)
    assert report['raw_count_sum'] == '6' and report['nnz'] == 3
    bad = raw_h5(tmp_path / 'bad.h5', [1, 2, 3.5])
    with h5py.File(bad, 'r') as f, pytest.raises(ValueError, match='no inverse normalization or rounding'):
        inp.validate_jerber_raw(f, chunk_nnz=1)


def test_sparse_row_loader_preserves_scattered_rows_and_zero_cells(tmp_path, monkeypatch):
    counts = sparse.csr_matrix([[1, 0, 2, 3], [4, 5, 6, 7], [0, 0, 0, 0], [8, 0, 9, 0]])
    a = ad.AnnData(counts); a.raw = a.copy(); path = tmp_path / 'source.h5ad'; a.write_h5ad(path)
    seen = []; original = inp.read_h5ad_rows
    def spy(*args, **kwargs):
        result = original(*args, **kwargs); seen.append(result.nnz); return result
    monkeypatch.setattr(inp, 'read_h5ad_rows', spy)
    output = inp._rows_from_h5(path, 'raw/X', [0, 2, 3], {'chunk_rows': 3, 'max_chunk_nnz': 3})
    np.testing.assert_array_equal(output.toarray(), counts[[0, 2, 3]].toarray())
    assert max(seen) <= 3


def test_jerber_zip_rejects_traversal_and_cleans_own_temporary_H5(tmp_path):
    root = tmp_path / 'atlas'; (root / 'source').mkdir(parents=True)
    staging = tmp_path / 'staging'; staging.mkdir()
    path = root / 'source/day11.h5.zip'
    with zipfile.ZipFile(path, 'w') as f: f.writestr('../day11.h5', b'unsafe')
    with pytest.raises(ValueError, match='unsafe'):
        with inp._jerber_h5(root, 11, staging): pass
    with zipfile.ZipFile(path, 'w') as f: f.writestr('day11.h5', b'synthetic')
    with inp._jerber_h5(root, 11, staging) as out: assert out.read_bytes() == b'synthetic'
    assert list(staging.iterdir()) == [] and path.is_file()


def _write_mtx_triplet(directory, count, ids, symbols, barcodes):
    directory.mkdir(parents=True)
    with gzip.open(directory / 'features.tsv.gz', 'wt') as f:
        f.write(''.join(f'{gene}\t{symbol}\tGene Expression\n' for gene, symbol in zip(ids, symbols)))
    with gzip.open(directory / 'barcodes.tsv.gz', 'wt') as f: f.write('\n'.join(barcodes) + '\n')
    coo = sparse.coo_matrix(count.T); order = np.lexsort((coo.row, coo.col))
    with gzip.open(directory / 'matrix.mtx.gz', 'wt') as f:
        f.write(f'%%MatrixMarket matrix coordinate integer general\n{count.shape[1]} {count.shape[0]} {coo.nnz}\n')
        for i in order: f.write(f'{coo.row[i]+1} {coo.col[i]+1} {coo.data[i]}\n')


def test_KO_exact_barcode_join_preserves_both_lines_and_nonclinical_task(tmp_path, fixed_doublet_scores):
    ds, glob, root = config(tmp_path, 'ko', ['WT', 'MEF2C_KO', 'RORB_KO', 'TCF4_KO'])
    ids, symbols = genes(); records = []; metadata = []
    with tarfile.open(root / 'source/GSE312445_RAW.tar', 'w') as archive:
        for i, (label, target) in enumerate([('WT', 'none'), ('MEF', 'MEF2C')]):
            gsm = f'GSM{i + 1:07d}'; sample = f'sample{i}'; barcodes = [f'BC{x}-1_{i}' for x in range(300)]
            folder = tmp_path / f'triplet{i}'; _write_mtx_triplet(folder, sparse.csr_matrix(np.full((300, 500), 2)), ids, symbols, barcodes)
            for name in ['features.tsv.gz', 'barcodes.tsv.gz', 'matrix.mtx.gz']:
                archive.add(folder / name, arcname=f'{gsm}_RNA_{name}')
            records.append({'Sample_ID': sample, 'GSM': gsm, 'library': label + '0', 'perturbation_target': target,
                            'time_point_hours': '0', 'treatment': 'untreated', 'genotype': label})
            for j, bc in enumerate(reversed(barcodes)):
                metadata.append({'barcode': bc, 'Sample_ID': sample, 'cell_line': 'lineA' if j % 2 else 'lineB',
                                  'library': label + '0', 'time_point': '0', 'celltype': 'Glut'})
    pd.DataFrame(records).to_csv(root / 'metadata/GSE312445_sample_design.tsv', sep='\t', index=False)
    pd.DataFrame(metadata).to_csv(root / 'metadata/GSE312445_cell_metadata.csv.gz', index=False)
    report = inp.prepare_dataset(ds, glob); frame = pd.read_csv(report['metadata_path'], sep='\t')
    assert report['shape'] == [600, 500] and report['class_counts_supervised'] == {'WT': 300, 'MEF2C_KO': 300}
    assert frame.identity_id.nunique() == 2 and frame.clinical_diagnosis.eq('Unknown').all()
    assert frame.source_cell_id.str.contains('_').all() and frame.cell_type_source.eq('author_annotation').all()
    assert frame.time_point.eq('0h').all() and frame.context_id.eq('Glut|0h').all()
    assert list(Path(glob['globals']['staging_root']).rglob('*.mtx.gz')) == []


def test_jerber_all_days_preserved_but_only_D52_supervised(tmp_path, fixed_doublet_scores):
    ds, glob, root = config(tmp_path, 'jerber', ['NONE', 'ROT']); ds['primary_time_point'] = 'D52'
    ids, symbols = genes()
    for day in [11, 30, 52]:
        barcodes = [f'BC{x}-1-0' for x in range(300)]
        obs = pd.DataFrame({'sample_id': f'sample{day}', 'donor_id': ['lineA', 'lineB'] * 150,
            'pool_id': 'pool1', 'celltype': 'DA', 'time_point': f'D{day}',
            'treatment': (['NONE', 'ROT'] * 150 if day == 52 else 'NONE'), 'cluster_id': '0'}, index=barcodes)
        raw = sparse.csr_matrix(np.full((300, 500), 2, dtype=np.float32))
        a = ad.AnnData(raw.copy(), obs=obs, var=pd.DataFrame(index=symbols)); a.raw = a.copy()
        a.X.data = np.log1p(a.X.data)
        source = tmp_path / f'day{day}.h5'; a.write_h5ad(source)
        with zipfile.ZipFile(root / 'source' / f'day{day}.h5.zip', 'w', compression=zipfile.ZIP_DEFLATED) as f: f.write(source, source.name)
        exported = obs.copy(); exported.insert(0, 'index', barcodes)
        exported.to_csv(root / 'metadata' / f'day{day}.obs.tsv.gz', sep='\t', index=False)
        var = pd.DataFrame({'index': symbols})
        if day != 52: var['gene_ids-0'] = ids
        var.to_csv(root / 'metadata' / f'day{day}.raw_var.tsv.gz', sep='\t', index=False)
    report = inp.prepare_dataset(ds, glob); frame = pd.read_csv(report['metadata_path'], sep='\t')
    assert report['shape'] == [900, 500] and frame.supervision_eligible.sum() == 300
    assert set(frame.loc[frame.supervision_eligible, 'time_point']) == {'D52'}
    assert frame.loc[~frame.supervision_eligible, 'target_label'].eq('Unknown').all()
    assert frame.split_group_id.eq('pool1').all() and frame.identity_id.nunique() == 2
    data = ad.read_h5ad(report['output']); assert data.X.data.min() == data.X.data.max() == 2
    assert list(Path(glob['globals']['staging_root']).rglob('*.h5')) == []


def test_NRXN1_keeps_engineered_arm_without_clinical_supervision(tmp_path, fixed_doublet_scores):
    ds, glob, root = config(tmp_path, 'nrxn1', ['Control', 'SCZ']); ids, symbols = genes()
    records = []
    for i, diagnosis in enumerate(['Control', 'SCZ', 'not_applicable_engineered']):
        gsm = f'GSM{i + 1:07d}'; matrix = sparse.csc_matrix(np.full((500, 300), 2, dtype=np.int32))
        with h5py.File(root / 'source' / f'{gsm}_count.h5', 'w') as f:
            node = f.create_group('matrix'); features = node.create_group('features')
            for name, values in [('id', ids), ('name', symbols), ('feature_type', ['Gene Expression'] * 500)]:
                features.create_dataset(name, data=np.asarray(values, dtype='S'))
            node.create_dataset('barcodes', data=np.asarray([f'BC{x}-1' for x in range(300)], dtype='S'))
            for name, values in [('data', matrix.data), ('indices', matrix.indices), ('indptr', matrix.indptr), ('shape', matrix.shape)]:
                node.create_dataset(name, data=values)
        records.append({'GSM': gsm, 'donor_id': f'identity{i}', 'diagnosis': diagnosis,
                        'material': 'donor_derived_iPSC' if i < 2 else 'engineered_hESC', 'culture_time': 'd100'})
    pd.DataFrame(records).to_csv(root / 'metadata/library_clinical_mapping.tsv', sep='\t', index=False)
    report = inp.prepare_dataset(ds, glob); meta = pd.read_csv(report['metadata_path'], sep='\t', keep_default_na=False)
    assert report['shape'] == [900, 500] and meta.supervision_eligible.sum() == 600
    engineered = meta.loc[meta.material.eq('engineered_hESC')]
    assert len(engineered) == 300 and engineered.target_label.eq('Unknown').all()
    assert engineered.donor_id.eq('').all() and not engineered.contrastive_eligible.any()


def test_NDD_streaming_matrix_and_sample_identity_are_not_human_donors(tmp_path, fixed_doublet_scores):
    ds, glob, root = config(tmp_path, 'ndd', ['Healthy', 'Epilepsy']); ids, symbols = genes()
    barcodes = [f'BC{x}-1' for x in range(600)]
    triplet = tmp_path / 'ndd_triplet'; _write_mtx_triplet(triplet, sparse.csr_matrix(np.full((600, 500), 2)), ids, symbols, barcodes)
    for source, target in [('matrix.mtx.gz', 'counts_matrix.mtx.gz'), ('barcodes.tsv.gz', 'counts_barcodes.tsv.gz')]:
        (root / 'source' / target).write_bytes((triplet / source).read_bytes())
    with gzip.open(root / 'source/counts_features.tsv.gz', 'wt') as f:
        f.write(''.join(f'{symbol}\t{symbol}\n' for symbol in symbols))
    pd.DataFrame({'Cell': barcodes, 'orig.ident': ['Ctrl_1'] * 300 + ['EPI_1'] * 300,
        'pathDx': ['Healthy'] * 300 + ['Epilepsy'] * 300, 'annotated_cell_type': 'Radial_glia',
        'annotated_region': 'Forebrain', 'sex': 'F', 'batch': '1'}).to_csv(root / 'source/meta.tsv', sep='\t', index=False)
    report = inp.prepare_dataset(ds, glob); meta = pd.read_csv(report['metadata_path'], sep='\t', keep_default_na=False)
    assert report['shape'] == [600, 500] and report['raw_count_sum'] == '600000'
    assert meta.donor_id.eq('').all() and meta.identity_kind.eq('rna_sample_unverified_donor').all()
    assert set(meta.identity_id) == {'Ctrl_1', 'EPI_1'}
    assert meta.cell_type.eq('Radial_glia').all() and meta.time_point.eq('DIV52').all()
    assert meta.supervision_eligible.all() and ad.read_h5ad(report['output']).var_names.str.startswith('SYMBOL::').all()
