import importlib.util
import gzip
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import geo_capture_metadata as capture


def library(process=23):
    return {'source_id': 'GSE281069', 'library_id': 'GSM8610289', 'GSM': 'GSM8610289',
        'matrix_name': f'GSM8610289_14931PJpool05A_HD_{process}_L-HD240_HC_filtered_feature_bc_matrix.h5'}


def metadata(tmp_path):
    frame = pd.DataFrame({'Barcode': ['CB_pool__HD_24_NBB16-056_CB:AAAAAAAAAAAAAAAAx',
        'CB_pool__HD_24_NBB16-056_CB:CCCCCCCCCCCCCCCCx',
        'HC_pool__HD_23_L-HD240_HC:AAAAAAAAAAAAAAAAx'],
        'ProcessNumber': ['24', '24', '23'], 'X10X_chip': ['3', '3', '3'],
        'donor_id': ['NBB16-056', 'NBB16-056', 'L-HD240'],
        'donor_status': ['Ctrl', 'Ctrl', 'HD'], 'Tissue': ['CB', 'CB', 'HC'],
        'Fine_cluster': ['Astro', 'OPC', 'Microglia'], 'sex': ['F', 'F', 'M']})
    path = tmp_path/'metadata.csv.gz'; frame.to_csv(path, index=False, compression='gzip')
    return path, frame


def test_author_swap_applied_before_dna_join_unknown_annotation_cells_preserved(tmp_path):
    path, _ = metadata(tmp_path)
    raw = pd.DataFrame({'_source_asset_row': [0, 1]},
        index=['AAAAAAAAAAAAAAAA-1', 'GGGGGGGGGGGGGGGG-1'])
    original = raw.copy(deep=True)
    joined = capture.attach_gse281069_metadata(library(23), raw, metadata_path=path)
    pd.testing.assert_frame_equal(raw, original)
    assert joined.index.tolist() == raw.index.tolist()
    assert joined.donor_id.tolist() == ['NBB16-056', 'NBB16-056']
    assert joined.donor_status.tolist() == ['Ctrl', 'Ctrl']
    assert joined.Fine_cluster.tolist() == ['Astro', '']
    assert joined.author_annotation_available.tolist() == [True, False]
    assert joined.author_original_process_number.tolist() == [23, 23]
    assert joined.author_corrected_process_number.tolist() == [24, 24]
    assert joined.attrs['capture_join_audit']['unannotated_count_cells_retained'] == 1
    override = capture.override_geo_capture_metadata('GSE281069', joined, {}, library())
    assert override['capture_id'].tolist() == ['GSM8610289'] * 2
    assert set(override['library_resolution']) == {'separately_loaded_10x_GEM_per_sample_verified_methods'}


def test_raw_process24_uses_corrected_process23_not_same_named_donor(tmp_path):
    path, _ = metadata(tmp_path)
    raw = pd.DataFrame(index=['AAAAAAAAAAAAAAAA-1'])
    joined = capture.attach_gse281069_metadata(library(24), raw, metadata_path=path)
    assert joined.donor_id.iloc[0] == 'L-HD240' and joined.Tissue.iloc[0] == 'HC'
    assert joined.Fine_cluster.iloc[0] == 'Microglia'


def test_missing_or_ambiguous_physical_library_cannot_fall_back_to_donor(tmp_path):
    path, frame = metadata(tmp_path)
    raw = pd.DataFrame(index=['AAAAAAAAAAAAAAAA-2'])
    with pytest.raises(ValueError, match='original 10x'):
        capture.attach_gse281069_metadata(library(), raw, metadata_path=path)
    bad = library(); bad['GSM'] = ''
    with pytest.raises(ValueError, match='verified GEO'):
        capture.attach_gse281069_metadata(bad, pd.DataFrame(index=['AAAAAAAAAAAAAAAA-1']), metadata_path=path)
    frame.loc[1, 'X10X_chip'] = '4'; frame.to_csv(path, index=False, compression='gzip')
    with pytest.raises(ValueError, match='more than one chip'):
        capture.attach_gse281069_metadata(library(), pd.DataFrame(index=['AAAAAAAAAAAAAAAA-1']), metadata_path=path)


def test_capture_requires_audited_metadata_and_chip_never_combines_libraries():
    with pytest.raises(ValueError, match='attach audited'):
        capture.override_geo_capture_metadata('GSE281069', pd.DataFrame(index=['x']), {}, library())
    assert capture.override_geo_capture_metadata('other', pd.DataFrame(), {}, {}) is None
    result = capture.override_geo_capture_metadata('GSE259298', pd.DataFrame(index=['1-0', '2-0']), {}, {})
    assert result['capture_id'].tolist() == ['', '']


def test_gse259298_reference_disposition_uses_original_well_and_numeric_barcode_proof(tmp_path):
    path = tmp_path/'metadata.csv.gz'
    pd.DataFrame({'barcode': ['17-0', '19-1'], 'orig_barcode': ['17', '19'],
        'SampleID': ['Ctrl_1', 'PiD_1'], 'Case': ['D1', 'D2']}).to_csv(path, index=False, compression='gzip')
    sample_list = tmp_path/'sample-list.txt.gz'
    with gzip.open(sample_list, 'wt') as stream: stream.write('Ctrl_1 A1-A2\nPiD_1 A3-A4\n')
    proof = capture.gse259298_reference_policy(path, sample_list)
    assert proof['disposition'] == 'reference_only' and proof['cells'] == 2
    assert proof['sample_ID_is_not_substituted_for_capture']
    assert proof['original_well_pairs'] == {'Ctrl_1': 'A1-A2', 'PiD_1': 'A3-A4'}
    # New original well/barcode evidence must cause reassessment, not exclusion.
    frame = pd.read_csv(path, dtype=str); frame.loc[0, 'orig_barcode'] = 'DNA_A1'; frame.to_csv(path, index=False, compression='gzip')
    with pytest.raises(ValueError, match='reassess'):
        capture.gse259298_reference_policy(path, sample_list)


def test_reference_preserves_native_files_accounts_all_cells_and_can_resume(tmp_path):
    source = tmp_path/'source'; source.mkdir()
    matrix = source/'matrix.mtx.gz'
    with gzip.open(matrix, 'wt') as stream:
        stream.write('%%MatrixMarket matrix coordinate integer general\n% fixture\n2 2 1\n1 1 8\n')
    feature = source/'features.tsv'; feature.write_text('ENSG1\tA\nENSG2\tB\n')
    barcode = source/'barcodes.tsv'; barcode.write_text('17-0\n19-1\n')
    pd.DataFrame({'barcode': ['17-0', '19-1'], 'orig_barcode': ['17', '19'],
        'SampleID': ['Ctrl_1', 'PiD_1'], 'Case': ['D1', 'D2']}).to_csv(
        source/'GSE259298_snRNA_cell_meta.csv.gz', index=False, compression='gzip')
    with gzip.open(source/'GSE259298_snRNA_sample-list.txt.gz', 'wt') as stream:
        stream.write('Ctrl_1 A1-A2\nPiD_1 A3-A4\n')
    lib = {'source_id': 'GSE259298', 'library_id': 'combined', 'resources': {
        'matrix': {'path': str(matrix)}, 'features': {'path': str(feature)}, 'barcodes': {'path': str(barcode)}}}
    study = {'source_folder': str(source)}
    record = capture.source_reference_disposition(lib, study, reference_root=tmp_path/'reference')
    assert record['status'] == 'excluded_source_scope' and record['source_input_rows'] == 2
    assert record['source_exclusion_complete'] and record['native_source_preservation_complete']
    import json
    manifest = json.loads(Path(record['reference_manifest']).read_text())
    assert manifest['complete'] and len(manifest['files']) == 5
    assert manifest['expression_values_read'] is False and manifest['common_QC_or_doublet_calling_run'] is False
    for item in manifest['files']:
        assert Path(item['source']).read_bytes() == Path(item['preserved_path']).read_bytes()
    assert capture.source_reference_disposition(lib, study, reference_root=tmp_path/'reference') == record


def test_clinical_review_flag_and_raw_vs_corrected_provenance_survive_standardization(tmp_path):
    path, frame = metadata(tmp_path)
    frame.loc[frame.ProcessNumber.eq('24'), 'donor_id'] = 'EBBSD031/14'
    frame.to_csv(path, index=False, compression='gzip')
    lib = library(); lib['clinical_metadata'] = {'title': ['raw original donor and HC HD']}
    raw = pd.DataFrame(index=['AAAAAAAAAAAAAAAA-1'])
    joined = capture.attach_gse281069_metadata(lib, raw, metadata_path=path)
    standardized = pd.DataFrame({'source_cell_id': raw.index, 'library_id': ['GSE281069::GSM8610289']})
    result = capture.enrich_geo_obs(standardized, joined, lib, {})
    assert result.clinical_metadata_review_required.iloc[0]
    assert result.diagnosis_author_corrected_label.iloc[0] == 'Ctrl'
    assert result.source_raw_GEO_sample_title.iloc[0] == 'raw original donor and HC HD'
    assert result.source_author_correction.iloc[0] == capture.HD_SWAP_SOURCE
