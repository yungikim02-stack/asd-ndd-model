import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts';sys.path.insert(0,str(SCRIPTS))
spec=importlib.util.spec_from_file_location('gse222494_reference',SCRIPTS/'gse222494_reference.py')
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)


def fixture_sources(tmp_path):
    files=[]
    for name,value in [('GSE222494_BrainFRONTAL_counts.csv.gz',b'native count bytes'),
        ('GSE222494_BrainFRONTAL_metadata.csv.gz',b'native metadata bytes')]:
        path=tmp_path/name;path.write_bytes(value)
        files.append({'path':str(path),'sha256':module.sha256(path)})
    archive=tmp_path/'code.zip';archive.write_bytes(b'official archived author code')
    audit={'source_id':'GSE222494','source_cells':3,'CSV_header_and_metadata_exact_order_match':True,
        'source_files':files,'author_code':{'archive_path':str(archive),'archive_sha256':module.sha256(archive)},
        'decision_recommendation':{'disposition':'reference_only_capture_identity_unresolved','cells_in_main':0,
            'reference_cells':3,'reason':'actual capture mapping unresolved','condition_for_main_promotion':'verify captures first'}}
    audit_path=tmp_path/'audit.json';audit_path.write_text(json.dumps(audit))
    library={'source_id':'GSE222494','library_id':'count_asset','resources':{'matrix':{'path':files[0]['path']}}}
    return library,audit_path


def test_native_preservation_complete_accounting_and_safe_reuse(tmp_path):
    library,audit=fixture_sources(tmp_path);target=tmp_path/'reference'
    result=module.source_reference_disposition(library,{},reference_root=target,audit_path=audit)
    assert result['status']=='excluded_source_scope' and result['source_input_rows']==3
    assert result['source_exclusion_complete'] and result['native_source_preservation_complete']
    saved=json.loads(Path(result['reference_manifest']).read_text())
    assert saved['complete'] and saved['common_QC_or_doublet_calling_run']is False
    assert saved['expression_values_read']is False and len(saved['files'])==4
    for item in saved['files']:
        assert Path(item['source']).read_bytes()==Path(item['preserved_path']).read_bytes()
    assert module.source_reference_disposition(library,{},reference_root=target,audit_path=audit)==result
    assert module.source_reference_disposition({'source_id':'another'}, {})is None


def test_changed_source_blocks_without_completed_manifest(tmp_path):
    library,audit=fixture_sources(tmp_path)
    Path(library['resources']['matrix']['path']).write_bytes(b'changed count source')
    with pytest.raises(ValueError,match='differs from the capture audit'):
        module.source_reference_disposition(library,{},reference_root=tmp_path/'reference',audit_path=audit)
    assert not (tmp_path/'reference/reference_manifest.json').exists()


def test_partial_row_accounting_and_preserved_copy_tampering_rejected(tmp_path):
    library,audit=fixture_sources(tmp_path);target=tmp_path/'reference'
    result=module.source_reference_disposition(library,{},reference_root=target,audit_path=audit)
    p=target/'original/GSE222494_BrainFRONTAL_counts.csv.gz';p.write_bytes(b'tampered')
    with pytest.raises(ValueError,match='preserved reference source changed'):
        module.source_reference_disposition(library,{},reference_root=target,audit_path=audit)
    data=json.loads(audit.read_text());data['decision_recommendation']['reference_cells']=2;audit.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='row accounting'):
        module.source_reference_disposition(library,{},reference_root=target,audit_path=audit)
