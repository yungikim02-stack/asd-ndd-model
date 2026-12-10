"""Public metadata audits must not turn candidate identities into labels."""
import hashlib
import importlib.util
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

SPEC = importlib.util.spec_from_file_location('rna_audit', Path(__file__).resolve().parents[1] /
    'scripts/audit_jubao_rna_recovery_inputs.py')
audit_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit_module)


def fixture(tmp_path, *, batch='Duan_024', pool='33', exp_pool='5', run_alias=None,
            duplicate_run=False, wrong_checksum=False, missing_r2=False):
    (tmp_path/'metadata').mkdir(); (tmp_path/'manifests').mkdir()
    library = {'library_id':'capture1','batch':batch,'pool_id':batch+'::pool'+pool,
               'condition':'0h','donor_members':['CD1','CW2']}
    (tmp_path/'manifests/capture_inputs.json').write_text(json.dumps({'libraries':[library]}))
    (tmp_path/'metadata/author_donor_clinical_preprint_20250217.tsv').write_text(
        'donor_id\tdiagnosis\nCD1\tSCZ\nCW2\tControl\n')
    tree = ET.Element('EXPERIMENT_PACKAGE_SET')
    package = ET.SubElement(tree,'EXPERIMENT_PACKAGE')
    ET.SubElement(package,'EXPERIMENT',accession='SRX1',alias='scARC_Library_'+exp_pool+'_0_GEX')
    for n in range(2 if duplicate_run else 1):
        run = ET.SubElement(package,'RUN',accession='SRR'+str(n+1),
            alias=run_alias or ('ATAC_RUN_ATAC_' if n else 'RNA_RUN_GEX_'))
        for role in ['R1'] if missing_r2 else ['R1','R2']:
            name=f'{batch}_{pool}-0_GEX_FL_S1_L001_{role}_001.fastq.gz'
            checksum='a'*32 if wrong_checksum and n else hashlib.md5(name.encode()).hexdigest()
            ET.SubElement(run,'SRAFile',filename=name,size='123',md5=checksum,
                          supertype='Original',url='https://example.org/'+name)
        ET.SubElement(run,'SRAFile',filename='Duan_024_33-0_ATAC_FL_S1_L001_R1_001.fastq.gz',
                      size='999',md5='b'*32,supertype='Original')
    path = tmp_path/'metadata/sra_PRJNA1194194.xml'
    path.write_bytes(ET.tostring(tree))
    return library, path


def test_conflicting_alias_is_candidate_not_verified_identity(tmp_path):
    fixture(tmp_path)
    report = audit_module.audit(tmp_path)
    assert report['scope']['experiment_filename_conflict_runs'] == 1
    assert report['scope']['candidate_capture_coverage'] == 1
    assert not report['RNA_run_candidates'][0]['physical_RNA_to_count_capture_verified']
    assert report['recovery_execution']['status'] == 'blocked'
    assert report['recovery_execution']['actual_donor_assignments_created'] == 0
    assert report['donor_membership_only']['clinical_counts'] == {'SCZ':1,'Control':1}
    assert not report['donor_membership_only']['per_cell_assignment_included']
    assert report['scope']['unique_original_GEX_bytes'] == 246  # ATAC file excluded


def test_identical_rna_attachments_under_atac_run_do_not_double_count(tmp_path):
    fixture(tmp_path, duplicate_run=True)
    report = audit_module.audit(tmp_path)
    assert report['scope']['candidate_GEX_runs'] == 2
    assert report['scope']['unique_original_GEX_files'] == 2
    assert report['scope']['exact_duplicate_GEX_file_attachments'] == 2
    assert report['scope']['unique_original_GEX_bytes'] == 246
    assert len(report['exact_duplicate_file_attachments'][0]['source_runs']) == 2
    assert 'RNA_files_attached_to_ATAC_labelled_run' in report['RNA_run_candidates'][1]['conflicts']


def test_filename_with_changed_content_cannot_be_silently_deduplicated(tmp_path):
    fixture(tmp_path, duplicate_run=True, wrong_checksum=True)
    with pytest.raises(ValueError,match='conflicting checksum'):
        audit_module.audit(tmp_path)


def test_021_022_alias_remains_unverified_and_unpaired_reads_block(tmp_path):
    fixture(tmp_path,batch='Duan_021',pool='22',exp_pool='22',missing_r2=True)
    path=tmp_path/'manifests/capture_inputs.json'
    data=json.loads(path.read_text()); data['libraries'][0]['batch']='Duan_022'
    data['libraries'][0]['pool_id']='Duan_022::pool22';path.write_text(json.dumps(data))
    report=audit_module.audit(tmp_path)
    assert report['scope']['batch_alias_candidate_runs'] == 1
    assert report['RNA_run_candidates'][0]['batch_aliases'] == ['Duan_021->Duan_022']
    assert 'unpaired_RNA_R1_R2_metadata' in report['recovery_execution']['blockers']


def test_cli_writes_atomic_report_with_input_hashes_and_no_source_changes(tmp_path):
    fixture(tmp_path)
    source=tmp_path/'metadata/sra_PRJNA1194194.xml'; before=source.read_bytes()
    output=tmp_path/'reports/audit.json'
    audit_module.main(['--atlas-root',str(tmp_path),'--output',str(output)])
    report=json.loads(output.read_text())
    assert report['sources']['SRA_XML']['sha256']==hashlib.sha256(before).hexdigest()
    assert source.read_bytes()==before
    assert not list(output.parent.glob('*.partial'))
    with pytest.raises(ValueError,match='must not replace'):
        audit_module.main(['--atlas-root',str(tmp_path),'--output',str(source)])
