import dataclasses
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from common_qc import QCConfig
from qc_h5ad_sources import safe_key
from qc_geo_retry_queue import prepare_retry_manifest


def test_retry_only_completed_skips_and_supported_readers_not_running_or_unknown(tmp_path):
    libraries=[{'source_id':'GSE1','library_id':f'GSM{i}','GSM':f'GSM{i}','format':({3:'10x_h5',5:'unknown_format'}.get(i,'10x_mtx'))}for i in range(1,6)]
    manifest={'studies':[{'accession':'GSE1','libraries':libraries,'GEO_samples':{}}]}
    production={'pid':123,'current_asset':'GSE1::GSM4','pending_or_excluded':[
        {'source_id':'GSE1','asset_id':f'GSM{i}','status':'pending_source_reader'}for i in [1,2,2,3,5]]}
    unit=tmp_path/safe_key('GSE1::GSM1');unit.mkdir();source=tmp_path/'normalized.h5ad';source.write_bytes(b'fixture')
    shard=unit/'singlets.h5ad';shard.write_bytes(b'completed fixture')
    (unit/'summary.json').write_text(json.dumps({'status':'passed','criteria':dataclasses.asdict(QCConfig()),'kept_cells':500,
        'output_shard':str(shard),'source_stats':{'GSE1':{'path':str(source),'bytes':source.stat().st_size,'mtime_ns':source.stat().st_mtime_ns}}}))
    retry,evidence=prepare_retry_manifest(manifest,production,tmp_path,QCConfig())
    assert [x['library_id']for x in retry['studies'][0]['libraries']]==['GSM2','GSM3']
    assert evidence['already_passed_skipped'][0]['asset_id']=='GSM1'
    assert evidence['deferred_other_reader_or_artifact_cases'][0]['asset_id']=='GSM5'
    assert evidence['selected_matrix_assets']==2 and evidence['pending_reader_records_at_snapshot']==4
    assert manifest['studies'][0]['libraries']==libraries # no mutation of production input.


def test_retry_preserves_Maitra_female_version_policy_and_exposes_missing_records(tmp_path):
    policy={'keep_cell_regex':r'^F[0-9]+\.'}
    lib={'source_id':'GSE213982','library_id':'combined','GSM':None,'format':'mtx_with_table_axes','version_selection':policy}
    manifest={'studies':[{'accession':'GSE213982','libraries':[lib]}]}
    status={'pending_or_excluded':[{'source_id':'GSE213982','asset_id':'combined','status':'pending_source_reader'},
        {'source_id':'GSE404','asset_id':'MISSING','status':'pending_source_reader'}]}
    retry,evidence=prepare_retry_manifest(manifest,status,tmp_path,QCConfig())
    assert retry['studies'][0]['libraries'][0]['version_selection']==policy
    assert evidence['deferred_other_reader_or_artifact_cases'][0]['source_id']=='GSE404'
    assert not evidence['passed_libraries_rescored']and not evidence['QC_thresholds_changed']
