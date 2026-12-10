"""Bounded full raw-count validation for the two H5AD materialization repairs."""
from pathlib import Path
import hashlib
import json
import time

import h5py
import numpy as np

from geo_sources import resolve_library_resources
from qc_h5ad_sources import write_json

ROOT=Path(__file__).resolve().parents[1]


def validate(output):
    manifest=json.loads((ROOT/'manifests/geo_sources_20261126.json').read_text())
    state={'complete':False,'status':'running','started_unix':time.time(),'assets':[]}
    write_json(output,state)
    for study in manifest['studies']:
        if study['accession']not in ('GSE254205','GSE254569'):continue
        for lib in study['libraries']:
            path=Path(resolve_library_resources(lib)['resolved_resources']['matrix'])
            before=path.stat()
            with h5py.File(path,'r')as handle:
                key='layers/counts'if'layers/counts'in handle else'raw/X'if'raw/X'in handle else'X'
                node=handle[key]
                if not isinstance(node,h5py.Group)or node.attrs.get('encoding-type')!='csr_matrix':
                    raise ValueError('expected sparse RNA count CSR')
                values=node['data'];count=0;total=0;maximum=0
                for start in range(0,len(values),5_000_000):
                    block=values[start:start+5_000_000]
                    if not np.isfinite(block).all()or(block<0).any()or(block!=np.rint(block)).any():
                        raise ValueError(f'non-integer/nonfinite/negative RNA counts: {lib["source_id"]}/{key}')
                    count+=len(block);total+=int(block.sum(dtype=np.float64));maximum=max(maximum,float(block.max(initial=0)))
                    state['current_asset']=lib['source_id'];state['validated_entries']=count
                    state['total_entries']=len(values);write_json(output,state)
                x=handle['X']['data'][:10000]
                x_noninteger=int((x!=np.rint(x)).sum())
                if path.stat().st_size!=before.st_size or path.stat().st_mtime_ns!=before.st_mtime_ns:
                    raise RuntimeError('source changed during validation')
                state['assets'].append({'source_id':lib['source_id'],'asset_id':lib['library_id'],
                    'native_h5ad':str(path),'native_bytes':before.st_size,'native_mtime_ns':before.st_mtime_ns,
                    'selected_matrix_key':key,'shape':list(map(int,node.attrs['shape'])),
                    'nnz_validated':count,'raw_count_sum':total,'maximum_count':maximum,
                    'all_values_finite_nonnegative_integer':True,
                    'X_sample_noninteger_entries':x_noninteger,
                    'X_used':key=='X','source_counts_modified':False})
                write_json(output,state)
    state.update(complete=True,status='complete',finished_unix=time.time())
    write_json(output,state)
    return state


if __name__=='__main__':
    validate(ROOT/'reports/geo_h5ad_full_count_validation_20261127.json')
