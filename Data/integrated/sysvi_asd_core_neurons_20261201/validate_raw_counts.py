from pathlib import Path
import json,time,hashlib,h5py,numpy as np
out=Path(__file__).parent
source=Path('/inputs/collaborator-model/data/processed/integrated/v0_neurons.h5ad')
start=time.monotonic()
report={'complete':False,'stage':'validating','arrays':{}}
def save():
 p=out/'validation_raw_counts.json';t=p.with_suffix('.json.tmp');t.write_text(json.dumps(report,indent=2)+'\n');t.replace(p)
save()
try:
 with h5py.File(source,'r') as original,h5py.File(out/'sysvi_integrated.h5ad','r') as saved:
  assert np.array_equal(original['X'].attrs['shape'],saved['X'].attrs['shape'])
  for name in ['data','indices','indptr']:
   a,b=original['X'][name],saved['X'][name]
   assert a.shape==b.shape and a.dtype==b.dtype
   digest=hashlib.sha256();n=len(a);step=4*1024*1024
   for offset in range(0,n,step):
    x=a[offset:offset+step];y=b[offset:offset+step]
    assert np.array_equal(x,y), f'Original count CSR array changed: {name} at {offset}'
    digest.update(x.tobytes())
    report.update(array=name,verified_elements=min(offset+step,n),array_elements=n,elapsed_seconds=round(time.monotonic()-start,1));save()
   report['arrays'][name]={'n_elements':n,'dtype':str(a.dtype),'sha256':digest.hexdigest(),'exactly_equal':True}
   print('VERIFIED',name,n,flush=True)
 report.update(complete=True,stage='complete',all_raw_count_values_identical=True,elapsed_seconds=round(time.monotonic()-start,1));save()
 print('RAW_COUNTS_VERIFIED',json.dumps(report),flush=True)
except BaseException as error:
 report.update(complete=False,stage='failed',error=repr(error),elapsed_seconds=round(time.monotonic()-start,1));save();raise
