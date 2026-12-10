from pathlib import Path
import subprocess,sys,json,os
from datetime import datetime,timezone,timedelta
root=Path(__file__).resolve().parents[1]
folder=root/'reports/v0_vs_v1'
helper=root/'analysis/kd_evaluation.py'
def status(stage,**facts):
 p=folder/'kd_pipeline_status.json'
 tmp=p.with_suffix('.json.partial')
 tmp.write_text(json.dumps({'stage':stage,'pid':os.getpid(),**facts},ensure_ascii=False,indent=2)+'\n')
 tmp.replace(p)
try:
 backend=json.loads((folder/'protocol.json').read_text())['backend']
 device=backend.get('device','cuda')
 threads=int(backend.get('cpu_threads',16 if device=='cpu' else 4))
 env={**os.environ,**{name:str(threads) for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')},'OMP_DYNAMIC':'FALSE','MKL_DYNAMIC':'FALSE','PYTHONUNBUFFERED':'1'}
 if device=='cpu':
  env['CUDA_VISIBLE_DEVICES']=''
  os.nice(19)
 elif backend.get('evaluation_gpu_uuid'):
  env['CUDA_VISIBLE_DEVICES']=backend['evaluation_gpu_uuid']
 status('starting_selected_backend',backend=backend,started_KST=datetime.now(timezone(timedelta(hours=9))).isoformat(timespec='seconds'))
 for arm in ('v0','v1'):
  status('evaluating_frozen_model',arm=arm,backend=backend)
  with (root/'logs/comparison'/f'{arm}_KD50_{device}.log').open('ab') as log:
   subprocess.run([sys.executable,'-u',str(helper),'--run-arm',arm,'--device',device,'--cpu-threads',str(threads)],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 status('combining_paired_scores')
 with (root/'logs/comparison/KD50_combine.log').open('ab') as log:
  subprocess.run([sys.executable,'-u',str(helper),'--combine'],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 status('complete',complete=True)
except Exception as error:
 status('failed',complete=False,error=repr(error))
 raise
