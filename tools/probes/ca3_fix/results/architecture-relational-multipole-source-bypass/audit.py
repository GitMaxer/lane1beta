import json,gzip,sys,collections
from pathlib import Path
w=Path(sys.argv[1]);out={}
for arm in ('neutral','true','swapped'):
 tag='2391-'+arm;n=list(map(json.loads,gzip.open(w/f'{tag}-results'/f'{tag}-main.jsonl.gz','rt')))
 train=[];free=[]
 for z in n:
  if z['stage']not in ('free','train'):continue
  p=z['preps'];m=z['mods'];single=sum(len(v['poles'])==1 for v in p);multiple=sum(len(v['poles'])>1 for v in p);assert all(len(v['poles'])>=1 for v in p)
  assert len(m)==single and all(r['qualified']for r in m)
  r={'label':z.get('label'),'wave':z.get('wave'),'case':z.get('case'),'prep_count':len(p),'single_pole_calls':single,'multipole_calls':multiple,'source_residual_calls':len(m),'all_observed_qualified':all(r['qualified']for r in m)}
  (train if z['stage']=='train'else free).append(r)
 out[tag]={'train':train,'initial':{k:sum(z[k]for z in free if z['label']=='initial')for k in ('prep_count','single_pole_calls','multipole_calls','source_residual_calls')},'after_training':{k:sum(z[k]for z in free if z['label']=='after_training')for k in ('prep_count','single_pole_calls','multipole_calls','source_residual_calls')},'actual_free_receipts':free}
print(json.dumps(out,indent=2))
