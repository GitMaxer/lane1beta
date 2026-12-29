"""Audit P03b only from local native receipts. Publish scalar aggregates."""
import argparse,hashlib,json,math,statistics
from pathlib import Path
import audit
SEEDS=(4041,4043);MODES=('stock','projection','dose')
audit.ATTR.update({4041:(('silver','yellow','white'),('orange','black','brown')),4043:(('amber','violet','green'),('red','blue','purple'))})
def verify(d,vocab):
 seed=d['seed'];mode=d['mode'];assert seed in SEEDS and mode in MODES
 rows=d['lessons'];p=d['panels'];records=d['credit']
 assert len(rows)==4 and [x['key']for x in rows]==['0:0:train','0:1:train','1:0:train','1:1:train'] and set(p)=={'initial','L1','L2','L4'}
 assert sum(x['updates']for x in rows)==len(records)==sum(len(x['credit'])for x in rows)
 assert sum([x['credit']for x in rows],[])==records
 stable={}
 for x in rows+sum([q['rows']for q in p.values()],[]):
  k=x['prep']['row'];assert stable.setdefault(k,x['prep']['selected'])==x['prep']['selected']
 for x in rows:audit.verify_call(x,True,seed,vocab)
 for k,q in p.items():
  assert len(q['rows'])==4 and {x['key']for x in q['rows']}=={f'{i}:{j}:held'for i in (0,1)for j in (0,1)}
  for x in q['rows']:audit.verify_call(x,False,seed,vocab)
 bank=0
 for x in records:
  assert 0<=x['rank']<=x['protected']<=bank<=8
  assert 0<=x['norm_ratio']<=1.00001
  assert abs(x['actual_norm_ratio']-(1 if mode=='stock'else x['norm_ratio']))<2e-6
  assert all(math.isfinite(x[k])and x[k]>=0 for k in ('max_abs_protected_logit_drift','max_abs_protected_dot','applied_norm'))
  bank+=int(x['locally_qualified']and bank<8);assert x['bank_size']==bank
 protected=[x for x in records if x['protected']]
 summary={k:audit.summarize_panel(q,True)for k,q in p.items()}
 def get(panel,key):return next(x for x in p[panel]['rows']if x['key']==key)
 old1=get('L1','0:0:held');old2=get('L2','0:0:held');new2=get('L2','0:1:held')
 early=dict(old_was_acquired=not get('initial','0:0:held')['exact']and old1['exact'],old_after_other=old2['exact'],new_after_other=new2['exact'],L4_first_partner_exact=sum(get('L4',f'{i}:0:held')['exact']for i in (0,1)),L4_second_partner_exact=sum(get('L4',f'{i}:1:held')['exact']for i in (0,1)))
 return dict(seed=seed,mode=mode,native_free_calls=sum(len(q['rows'])for q in p.values()),ticks=sum(x['ticks']for x in rows+sum([q['rows']for q in p.values()],[])),updates=sum(x['updates']for x in rows),panels=summary,early=early,credit=dict(calls=len(records),protected_calls=len(protected),locally_qualified=sum(x['locally_qualified']for x in records),mean_actual_norm_ratio=audit.mean([x['actual_norm_ratio']for x in protected]),max_protected_logit_drift=max((x['max_abs_protected_logit_drift']for x in protected),default=0),mean_protected_logit_drift=audit.mean([x['max_abs_protected_logit_drift']for x in protected]),max_protected_dot=max((x['max_abs_protected_dot']for x in protected),default=0),min_residual_norm_ratio=min((x['norm_ratio']for x in protected),default=1)))
def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 f=a.assets/'data/gpt2/vocab.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
 vocab=json.loads(f.read_text());r=[]
 for seed in SEEDS:
  for mode in MODES:
   d=json.loads((a.raw/f'{seed}_{mode}.json').read_text());z=verify(d,vocab);r.append(z)
 out=dict(status='NATIVE_TRAINING_ONLY_CREDIT_PREFLIGHT',release=False,arms=r,physical_ticks=sum(z['ticks']for z in r),sll_updates=sum(z['updates']for z in r),native_free_calls=sum(z['native_free_calls']for z in r))
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(out['physical_ticks'],out['sll_updates'],out['native_free_calls'])
 for z in r:print(z['seed'],z['mode'],[(k,v['exact'],v['first'],v['eventful'])for k,v in z['panels'].items()],z['credit'],z['early'])
if __name__=='__main__':main()
