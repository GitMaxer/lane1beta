"""Audit P04a raw native receipts, output scalar aggregates only."""
import argparse,hashlib,importlib.util,json,math,statistics
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'purple_context_v3'/'audit.py'
spec=importlib.util.spec_from_file_location('purple_p03_audit',p);a3=importlib.util.module_from_spec(spec);spec.loader.exec_module(a3)
SEEDS=(4051,4053);MODES=('stock','projection','compensated','dose')
a3.ATTR.update({4051:(('pink','gold','navy'),('green','brown','white')),4053:(('blue','amber','coral'),('red','silver','plum'))})
def mean(x):return statistics.mean(x)if x else None
def verify(d,vocab):
 seed=d['seed'];mode=d['mode'];assert seed in SEEDS and mode in MODES and d['source_only_bank']
 p=d['panels'];lessons=d['lessons'];b=d['B_lessons'];records=d['credit']
 assert len(lessons)==16
 for rnd in range(1,5):
  z=[r for r in lessons if r['wave']==rnd];assert len(z)==4 and {r['key']for r in z}=={f'{i}:{j}:train'for i in (0,1)for j in (0,1)}
 assert lessons[0]['key']=='0:0:train'and lessons[1]['key']=='0:1:train'
 names={'initial','L1','L2','L4','A2','A4'};assert set(p)>=names
 akeys={f'{i}:{j}:held'for i in (0,1)for j in (0,1)}
 for n in names:assert {x['key']for x in p[n]['rows']}==akeys and len(p[n]['rows'])==4
 gate=not any(x['exact']for x in p['initial']['rows'])and all(x['eventful']for x in p['initial']['rows'])and all(x['exact']for x in p['A4']['rows'])
 assert gate==d['gate']
 if gate:
  assert len(b)==4;names.update(('B0','A_after_B','B2'))
  assert {x['key']for x in p['B0']['rows']}=={x['key']for x in p['B2']['rows']}=={'0:2:held','1:2:held'}
  assert {x['key']for x in p['A_after_B']['rows']}==akeys
 else:assert not b
 assert set(p)==names
 allcalls=lessons+b+sum([q['rows']for q in p.values()],[]);stable={}
 for x in allcalls:
  k=x['prep']['row'];assert stable.setdefault(k,x['prep']['selected'])==x['prep']['selected']
 for x in lessons+b:a3.verify_call(x,True,seed,vocab)
 for k,q in p.items():
  for x in q['rows']:a3.verify_call(x,False,seed,vocab)
 assert all(d['negative'].values())
 assert sum(x['updates']for x in lessons+b)==len(records)==sum(len(x['credit'])for x in lessons+b)
 assert sum([x['credit']for x in lessons+b],[])==records
 bank=set()
 for x in lessons+b:
  for q in x['credit']:
   key=(x['key'],q['position']);assert q['position']in (0,1)
   assert 0<=q['rank']<=q['protected']<=len(bank)<=12
   ratio=q['residual_ratio'];sc=q['comp_scale'];assert 0<=ratio<=1.00001
   cal=1. if ratio<=1e-8 else min(3.,1./min(1.,ratio)**2,1.5/min(1.,ratio))
   assert abs(cal-sc)<1e-6
   norm={'stock':1.,'projection':ratio,'compensated':ratio*sc,'dose':ratio*sc}[mode]
   leverage={'stock':1.,'projection':ratio**2,'compensated':ratio**2*sc,'dose':ratio*sc}[mode]
   assert abs(q['actual_norm_ratio']-norm)<3e-6 and abs(q['self_leverage']-leverage)<3e-6
   assert all(math.isfinite(q[k])and q[k]>=0 for k in ('max_abs_protected_logit_drift','max_abs_protected_dot','applied_norm'))
   assert q['inserted']==(q['locally_qualified'] and key not in bank)
   if q['inserted']:bank.add(key)
   assert q['bank_size']==len(bank)
 panels={k:a3.summarize_panel(q,k not in ('B0','B2'))for k,q in p.items()}
 def find(name,key):return next(x for x in p[name]['rows']if x['key']==key)
 early=dict(old_was_acquired=not find('initial','0:0:held')['exact']and find('L1','0:0:held')['exact'],old_after_other=find('L2','0:0:held')['exact'],new_after_other=find('L2','0:1:held')['exact'])
 for name in ('L4','A2','A4'):
  early[name+'_first_partner_exact']=sum(find(name,f'{i}:0:held')['exact']for i in (0,1))
  early[name+'_second_partner_exact']=sum(find(name,f'{i}:1:held')['exact']for i in (0,1))
 protected=[q for q in records if q['protected']]
 def stats(rr):
  cos=[x['phase_cos']for x in rr if x['phase_cos']is not None]
  return dict(lessons=len(rr),updates=sum(x['updates']for x in rr),positions=sum(len(x['learn'])for x in rr),eventful=sum(y['eventful']for x in rr for y in x['learn']),scored=sum(y['loss_status']=='scored'for x in rr for y in x['learn']),blocked=sum(x['blocked']for x in rr),ticks=sum(x['ticks']for x in rr),phase_cos_mean=mean(cos),phase_cos_n=len(cos))
 cr=dict(calls=len(records),protected_calls=len(protected),locally_qualified=sum(q['locally_qualified']for q in records),bank_size=len(bank),mean_actual_norm_ratio=mean([q['actual_norm_ratio']for q in protected]),mean_residual_ratio=mean([q['residual_ratio']for q in protected]),mean_self_leverage=mean([q['self_leverage']for q in protected]),min_self_leverage=min((q['self_leverage']for q in protected),default=1.),max_protected_logit_drift=max((q['max_abs_protected_logit_drift']for q in protected),default=0),mean_protected_logit_drift=mean([q['max_abs_protected_logit_drift']for q in protected]),max_protected_dot=max((q['max_abs_protected_dot']for q in protected),default=0),min_residual_norm_ratio=min((q['residual_ratio']for q in protected),default=1))
 return dict(seed=seed,mode=mode,gate=gate,panels=panels,A=stats(lessons),B=stats(b),early=early,credit=cr,stable_rows=len(stable),ticks=sum(x['ticks']for x in allcalls),native_free_calls=sum(len(q['rows'])for q in p.values()),negatives_passed=sum(d['negative'].values()))
def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 f=a.assets/'data/gpt2/vocab.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
 vocab=json.loads(f.read_text());r=[]
 for seed in SEEDS:
  for mode in MODES:
   d=json.loads((a.raw/f'{seed}_{mode}.json').read_text());z=verify(d,vocab);r.append(z)
 out=dict(status='NATIVE_COMPENSATED_CREDIT_FACTORIAL',source_only_bank=True,release=False,arms=r,physical_ticks=sum(z['ticks']for z in r),sll_updates=sum(z['A']['updates']+z['B']['updates']for z in r),native_free_calls=sum(z['native_free_calls']for z in r))
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(out['physical_ticks'],out['sll_updates'],out['native_free_calls'])
 for z in r:print(z['seed'],z['mode'],'A_GATE',z['gate'],[(k,v['exact'],v['first'],v['eventful'])for k,v in z['panels'].items()],z['credit'],z['early'])
if __name__=='__main__':main()
