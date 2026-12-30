"""Independent native matched A replay and B gate/retention audit."""
import argparse,hashlib,importlib.util,json,math,statistics
from pathlib import Path
src=Path(__file__).resolve().parents[1]/'purple_context_v4'/'audit.py'
spec=importlib.util.spec_from_file_location('p04audit',src);a4=importlib.util.module_from_spec(spec);spec.loader.exec_module(a4)
a3=a4.a3;SEEDS=(4101,4103);MODES=('hard','dose')
a3.ATTR.update({4101:(('black','peach','copper'),('green','white','violet')),4103:(('orange','silver','brown'),('blue','cream','red'))})
def verify(d,vocab):
 seed=d['seed'];mode=d['mode'];assert seed in SEEDS and mode in MODES and d['source_only_bank']
 p=d['panels'];a=d['lessons'];b=d['B_lessons'];assert len(a)==32
 for rnd in range(1,9):
  zs=[x for x in a if x['wave']==rnd];assert len(zs)==4 and {x['key']for x in zs}=={f'{i}:{j}:train'for i,j in ((0,0),(0,1),(1,0),(1,1))}
 names={'initial','A2','A4','A8'}
 gate=not any(x['exact']for x in p['initial']['rows'])and all(x['eventful']for x in p['initial']['rows'])and all(x['exact']for x in p['A8']['rows'])
 assert gate==d['gate'];b_gate=False
 if gate:
  names.add('B0');b_gate=all(x['eventful']and not x['exact']for x in p['B0']['rows'])
 assert b_gate==d['B_gate']
 if b_gate:
  assert len(b)==16;names|={n for t in (2,4,8)for n in ('A_after_B'+str(t),'B'+str(t))}
  for rnd in range(9,17):
   zs=[x for x in b if x['wave']==rnd];assert len(zs)==2 and {x['key']for x in zs}=={'0:2:train','1:2:train'}
 else:assert not b
 assert set(p)==names
 ac={f'{i}:{j}:held'for i in (0,1)for j in (0,1)};bc={'0:2:held','1:2:held'}
 for n,q in p.items():assert {x['key']for x in q['rows']}==(bc if n.startswith('B')else ac)and len(q['rows'])==(2 if n.startswith('B')else 4)
 calls=a+b+sum([q['rows']for q in p.values()],[]);stable={}
 for x in calls:
  k=x['prep']['row'];assert stable.setdefault(k,x['prep']['selected'])==x['prep']['selected']
 for x in a+b:a3.verify_call(x,True,seed,vocab)
 for q in p.values():
  for x in q['rows']:a3.verify_call(x,False,seed,vocab)
 bank=set();rs=[]
 for x in a+b:
  assert x['updates']==len(x['credit'])
  for q in x['credit']:
   k=(x['key'],q['position']);assert 0<=q['rank']<=q['protected']<=len(bank)<=12
   ratio=q['residual_ratio'];sc=q['comp_scale'];assert 0<=ratio<=1.00001
   cal=1. if ratio<=1e-8 else min(3.,1./min(1.,ratio)**2,1.5/min(1.,ratio));assert abs(sc-cal)<1e-6
   norm=ratio*sc;lever=norm if mode=='dose'and x in b else ratio*ratio*sc
   assert abs(q['actual_norm_ratio']-norm)<3e-6 and abs(q['self_leverage']-lever)<3e-6
   assert q['inserted']==(q['locally_qualified'] and k not in bank)
   if q['inserted']:bank.add(k)
   assert q['bank_size']==len(bank)
   if x in b:rs.append(q)
 pp=[q for q in rs if q['protected']];mean=lambda r:statistics.mean(r)if r else None
 credit=dict(calls=len(rs),rank_max=max((q['rank']for q in rs),default=0),bank_size=len(bank),locally_qualified=sum(q['locally_qualified']for q in rs),mean_norm=mean([q['actual_norm_ratio']for q in pp]),mean_leverage=mean([q['self_leverage']for q in pp]),max_logit_drift=max((q['max_abs_protected_logit_drift']for q in rs),default=0))
 return dict(seed=seed,mode=mode,gate=gate,B_gate=b_gate,panels={k:a3.summarize_panel(q,not k.startswith('B'))for k,q in p.items()},A_updates=sum(x['updates']for x in a),B_updates=len(rs),B_eventful_positions=sum(y['eventful']for x in b for y in x['learn']),B_scored_positions=sum(y['loss_status']=='scored'for x in b for y in x['learn']),credit=credit,ticks=sum(x['ticks']for x in calls),free_calls=sum(len(q['rows'])for q in p.values()))
def pair(h,d):
 assert h['seed']==d['seed']and h['mode']=='hard'and d['mode']=='dose'and h['lessons']==d['lessons']
 for k in ('initial','A2','A4','A8'):
  assert h['panels'][k]==d['panels'][k]
 assert h['gate']==d['gate'] and h['B_gate']==d['B_gate']
 if h['gate']:assert h['panels']['B0']==d['panels']['B0']
def main():
 ap=argparse.ArgumentParser();ap.add_argument('raw',type=Path);ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 f=a.assets/'data/gpt2/vocab.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
 vocab=json.loads(f.read_text());r=[]
 for seed in SEEDS:
  h,d=[json.loads((a.raw/f'{seed}_{m}.json').read_text())for m in MODES];pair(h,d);r.extend(verify(x,vocab)for x in (h,d))
 out=dict(status='INDEPENDENT_PROSPECTIVE_PAIRED_CONTINUAL_RELATIONAL_LEARNING',released=False,matched_A_seed_pairs=len(SEEDS),physical_ticks=sum(z['ticks']for z in r),sll_updates=sum(z['A_updates']+z['B_updates']for z in r),native_free_calls=sum(z['free_calls']for z in r),arms=r)
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(out['physical_ticks'],out['sll_updates'],out['native_free_calls'])
 for z in r:print(z['seed'],z['mode'],'gate',z['gate'],z['B_gate'],[(k,v['exact'],v['eventful'])for k,v in z['panels'].items()],z['credit'])
if __name__=='__main__':main()
