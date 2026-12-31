"""Exact shared-source A replay, enrollment/frame invariance, new-context B."""
import argparse,hashlib,importlib.util,json,statistics
from pathlib import Path
src=Path(__file__).resolve().parents[1]/'purple_context_v5'/'audit.py'
spec=importlib.util.spec_from_file_location('p05audit',src);a5=importlib.util.module_from_spec(spec);spec.loader.exec_module(a5)
SEEDS=(4091,4093);MODES=('fixed','recenter','novel');NAMES={4091:('Laura','David','Anna','John'),4093:('Emma','Paul','Sarah','Peter')}
def target(k,vocab):
 ci,ni=a5.key(k);return vocab['Ġ'+a5.NAMES[(ni+(1 if ci==0 else -1 if ci==1 else 2))%4]]
a5.target=target
def paired(a,b):
 x={z['key']:z for z in a['rows']};y={z['key']:z for z in b['rows']};assert set(x)==set(y)
 z=[]
 for k in sorted(x):
  i,j=x[k],y[k];assert i['prep']['row']==j['prep']['row']and i['prep']['selected']==j['prep']['selected']
  p,q=i['reads'][0],j['reads'][0];d={n:int(p['capture'][n]==q['capture'][n])for n in ('before','mixed','encoded')}
  d.update(read=int(p['read']==q['read']),scores=int(p['logits']==q['logits']),winner=int(p['winner']==q['winner']),exact=int(i['exact']==j['exact']),eventful=int(p['eventful']==q['eventful']))
  z.append(d)
 return {k:sum(r[k]for r in z)for k in z[0]}
def verify(d,prior,vocab):
 seed=d['seed'];mode=d['mode'];assert seed in SEEDS and mode in MODES and d['verified_A_replay']and d['policy_no_owner_write']and isinstance(d['registered_same_owner'],bool)and d['source_only_bank'];a5.NAMES=NAMES[seed]
 p=d['panels'];a=d['lessons'];b=d['B_lessons'];assert len(a)==16 and a==prior['lessons']and prior['gate']
 names={'initial','L1','L2','L4','A2','A4'}
 for n in names:assert p[n]==prior['panels'][n]
 assert all(x['exact']for x in p['A4']['rows'])
 names |= {'A_registered','A_geometry','B0'}
 bg=all(x['eventful']and not x['exact']for x in p['B0']['rows']);assert bg==d['B_gate']
 if bg:
  assert len(b)==16;names|={n for t in (2,4,8)for n in ('A_after_B'+str(t),'B'+str(t))}
  for rnd in range(5,13):
   zs=[x for x in b if x['wave']==rnd];assert len(zs)==2 and {x['key']for x in zs}=={'train-2-0-giver-0','train-2-1-giver-0'}
 else:assert not b
 assert set(p)==names
 ac={f'held-{j}-{i}-giver'for i in (0,1)for j in (0,1)};bc={'held-2-0-giver','held-2-1-giver'}
 for n,q in p.items():assert {x['key']for x in q['rows']}==(bc if n.startswith('B')else ac)and len(q['rows'])==(2 if n.startswith('B')else 4)
 calls=a+b+sum([q['rows']for q in p.values()],[]);stable={}
 for x in calls:
  k=x['prep']['row'];assert stable.setdefault(k,x['prep']['selected'])==x['prep']['selected']
 for x in a+b:a5.verify_call(x,True,vocab)
 for q in p.values():
  for x in q['rows']:a5.verify_call(x,False,vocab)
 bank=set();rs=[]
 for x in a+b:
  assert x['updates']==len(x['credit'])
  for q in x['credit']:
   k=(x['key'],q['position']);assert 0<=q['rank']<=q['protected']<=len(bank)<=12
   ratio=q['residual_ratio'];sc=q['comp_scale'];assert 0<=ratio<=1.00001
   cal=1. if ratio<=1e-8 else min(3.,1./min(1.,ratio)**2,1.5/min(1.,ratio));assert abs(sc-cal)<1e-6
   assert abs(q['actual_norm_ratio']-ratio*sc)<3e-6 and abs(q['self_leverage']-ratio*ratio*sc)<3e-6
   assert q['inserted']==(q['locally_qualified'] and k not in bank)
   if q['inserted']:bank.add(k)
   assert q['bank_size']==len(bank)
   if x in b:rs.append(q)
 pp=[q for q in rs if q['protected']];mean=lambda r:statistics.mean(r)if r else None
 return dict(seed=seed,mode=mode,registered_same_owner=d['registered_same_owner'],policy_no_owner_write=d['policy_no_owner_write'],B_gate=bg,registration_equality=paired(p['A4'],p['A_registered']),policy_equality=paired(p['A4'],p['A_geometry']),panels={k:a5.summarize(q)for k,q in p.items()},A_updates=sum(x['updates']for x in a),B_updates=len(rs),ticks=sum(x['ticks']for x in calls),free_calls=sum(len(q['rows'])for q in p.values()),credit=dict(bank_size=len(bank),mean_leverage=mean([q['self_leverage']for q in pp]),mean_norm=mean([q['actual_norm_ratio']for q in pp]),max_logit_drift=max((q['max_abs_protected_logit_drift']for q in rs),default=0)))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('raw',type=Path);ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--prior',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 f=a.assets/'data/gpt2/vocab.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
 vocab=json.loads(f.read_text());r=[]
 for seed in SEEDS:
  prior=json.loads((a.prior/f'{seed}_center.json').read_text())
  for mode in MODES:r.append(verify(json.loads((a.raw/f'{seed}_{mode}.json').read_text()),prior,vocab))
 out=dict(status='EXPOSED_ACQUIRED_SEED_CONTEXT_ENROLLMENT_FACTORIAL',release=False,physical_ticks=sum(z['ticks']for z in r),sll_updates=sum(z['A_updates']+z['B_updates']for z in r),native_free_calls=sum(z['free_calls']for z in r),arms=r)
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(out['physical_ticks'],out['sll_updates'],out['native_free_calls'])
 for z in r:print(z['seed'],z['mode'],'owner_equal',z['registered_same_owner'],'registered',z['registration_equality'],'policy',z['policy_equality'],[(k,v['exact'],v['eventful'])for k,v in z['panels'].items()if k in ('A4','A_registered','A_geometry','B0')or k.startswith(('A_after','B'))])
if __name__=='__main__':main()
