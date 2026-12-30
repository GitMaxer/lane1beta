"""Detached audit on matched, retrained A and extended B trajectories."""
import argparse,hashlib,importlib.util,json,math,statistics
from pathlib import Path
src=Path(__file__).resolve().parents[1]/'purple_context_v4'/'audit.py'
spec=importlib.util.spec_from_file_location('p04audit',src);a4=importlib.util.module_from_spec(spec);spec.loader.exec_module(a4)
a3=a4.a3;SEED=4063;MODES=('hard','margin','dose')
a3.ATTR[SEED]=( ('bronze','pink','navy'),('gold','gray','rust') )
def verify(d,prior,vocab):
 seed=d['seed'];mode=d['mode'];assert seed==SEED and mode in MODES and d['verified_A_replay']and d['source_only_bank']
 p=d['panels'];a=d['lessons'];b=d['B_lessons']
 assert len(a)==16 and a==prior['lessons']and len(b)==16
 A=('initial','L1','L2','L4','A2','A4','B0')
 for n in A:assert p[n]==prior['panels'][n]
 assert all(x['exact'] for x in p['A4']['rows'])and not any(x['exact']for x in p['initial']['rows']+p['B0']['rows'])and all(x['eventful']for x in p['B0']['rows'])
 assert set(p)==set(A)|{n for t in (2,4,8)for n in ('A_after_B'+str(t),'B'+str(t))}
 assert d['verified_hard_B2_replay']==(mode=='hard')
 if mode=='hard':
  assert b[:4]==prior['B_lessons']and p['A_after_B2']==prior['panels']['A_after_B']and p['B2']==prior['panels']['B2']
 for rnd in range(5,13):
  z=[r for r in b if r['wave']==rnd];assert len(z)==2 and {r['key']for r in z}=={'0:2:train','1:2:train'}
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
   assert 0<=q['residual_ratio']<=1.00001
   assert 0<=q['actual_norm_ratio']<=1.500003
   assert q['inserted']==(q['locally_qualified'] and k not in bank)
   if q['inserted']:bank.add(k)
   assert q['bank_size']==len(bank)
   if x in b:
    rs.append(q)
    if mode=='hard':
     r=q['residual_ratio'];s=q['comp_scale'];assert abs(q['actual_norm_ratio']-r*s)<3e-6 and abs(q['self_leverage']-r*r*s)<3e-6
    else:
     assert 0<=q['parallel_release']<=1. and 0<=q['floor_violations']<=q['protected'] and q['max_floor_violation']>=0.
     if mode=='dose':assert abs(q['self_leverage']-q['actual_norm_ratio'])<3e-6
     else:
      r=q['residual_ratio'];l=q['parallel_release'];s=q['comp_scale'];assert abs(q['self_leverage']-(r*r*s+l*(1.-r*r)))<5e-6
      assert abs(q['actual_norm_ratio']**2-(r*r*s*s+l*l*(1.-r*r)))<8e-6
    assert all(math.isfinite(q[k])and q[k]>=0 for k in ('max_abs_protected_logit_drift','max_abs_protected_dot','applied_norm'))
 pp=[q for q in rs if q['protected']];mean=lambda r:statistics.mean(r)if r else None
 credit=dict(calls=len(rs),rank_max=max(q['rank']for q in rs),bank_size=len(bank),locally_qualified=sum(q['locally_qualified']for q in rs),mean_norm=mean([q['actual_norm_ratio']for q in pp]),mean_leverage=mean([q['self_leverage']for q in pp]),max_logit_drift=max(q['max_abs_protected_logit_drift']for q in rs))
 if mode!='hard':credit.update(released_steps=sum(q['parallel_release']>1e-8 for q in rs),mean_release=mean([q['parallel_release']for q in pp]),floor_violations=sum(q['floor_violations']for q in rs),floor_preexisting_below=sum(q['floor_preexisting_below']for q in rs),max_floor_violation=max(q['max_floor_violation']for q in rs),fallback=sum(q['fallback']for q in rs))
 return dict(seed=seed,mode=mode,verified_A_replay=True,verified_hard_B2_replay=mode=='hard',panels={k:a3.summarize_panel(q,not k.startswith('B'))for k,q in p.items()},A_updates=sum(x['updates']for x in a),B_updates=len(rs),B_eventful_positions=sum(y['eventful']for x in b for y in x['learn']),B_scored_positions=sum(y['loss_status']=='scored'for x in b for y in x['learn']),credit=credit,ticks=sum(x['ticks']for x in calls),free_calls=sum(len(q['rows'])for q in p.values()))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('raw',type=Path);ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--prior',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 f=a.assets/'data/gpt2/vocab.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
 vocab=json.loads(f.read_text());prior=json.loads(a.prior.read_text());r=[verify(json.loads((a.raw/f'{m}.json').read_text()),prior,vocab)for m in MODES]
 out=dict(status='EXPOSED_SEED_PAIRED_CONTINUAL_RELATIONAL_LEARNING',released=False,physical_ticks=sum(z['ticks']for z in r),sll_updates=sum(z['A_updates']+z['B_updates']for z in r),native_free_calls=sum(z['free_calls']for z in r),arms=r)
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(out['physical_ticks'],out['sll_updates'],out['native_free_calls'])
 for z in r:print(z['mode'],[(k,v['exact'],v['eventful'])for k,v in z['panels'].items()if k in ('A4','B0')or k.startswith(('A_after','B'))],z['credit'])
if __name__=='__main__':main()
