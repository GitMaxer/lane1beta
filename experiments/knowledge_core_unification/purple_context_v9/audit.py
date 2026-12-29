"""Detached audit of three-context actual native source-only acquisition."""
import argparse,hashlib,importlib.util,json,math,statistics
from pathlib import Path
src=Path(__file__).resolve().parents[1]/'purple_context_v5'/'audit.py'
spec=importlib.util.spec_from_file_location('p05audit',src);a5=importlib.util.module_from_spec(spec);spec.loader.exec_module(a5)
SEEDS=(4111,4113);MODES=('raw','center','sham')
NAMES={4111:('Rachel','Daniel','Sophie','Michael'),4113:('Lucy','Robert','Emily','Henry')}
def vs(k,vocab):
 ci,ni=a5.key(k);return vocab['Ġ'+a5.NAMES[(ni+ci+1)%4]]
a5.target=vs
def panel(q):
 z=a5.a3.summarize_panel(dict(rows=q['rows'],partner_cosines=q['context_cosines']),False)
 pairs=[]
 for i in (0,1):
  for j,k in ((0,1),(0,2),(1,2)):
   a,b=[next(x for x in q['rows']if x['key']==f'held-{h}-{i}-giver')for h in (j,k)]
   assert a['prep']['row']==b['prep']['row']and a['prep']['selected']==b['prep']['selected']
   x,y=a['reads'][0],b['reads'][0]
   p={n:x['capture'][n]!=y['capture'][n]for n in ('before','mixed','encoded')}
   for idx,n in ((1,'router'),(2,'mesh'),(3,'spikes')):p[n]=[f[idx]for f in x['frames']]!=[f[idx]for f in y['frames']]
   p.update(read=x['read']!=y['read'],scores=x['logits']!=y['logits'],winner=x['winner']!=y['winner'],both_eventful=x['eventful']and y['eventful'],both_exact=a['exact']and b['exact']);pairs.append(p)
 z['context_pairs']={k:sum(p[k]for p in pairs)for k in pairs[0]}
 return z
def verify(d,vocab):
 seed=d['seed'];mode=d['mode'];assert seed in SEEDS and mode in MODES and d['source_only_bank'];a5.NAMES=NAMES[seed]
 p=d['panels'];a=d['lessons'];records=d['credit'];assert len(a)==24
 for rnd in range(1,5):
  zs=[x for x in a if x['wave']==rnd];assert len(zs)==6 and {x['key']for x in zs}=={f'train-{j}-{i}-giver-0'for i in (0,1)for j in (0,1,2)}
 assert set(p)=={'initial','L1','L2','L6','A2','A4'}
 for q in p.values():assert {x['key']for x in q['rows']}=={f'held-{j}-{i}-giver'for i in (0,1)for j in (0,1,2)}and len(q['rows'])==6
 calls=a+sum([q['rows']for q in p.values()],[]);stable={}
 for x in calls:
  k=x['prep']['row'];assert stable.setdefault(k,x['prep']['selected'])==x['prep']['selected']
 for x in a:a5.verify_call(x,True,vocab)
 for q in p.values():
  for x in q['rows']:a5.verify_call(x,False,vocab)
 assert records==[q for x in a for q in x['credit']]and len(records)==sum(x['updates']for x in a)
 bank=set()
 for x in a:
  for q in x['credit']:
   k=(x['key'],q['position']);assert 0<=q['rank']<=q['protected']<=len(bank)<=12
   ratio=q['residual_ratio'];sc=q['comp_scale'];assert 0<=ratio<=1.00001
   cal=1. if ratio<=1e-8 else min(3.,1./min(1.,ratio)**2,1.5/min(1.,ratio));assert abs(sc-cal)<1e-6
   assert abs(q['actual_norm_ratio']-ratio*sc)<3e-6 and abs(q['self_leverage']-ratio*ratio*sc)<3e-6
   assert q['inserted']==(q['locally_qualified'] and k not in bank)
   if q['inserted']:bank.add(k)
   assert q['bank_size']==len(bank)
 geo=d['geometry']
 for k in ('before_cosines','after_cosines'):assert len(geo[k])==3 and all(-1.000001<=x<=1.000001 for x in geo[k])
 if mode=='raw':assert geo['before_cosines']==geo['after_cosines']
 pp=[q for q in records if q['protected']];mean=lambda r:statistics.mean(r)if r else None
 return dict(seed=seed,mode=mode,geometry=geo,panels={k:panel(q)for k,q in p.items()},updates=len(records),ticks=sum(x['ticks']for x in calls),free_calls=sum(len(q['rows'])for q in p.values()),credit=dict(bank_size=len(bank),mean_leverage=mean([q['self_leverage']for q in pp]),mean_norm=mean([q['actual_norm_ratio']for q in pp]),max_logit_drift=max(q['max_abs_protected_logit_drift']for q in records)))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('raw',type=Path);ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 f=a.assets/'data/gpt2/vocab.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
 vocab=json.loads(f.read_text());r=[]
 for seed in SEEDS:
  for mode in MODES:r.append(verify(json.loads((a.raw/f'{seed}_{mode}.json').read_text()),vocab))
 out=dict(status='THREE_CONTEXT_PROSPECTIVE_NATIVE_FACTORIAL',release=False,physical_ticks=sum(z['ticks']for z in r),sll_updates=sum(z['updates']for z in r),native_free_calls=sum(z['free_calls']for z in r),arms=r)
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(out['physical_ticks'],out['sll_updates'],out['native_free_calls'])
 for z in r:print(z['seed'],z['mode'],'source angles',z['geometry'],[(k,v['exact'],v['eventful'],v['partner_cosine_mean'],v['mean_content_vs_other'])for k,v in z['panels'].items()if k in ('initial','A4')],z['credit'])
if __name__=='__main__':main()
