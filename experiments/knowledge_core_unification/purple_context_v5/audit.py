"""Audit shared-panel subset native acquisition; only aggregate scalars."""
import argparse,hashlib,importlib.util,json,math,statistics
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'purple_context_v3'/'audit.py'
spec=importlib.util.spec_from_file_location('p03audit',p);a3=importlib.util.module_from_spec(spec);spec.loader.exec_module(a3)
NAMES=('Mia','Ada','Eve','Ivy');EOS=50256;SEEDS=(4071,4073);MODES=('stock','projection','compensated')
def key(k):
 z=k.split('-');assert z[0]in ('train','held')and z[3]=='giver'
 ci,ni=int(z[1]),int(z[2]);return ci,ni
def target(k,vocab):
 ci,ni=key(k);return vocab['Ġ'+NAMES[(ni+(1 if ci==0 else -1))%4]]
def verify_call(x,train,vocab):
 ci,ni=key(x['key']);assert x['prep']['row']==ni and x['prep']['status']=='exact_same_lease_row_candidate'
 assert len(x['reads'])==len(x['metrics']);fs=[f[0]for q in x['reads']for f in q['frames']]
 assert len(fs)<=x['ticks']and all(a<b for a,b in zip(fs,fs[1:]))
 t=target(x['key'],vocab)
 for r,m in zip(x['reads'],x['metrics']):
  assert r['vocab']==50257 and r['applied'] and r['capture']['applied']
  assert r['pos']==m['position'] and r['eventful']==m['eventful']
  assert m['correct_prefix']==(not r['prefix'] if r['pos']==0 else r['prefix']==[t])
  assert abs(m['content_minus_eos']+m['eos_minus_content'])<1e-10
  assert abs(m['content_minus_other']-m['eos_minus_other']-m['content_minus_eos'])<1e-9
 if train:assert sum(z['updates']for z in x['learn'])==x['updates']
 else:
  assert x['restored']and not x['learn']
  exact=x['emitted']==[t]and x['decisions']==[t,EOS]and x['eventful']and x['eos']
  assert x['exact']==exact and x['first']==(bool(x['decisions'])and x['decisions'][0]==t)
def summarize(q):
 z=dict(rows=q['rows'],partner_cosines=q['context_cosines'])
 r=a3.summarize_panel(z,False)
 groups={}
 for x in q['rows']:groups.setdefault(key(x['key'])[1],[]).append(x)
 pairs=[]
 for ni,xs in groups.items():
  if len(xs)==2:
   a,b=xs;assert a['prep']['row']==b['prep']['row']and a['prep']['selected']==b['prep']['selected']
   x,y=a['reads'][0],b['reads'][0]
   p={name:x['capture'][name]!=y['capture'][name]for name in ('before','mixed','encoded')}
   for idx,n in ((1,'router'),(2,'mesh'),(3,'spikes')):p[n]=[f[idx]for f in x['frames']]!=[f[idx]for f in y['frames']]
   p.update(read=x['read']!=y['read'],scores=x['logits']!=y['logits'],winner=x['winner']!=y['winner'],both_eventful=x['eventful']and y['eventful'],both_exact=a['exact']and b['exact']);pairs.append(p)
 r['context_pairs']={k:sum(p[k]for p in pairs)for k in pairs[0]}if pairs else {}
 return r
def verify(d,vocab):
 seed=d['seed'];mode=d['mode'];assert seed in SEEDS and mode in MODES and d['source_only_bank']
 p=d['panels'];lessons=d['lessons'];b=d['B_lessons'];records=d['credit']
 assert len(lessons)==16
 for rnd in range(1,5):
  zs=[x for x in lessons if x['wave']==rnd];assert len(zs)==4 and {x['key']for x in zs}=={f'train-{j}-{i}-giver-0'for i in (0,1)for j in (0,1)}
 names={'initial','L1','L2','L4','A2','A4'};assert set(p)>=names
 for n in names:assert {x['key']for x in p[n]['rows']}=={f'held-{j}-{i}-giver'for i in (0,1)for j in (0,1)}and len(p[n]['rows'])==4
 gate=not any(x['exact']for x in p['initial']['rows'])and all(x['eventful']for x in p['initial']['rows'])and all(x['exact']for x in p['A4']['rows']);assert gate==d['gate']
 if gate:
  assert len(b)==4;names.update(('B0','A_after_B','B2'))
  assert {x['key']for x in p['B0']['rows']}=={x['key']for x in p['B2']['rows']}=={'held-0-2-giver','held-1-3-giver'}
 else:assert not b
 assert set(p)==names
 calls=lessons+b+sum([q['rows']for q in p.values()],[]);stable={}
 for x in calls:
  k=x['prep']['row'];assert stable.setdefault(k,x['prep']['selected'])==x['prep']['selected']
 for x in lessons+b:verify_call(x,True,vocab)
 for q in p.values():
  for x in q['rows']:verify_call(x,False,vocab)
 assert d['negative'].count('source_refused')==4 and d['negative'].count('candidate_only_not_fact')==2
 assert len(records)==sum(x['updates']for x in lessons+b)
 assert records==[q for x in lessons+b for q in x['credit']]
 bank=set()
 for x in lessons+b:
  for q in x['credit']:
   k=(x['key'],q['position']);assert 0<=q['rank']<=q['protected']<=len(bank)<=12
   ratio=q['residual_ratio'];sc=q['comp_scale'];assert 0<=ratio<=1.00001
   cal=1. if ratio<=1e-8 else min(3.,1./min(1.,ratio)**2,1.5/min(1.,ratio));assert abs(sc-cal)<1e-6
   norm={'stock':1.,'projection':ratio,'compensated':ratio*sc}[mode];lever={'stock':1.,'projection':ratio**2,'compensated':ratio**2*sc}[mode]
   assert abs(q['actual_norm_ratio']-norm)<3e-6 and abs(q['self_leverage']-lever)<3e-6
   assert q['inserted']==(q['locally_qualified'] and k not in bank)
   if q['inserted']:bank.add(k)
   assert q['bank_size']==len(bank)
 tele=d['window_stats'];assert len(tele['train'])==len(lessons+b)and len(tele['free'])==sum(len(q['rows'])for q in p.values()) and tele['full']==(d['window']!='adaptive')
 for x,y in zip(tele['train'],lessons+b):assert x['updates']==y['updates']
 protected=[q for q in records if q['protected']]
 mean=lambda x:statistics.mean(x)if x else None
 return dict(seed=seed,mode=mode,window=d['window'],gate=gate,panels={k:summarize(q)for k,q in p.items()},updates=len(records),lessons=len(lessons+b),stable_rows=len(stable),ticks=sum(x['ticks']for x in calls),free_calls=sum(len(q['rows'])for q in p.values()),negatives=dict(source_refused=4,candidate_only_not_fact=2),credit=dict(protected_calls=len(protected),locally_qualified=sum(q['locally_qualified']for q in records),bank_size=len(bank),mean_self_leverage=mean([q['self_leverage']for q in protected]),mean_actual_norm_ratio=mean([q['actual_norm_ratio']for q in protected]),max_protected_logit_drift=max((q['max_abs_protected_logit_drift']for q in protected),default=0)),windows=dict(extra_train=sum(x['extra']for x in tele['train']),recovered=sum(x['recovered']for x in tele['train']),extra_free=sum(x['extra']for x in tele['free']),extra_free_ticks=sum(x['extra_ticks']for x in tele['free'])))
def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 f=a.assets/'data/gpt2/vocab.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
 vocab=json.loads(f.read_text());r=[]
 for seed in SEEDS:
  for mode in MODES:r.append(verify(json.loads((a.raw/f'{seed}_{mode}.json').read_text()),vocab))
 out=dict(status='SHARED_SOURCE_PROPOSAL_NATIVE_SUBSET',source_only=True,release=False,arms=r,physical_ticks=sum(z['ticks']for z in r),sll_updates=sum(z['updates']for z in r),native_free_calls=sum(z['free_calls']for z in r))
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(out['physical_ticks'],out['sll_updates'],out['native_free_calls'])
 for z in r:print(z['seed'],z['mode'],'A_GATE',z['gate'],[(k,v['exact'],v['first'],v['eventful'])for k,v in z['panels'].items()],z['credit'])
if __name__=='__main__':main()
