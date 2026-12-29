"""Detached audit with independently reconstructed directed relation targets."""
import argparse,collections,hashlib,importlib.util,json,statistics
from pathlib import Path
src=Path(__file__).resolve().parents[1]/'purple_context_v5'/'audit.py'
spec=importlib.util.spec_from_file_location('p05audit',src);a5=importlib.util.module_from_spec(spec);spec.loader.exec_module(a5)
SEEDS=(4121,4123);MODES=('forward','paired');EOS=50256
NAMES={4121:('Jane','Chris','Linda','Simon'),4123:('Susan','Andrew','Martha','William')}
def key(k):
 z=k.split('-');assert z[0]in ('train','held')and z[3]in ('giver','receiver')
 return int(z[1]),int(z[2]),z[3]
def target(k,vocab,seed):
 ci,ni,role=key(k);step=1 if ci==0 else -1
 return vocab['Ġ'+NAMES[seed][(ni+(step if role=='giver'else-step))%4]]
def verify_call(x,train,vocab,seed):
 ci,ni,role=key(x['key']);row={(0,'giver'):0,(2,'giver'):1,(1,'receiver'):2,(3,'receiver'):3}[ni,role]
 assert x['prep']['row']==row and x['prep']['status']=='exact_same_lease_row_candidate'
 assert len(x['reads'])==len(x['metrics']);fs=[f[0]for q in x['reads']for f in q['frames']]
 assert len(fs)<=x['ticks']and all(a<b for a,b in zip(fs,fs[1:]))
 t=target(x['key'],vocab,seed)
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
 z={}
 for name,rows in [('forward',[x for x in q['rows']if key(x['key'])[2]=='giver']),('reverse_trained_context',[x for x in q['rows']if key(x['key'])[2]=='receiver'and key(x['key'])[0]==0]),('reverse_untrained_combo',[x for x in q['rows']if key(x['key'])[2]=='receiver'and key(x['key'])[0]==1])]:
  z[name]=a5.a3.summarize_panel(dict(rows=rows,partner_cosines=[]),False)
 z['context_cosine_mean']=statistics.mean(q['context_cosines'])if q['context_cosines']else None
 return z
def verify(d,vocab):
 seed=d['seed'];mode=d['mode'];assert seed in SEEDS and mode in MODES and d['source_only_bank']
 p=d['panels'];a=d['lessons'];records=d['credit'];assert len(a)==36
 f=[f'train-{j}-{i}-giver-0'for i in (0,2)for j in (0,1)]
 ext=[f'train-0-{i}-receiver-0'for i in (1,3)]if mode=='paired'else [x for x in f if x.startswith('train-0')]
 for rnd in range(1,7):
  zs=[x for x in a if x['wave']==rnd];assert len(zs)==6 and collections.Counter(x['key']for x in zs)==collections.Counter(f+ext)
 assert set(p)=={'initial','R2','R4','R6'}
 held={f'held-{j}-{i}-{role}'for i,role in ((0,'giver'),(2,'giver'),(1,'receiver'),(3,'receiver'))for j in (0,1)}
 for q in p.values():assert {x['key']for x in q['rows']}==held and len(q['rows'])==8
 calls=a+sum([q['rows']for q in p.values()],[]);stable={}
 for x in calls:
  k=x['prep']['row'];assert stable.setdefault(k,x['prep']['selected'])==x['prep']['selected']
 for x in a:verify_call(x,True,vocab,seed)
 for q in p.values():
  for x in q['rows']:verify_call(x,False,vocab,seed)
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
 return dict(seed=seed,mode=mode,panels={k:summarize(q)for k,q in p.items()},updates=len(records),ticks=sum(x['ticks']for x in calls),free_calls=sum(len(q['rows'])for q in p.values()),credit=dict(bank_size=len(bank),max_logit_drift=max(q['max_abs_protected_logit_drift']for q in records)))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('raw',type=Path);ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 f=a.assets/'data/gpt2/vocab.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
 vocab=json.loads(f.read_text());r=[]
 for seed in SEEDS:
  for mode in MODES:r.append(verify(json.loads((a.raw/f'{seed}_{mode}.json').read_text()),vocab))
 out=dict(status='PROSPECTIVE_DIRECT_RECIPROCAL_NATIVE_TRANSFER',release=False,physical_ticks=sum(z['ticks']for z in r),sll_updates=sum(z['updates']for z in r),native_free_calls=sum(z['free_calls']for z in r),arms=r)
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(out['physical_ticks'],out['sll_updates'],out['native_free_calls'])
 for z in r:print(z['seed'],z['mode'],[(k,[(n,v['exact'],v['first'],v['eventful'])for n,v in q.items()if isinstance(v,dict)])for k,q in z['panels'].items()])
if __name__=='__main__':main()
