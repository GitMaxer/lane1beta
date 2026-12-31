"""Audit native config/recovery factorial; only scalar output."""
import argparse,hashlib,json
from pathlib import Path
import audit as a4
SEEDS=(4061,4063);MODES=('adaptive','full','recover')
a4.SEEDS=a4.SEEDS+SEEDS
a4.a3.ATTR.update({4061:(('purple','olive','tan'),('yellow','blue','cream')),4063:(('bronze','pink','navy'),('gold','gray','rust'))})
def verify(d,vocab):
 seed=d['seed'];mode=d['window_mode'];assert seed in SEEDS and mode in MODES and d['mode']=='compensated'
 z=a4.verify(d,vocab);t=d['native_window'];assert t['full']==(mode!='adaptive') and t['recovery_cap']==int(mode=='recover') and t['ticks_per_token']==4
 lessons=d['lessons']+d['B_lessons'];assert len(t['train'])==len(lessons) and len(t['free'])==z['native_free_calls']
 for x,y in zip(t['train'],lessons):
  assert x['updates']==y['updates'] and 0<=x['recovered']<=x['extra']<=2*t['recovery_cap']
 for x in t['free']:
  assert 0<=x['extra']<=2*t['recovery_cap'] and 0<=x['extra_ticks']<=4*x['extra']
  assert x['executed']==(x['extra']>0)
 z['mode']=mode;z['window']=dict(full=t['full'],ticks_per_token=t['ticks_per_token'],recovery_cap=t['recovery_cap'],extra_train_windows=sum(x['extra']for x in t['train']),recovered_train_positions=sum(x['recovered']for x in t['train']),extra_free_windows=sum(x['extra']for x in t['free']),extra_free_ticks=sum(x['extra_ticks']for x in t['free']))
 return z
def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 f=a.assets/'data/gpt2/vocab.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
 vocab=json.loads(f.read_text());r=[]
 for seed in SEEDS:
  for mode in MODES:
   d=json.loads((a.raw/f'{seed}_{mode}.json').read_text());r.append(verify(d,vocab))
 out=dict(status='NATIVE_WINDOW_CREDIT_FACTORIAL',release=False,arms=r,physical_ticks=sum(z['ticks']for z in r),sll_updates=sum(z['A']['updates']+z['B']['updates']for z in r),native_free_calls=sum(z['native_free_calls']for z in r))
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(out['physical_ticks'],out['sll_updates'],out['native_free_calls'])
 for z in r:print(z['seed'],z['mode'],'A_GATE',z['gate'],[(k,v['exact'],v['first'],v['eventful'])for k,v in z['panels'].items()],z['A'],z['window'])
if __name__=='__main__':main()
