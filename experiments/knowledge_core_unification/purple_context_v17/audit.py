"""Matched P09 native recovery read-only qualification."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
src=Path(__file__).resolve().parents[1]/'purple_context_v9'/'audit.py'
spec=importlib.util.spec_from_file_location('p09audit',src);a9=importlib.util.module_from_spec(spec);spec.loader.exec_module(a9)
SEEDS=(4111,4113);MODES=('raw','center')
def verify(d,prior,vocab):
 seed=d['seed'];mode=d['mode'];assert seed in SEEDS and mode in MODES and d['verified_prior']
 assert d['lessons']==prior['lessons']and d['credit']==prior['credit']and d['geometry']==prior['geometry']
 assert set(d['panels'])==set(prior['panels'])|{'A4_recover'}
 assert {k:v for k,v in d['panels'].items()if k!='A4_recover'}==prior['panels']
 z=a9.verify(prior,vocab);recovery=d['recovery'];assert len(recovery)==6 and all(0<=q['extra']<=2 and 0<=q['ticks']<=4*q['extra']for q in recovery)
 a9.a5.NAMES=a9.NAMES[seed];p=d['panels']['A4_recover'];assert len(p['rows'])==6 and {x['key']for x in p['rows']}=={f'held-{j}-{i}-giver'for i in (0,1)for j in (0,1,2)}
 for x in p['rows']:a9.a5.verify_call(x,False,vocab)
 z['panels']['A4_recover']=a9.panel(p);z['ticks']+=sum(x['ticks']for x in p['rows']);z['free_calls']+=len(p['rows'])
 z['recovery']=dict(extra=sum(q['extra']for q in recovery),ticks=sum(q['ticks']for q in recovery))
 return z
def main():
 ap=argparse.ArgumentParser();ap.add_argument('raw',type=Path);ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--prior',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 f=a.assets/'data/gpt2/vocab.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
 vocab=json.loads(f.read_text());r=[]
 for seed in SEEDS:
  for mode in MODES:
   name=f'{seed}_{mode}.json';r.append(verify(json.loads((a.raw/name).read_text()),json.loads((a.prior/name).read_text()),vocab))
 out=dict(status='NATIVE_RECOVERY_ON_EXPOSED_THREE_CONTEXT_OWNERS',release=False,physical_ticks=sum(z['ticks']for z in r),sll_updates=sum(z['updates']for z in r),native_free_calls=sum(z['free_calls']for z in r),arms=r)
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(out['physical_ticks'],out['sll_updates'],out['native_free_calls'])
 for z in r:print(z['seed'],z['mode'],[(k,v['exact'],v['first'],v['eventful'],v['eos'],v['eventful_true_prefix_stops'])for k,v in z['panels'].items()if k in ('A4','A4_recover')],z['recovery'])
if __name__=='__main__':main()
