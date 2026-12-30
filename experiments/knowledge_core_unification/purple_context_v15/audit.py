"""Paired speech phase context diagnostic over exposed P09 fixture."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
src=Path(__file__).resolve().parents[1]/'purple_context_v9'/'audit.py'
spec=importlib.util.spec_from_file_location('p09audit',src);a9=importlib.util.module_from_spec(spec);spec.loader.exec_module(a9)
SEEDS=(4111,4113);MODES=('onset','continuation')
def verify(d,prior,vocab):
 mode=d['mode'];assert mode in MODES
 a9.MODES=MODES;z=a9.verify(d,vocab)
 # At initial state the actual onset route should exactly match prior
 # center or raw, irrespective of how a subsequent continuation is prepared.
 base={x['key']:x for x in prior['panels']['initial']['rows']}
 checks=[]
 for x in d['panels']['initial']['rows']:
  b=base[x['key']]
  assert x['prep']==b['prep']and x['reads'][0]==b['reads'][0]and x['metrics'][0]==b['metrics'][0]
  checks.append(True)
 z['initial_onsets_equal']=len(checks)
 return z
def main():
 ap=argparse.ArgumentParser();ap.add_argument('raw',type=Path);ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--prior',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 f=a.assets/'data/gpt2/vocab.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
 vocab=json.loads(f.read_text());r=[]
 for seed in SEEDS:
  for mode in MODES:
   prior=json.loads((a.prior/f'{seed}_{"center"if mode=="onset"else"raw"}.json').read_text())
   r.append(verify(json.loads((a.raw/f'{seed}_{mode}.json').read_text()),prior,vocab))
 out=dict(status='EXPOSED_SPEECH_PHASE_CONTEXT_DIAGNOSTIC',release=False,physical_ticks=sum(z['ticks']for z in r),sll_updates=sum(z['updates']for z in r),native_free_calls=sum(z['free_calls']for z in r),arms=r)
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(out['physical_ticks'],out['sll_updates'],out['native_free_calls'])
 for z in r:print(z['seed'],z['mode'],[(k,v['exact'],v['first'],v['eventful'],v['eos'],v['eventful_true_prefix_stops'],v['partner_cosine_mean'])for k,v in z['panels'].items()if k in ('initial','A4')])
if __name__=='__main__':main()
