"""FIT/CAL model seal precedes held owner reads. No native writes."""
import argparse,json,dataclasses
from hashlib import sha256
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y483.adapter import load,FIT,CAL,HELD
from experiments.knowledge_core_unification.yellow.y483.opportunity import fit,evaluate,Policy,MODES

def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--stage',choices=['seal','held'],required=True);p.add_argument('--seal',type=Path,default=Path('seal.json'));p.add_argument('--out',type=Path,default=Path('actual.json'));a=p.parse_args()
 if a.stage=='seal':
  # All listed modes and hyperparameters fixed before any HELD reads.
  f=[load(a.directory/f'{s}.json') for s in FIT];c=[load(a.directory/f'{s}.json') for s in CAL];models={};records={}
  for mode in MODES:
   m=fit(f,c,mode,alpha=4.,minimum=1,max_false=0,ood_limit=8.);models[mode]=dataclasses.asdict(m);records[mode]=dict(fit=evaluate(m,f,'fit'),cal=evaluate(m,c,'cal'));print(mode,'threshold',m.threshold,'cal',[(r['owner'],r['tp'],r['fp']) for r in records[mode]['cal']],flush=True)
  payload=dict(scope='observational one-tick pre-only opportunity; no runtime writes or causal claims',fit_ids=FIT,cal_ids=CAL,held_ids=HELD,mode_order=MODES,hyperparameters=dict(alpha=4.,minimum_cal_tp_per_owner=1,max_cal_fp_per_owner=0,ood_limit=8.),models=models,metrics=records,source_pins={str(p['owner']):p['archive_sha'] for p in f+c});a.seal.write_text(json.dumps(payload,indent=2,allow_nan=False))
 else:
  raw=a.seal.read_bytes();s=json.loads(raw);assert tuple(s['fit_ids'])==FIT and tuple(s['cal_ids'])==CAL and tuple(s['held_ids'])==HELD and tuple(s['mode_order'])==MODES;h=[load(a.directory/f'{q}.json') for q in HELD];out={}
  for mode in MODES:
   d=s['models'][mode];d['mean']=tuple(d['mean']);d['scale']=tuple(d['scale']);d['weights']=tuple(d['weights']);d['fit_owners']=tuple(d['fit_owners']);d['cal_owners']=tuple(d['cal_owners']);d['cal_counts']=tuple(tuple(q) for q in d['cal_counts']);m=Policy(**d);rows=evaluate(m,h);out[mode]=rows;print(mode,'held',[(r['owner'],r['tp'],r['fp'],round(r['auc'],3) if r['auc'] is not None else None) for r in rows],flush=True)
  a.out.write_text(json.dumps(dict(seal_sha=sha256(raw).hexdigest(),held_source_pins={str(p['owner']):p['archive_sha'] for p in h},held=out),indent=2,allow_nan=False))
if __name__=='__main__':main()
