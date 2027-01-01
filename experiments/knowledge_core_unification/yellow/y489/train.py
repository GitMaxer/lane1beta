"""Fixed FIT/CAL grid selection, no HELD reads until config seal."""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np
from experiments.knowledge_core_unification.yellow.y483.adapter import load,FIT,CAL,HELD
from experiments.knowledge_core_unification.yellow.y483.opportunity import Policy
from experiments.knowledge_core_unification.yellow.y489.adaptive import config,precompute,fast_counts,replay

WARM=(8,16,24,32);GUARD=(0.,.1,.25,.5,1.,1.5,2.,3.);FLOOR=(1.,2.,3.,4.);RAISE=2.
def global_cut(m):
 w=m.weights;return float(m.mean[0]+m.scale[0]*(m.temperature*math.log(m.threshold/(1-m.threshold))-w[0])/w[1])
def select(f,c,cut,*,score='voltage'):
 Fp=[precompute(x,score) for x in f];Cp=[precompute(x,score) for x in c];rows=[];best=None
 for warm in WARM:
  for guard in GUARD:
   for floor in FLOOR:
    cfg=config(warm,guard,cut-floor,cut+RAISE)
    ff=[fast_counts(x,cfg) for x in Fp];cc=[fast_counts(x,cfg) for x in Cp];safe=all(r['fp']==0 for r in ff+cc) and all(r['tp']>=1 for r in cc)
    row=dict(config=asdict(cfg),fit=ff,cal=cc,strict=safe);rows.append(row)
    if safe:
     # Objective fixed prior to CAL: maximize count of owners with >=2 both-zone
     # first64 true slots, then per-owner paired slots, then first64 positives,
     # then full held-independent calibration coverage. Prefer smaller warmup,
     # guard/floor distance only to deterministically break exact ties.
     utility=(sum(r['both64']>=2 for r in cc),sum(r['both64'] for r in cc),sum(r['tp64'] for r in cc),sum(r['tp'] for r in cc),-warm,-guard,-floor)
     if best is None or utility>best[0]:best=(utility,cfg,ff,cc)
 return best,rows

def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--policy',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('seal.json'));a=p.parse_args();raw=a.policy.read_bytes();s=json.loads(raw);base=Policy(**s['models']['threshold']);cut=global_cut(base);f=[load(a.directory/f'{seed}.json') for seed in FIT];c=[load(a.directory/f'{seed}.json') for seed in CAL];best,grid=select(f,c,cut);print('grid strict',sum(r['strict'] for r in grid),'best',None if best is None else best[:2],flush=True)
 result=dict(scope='prequential FIT/CAL only; Y483 prior HELD not read for selection',base_sha=sha256(raw).hexdigest(),base_cutoff=cut,fit_ids=FIT,cal_ids=CAL,grid=grid)
 if best is not None:
  _,cfg,ff,cc=best;control=config(cfg.warmup,0.,cut,cut,'frozen');shuffle=config(cfg.warmup,cfg.guard,cfg.floor,cfg.ceiling,'shuffle');result['selected']=asdict(cfg);result['controls']={m:asdict(q) for m,q in [('frozen',control),('shuffle',shuffle)]};result['fit_cal']={}
  for mode,q in [('adaptive',cfg),('frozen',control),('shuffle',shuffle)]:
   result['fit_cal'][mode]=dict(fit=[replay(x,q)[0] for x in f],cal=[replay(x,q)[0] for x in c]);print(mode,[(r['owner'],r['tp'],r['fp'],r['both64']) for r in result['fit_cal'][mode]['cal']],flush=True)
 # Chemistry-only score adaptation, separate grid same values in normalized
 # logit-like standard units; cutoff fixed to maximal eligible CAL/FIT negative
 # to create no-leak global baseline for this control. No selected factual g.
 chem=Policy(**s['models']['chem']);allp=f+c
 for p in allp:
  for r in p['rows']:
   score,_=chem.score(r);r['pre']['chem_score']=float(math.log(max(score,1e-12)/max(1-score,1e-12)))
 chem_cut=max(r['pre']['chem_score'] for p in allp for r in p['rows'] if not r['event'] and r['pre']['safe'])
 cb,cgrid=select(f,c,chem_cut,score='chem');result['chemistry_adaptive']=dict(cutoff=chem_cut,strict_grid_count=sum(x['strict'] for x in cgrid),selected=None if cb is None else asdict(cb[1]),grid=cgrid)
 if cb is not None:
  q=cb[1];result['chemistry_adaptive']['fit_cal']=dict(fit=[replay(x,q,score='chem')[0] for x in f],cal=[replay(x,q,score='chem')[0] for x in c])
 result['source_pins']={str(x['owner']):x['archive_sha'] for x in allp};a.out.write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
