"""Second predeclared FIT/CAL-only candidate after initial warmup-negative result.
Frozen bootstrap before local feedback, actual prior physical score residual.
"""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np
from experiments.knowledge_core_unification.yellow.y483.adapter import load,FIT,CAL
from experiments.knowledge_core_unification.yellow.y483.opportunity import Policy
from experiments.knowledge_core_unification.yellow.y489.adaptive import config,precompute,fast_counts,replay
from experiments.knowledge_core_unification.yellow.y489.train import global_cut

WARM=(2,4,8,16,24,32);GUARD=(0.,.1,.25,.5,1.,1.5,2.,3.);FLOOR=(1.,2.,3.,4.);RAISE=2.
def logit(s):return float(math.log(max(s,1e-12)/max(1-s,1e-12)))
def attach(panels,model,name):
 for p in panels:
  for r in p['rows']:
   s,d=model.score(r);r['pre'][name+'_score']=logit(s);r['pre'][name+'_domain']=d

def selection(f,c,cut,score):
 pf=[precompute(x,score) for x in f];pc=[precompute(x,score) for x in c];frozen=config(0,0.,cut,cut,'frozen');basef=[replay(x,frozen,score=score)[0] for x in f];basec=[replay(x,frozen,score=score)[0] for x in c];rows=[];best=None
 for warm in WARM:
  for guard in GUARD:
   for floor in FLOOR:
    cfg=config(warm,guard,cut-floor,cut+RAISE,bootstrap=cut);ff=[fast_counts(x,cfg) for x in pf];cc=[fast_counts(x,cfg) for x in pc];safe=all(r['fp']==0 for r in ff+cc) and all(r['tp']>=1 for r in cc)
    improvement=sum(r['tp'] for r in cc)-sum(r['tp'] for r in basec);paired=sum(r['both64'] for r in cc)-sum(r['both64'] for r in basec)
    row=dict(config=asdict(cfg),fit=ff,cal=cc,strict=safe,improvement=improvement,paired_gain=paired);rows.append(row)
    if safe:
     util=(sum(r['both64']>=2 for r in cc),sum(r['both64'] for r in cc),sum(r['tp64'] for r in cc),sum(r['tp'] for r in cc),-warm,-guard,-floor)
     if best is None or util>best[0]:best=(util,cfg,ff,cc)
 out=dict(base_cut=cut,base=dict(fit=basef,cal=basec),strict_count=sum(q['strict'] for q in rows),grid=rows,selected=None)
 if best:
  cfg=best[1];sh=config(cfg.warmup,cfg.guard,cfg.floor,cfg.ceiling,'shuffle',bootstrap=cut);out['selected']=asdict(cfg);out['shuffle']=asdict(sh);out['actual_replay']={m:dict(fit=[replay(x,q,score=score)[0] for x in f],cal=[replay(x,q,score=score)[0] for x in c]) for m,q in [('adaptive',cfg),('shuffle',sh)]}
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--policy',type=Path,required=True);p.add_argument('--initial',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('seal2.json'));a=p.parse_args();raw=a.policy.read_bytes();s=json.loads(raw);base=Policy(**s['models']['threshold']);phys=Policy(**s['models']['phys']);chem=Policy(**s['models']['chem']);f=[load(a.directory/f'{seed}.json') for seed in FIT];c=[load(a.directory/f'{seed}.json') for seed in CAL];allp=f+c;attach(allp,phys,'phys');attach(allp,chem,'chem');chemcut=max(r['pre']['chem_score'] for p in allp for r in p['rows'] if not r['event'] and r['pre']['safe']);out=dict(scope='secondary FIT/CAL after initial zero strict; frozen bootstrap during warmup, no prior HELD read',initial_sha=sha256(a.initial.read_bytes()).hexdigest(),policy_sha=sha256(raw).hexdigest(),source_pins={str(x['owner']):x['archive_sha'] for x in allp},fit_ids=FIT,cal_ids=CAL,models={})
 for score,cut in [('voltage',global_cut(base)),('phys',logit(phys.threshold)),('chem',chemcut)]:
  r=selection(f,c,cut,score);out['models'][score]=r;print(score,'strict count',r['strict_count'],'selected',r['selected'],'base cal',[(q['tp'],q['fp'],q['both64']) for q in r['base']['cal']],flush=True)
  if r['selected']:
   print('adaptive cal',[(q['tp'],q['fp'],q['both64']) for q in r['actual_replay']['adaptive']['cal']],'shuffle',[(q['tp'],q['fp']) for q in r['actual_replay']['shuffle']['cal']],flush=True)
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
