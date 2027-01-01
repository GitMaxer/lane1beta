"""Trained-D-rest predeclared FIT/CAL-only domain calibration; no HELD reads."""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np
from experiments.knowledge_core_unification.yellow.y491.domain_adapter import load,FIT,CAL,HELD
from experiments.knowledge_core_unification.yellow.y491.domain_model import fit,evaluate,Policy,MODES
from experiments.knowledge_core_unification.yellow.y489.adaptive import config,precompute,fast_counts,replay
WARM=(4,8,16,24,32);GUARD=(0.,.1,.25,.5,1.,1.5,2.,3.);FLOOR=(1.,2.,3.,4.);RAISE=2.
def logit(s):return float(math.log(max(s,1e-12)/max(1-s,1e-12)))
def global_cut(m):
 w=m.weights;return float(m.mean[0]+m.scale[0]*(m.temperature*logit(m.threshold)-w[0])/w[1])
def attach(panels,model,score):
 for p in panels:
  for r in p['rows']:
   s,d=model.score(r);r['pre'][score+'_score']=logit(s);r['pre'][score+'_domain']=d

def episode_immediate(model,owners):
 out=[]
 for p in owners:
  eps=[]
  for ep in p['episodes']:
   q=[model.predict(r) for r in ep['rows']];counts=[]
   for z in range(2):
    ix=[i for i,r in enumerate(ep['rows']) if r['column']==z];counts.append(dict(tp=sum(q[i]['accepted'] and ep['rows'][i]['event'] for i in ix),fp=sum(q[i]['accepted'] and not ep['rows'][i]['event'] for i in ix)))
   eps.append(dict(episode=ep['episode'],zones=counts,both=min(c['tp'] for c in counts)))
  out.append(dict(owner=p['owner'],episodes=eps,tp=sum(c['tp'] for e in eps for c in e['zones']),fp=sum(c['fp'] for e in eps for c in e['zones']),both2=sum(e['both']>=2 for e in eps)))
 return out

def merge(owner,episode_results):
 return dict(owner=owner,episodes=episode_results,tp=sum(q['tp'] for q in episode_results),fp=sum(q['fp'] for q in episode_results),both2=sum(q['both64']>=2 for q in episode_results),paired=sum(q['both64'] for q in episode_results),changes=sum(q.get('learned_changes',0) for q in episode_results))
def replay_owner(p,cfg,score):return merge(p['owner'],[replay(ep,cfg,score=score)[0] for ep in p['episodes']])
def select_adaptive(f,c,cut,score):
 pf=[(p['owner'],[precompute(ep,score) for ep in p['episodes']]) for p in f];pc=[(p['owner'],[precompute(ep,score) for ep in p['episodes']]) for p in c];rows=[];best=None
 frozen=config(0,0.,cut,cut,'frozen');base=dict(fit=[replay_owner(p,frozen,score) for p in f],cal=[replay_owner(p,frozen,score) for p in c])
 for warm in WARM:
  for guard in GUARD:
   for floor in FLOOR:
    cfg=config(warm,guard,cut-floor,cut+RAISE,bootstrap=cut);ff=[merge(id,[fast_counts(ep,cfg) for ep in eps]) for id,eps in pf];cc=[merge(id,[fast_counts(ep,cfg) for ep in eps]) for id,eps in pc];safe=all(r['fp']==0 for r in ff+cc) and all(r['tp']>=1 for r in cc)
    rows.append(dict(config=asdict(cfg),fit=ff,cal=cc,strict=safe))
    if safe:
     util=(sum(r['both2'] for r in cc),sum(r['paired'] for r in cc),sum(r['tp'] for r in cc),-warm,-guard,-floor)
     if best is None or util>best[0]:best=(util,cfg)
 out=dict(base_cut=cut,base=base,strict_count=sum(q['strict'] for q in rows),grid=rows,selected=None)
 if best:
  cfg=best[1];sh=config(cfg.warmup,cfg.guard,cfg.floor,cfg.ceiling,'shuffle',bootstrap=cut);out['selected']=asdict(cfg);out['shuffle']=asdict(sh);out['actual_replay']={m:dict(fit=[replay_owner(p,q,score) for p in f],cal=[replay_owner(p,q,score) for p in c]) for m,q in [('adaptive',cfg),('shuffle',sh)]}
 return out

def meta(p):return {k:p[k] for k in ('owner','cohort','status','archive_sha','physical_ticks','admitted')}

def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--old-policy',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('seal.json'));a=p.parse_args();raw=a.old_policy.read_bytes();s=json.loads(raw);allf=[load(a.directory/f'{seed}.json') for seed in FIT];allc=[load(a.directory/f'{seed}.json') for seed in CAL];f=[p for p in allf if p['admitted']];c=[p for p in allc if p['admitted']];out=dict(scope='trained D-rest domain, owner disjoint; episode state reset; FIT admission denominator retained, no held read',old_policy_sha=sha256(raw).hexdigest(),fit_all=list(map(meta,allf)),cal_all=list(map(meta,allc)),held_ids=HELD,mode_order=MODES,hyperparameters=dict(alpha=4.,minimum_cal_tp_per_owner=1,max_cal_fp_per_owner=0,ood_limit=8.,minimum_fit_admitted=3,minimum_cal_admitted=2),models={},adaptive={})
 if len(f)<3 or len(c)<2:
  out['status']='insufficient_admitted_owners';a.out.write_text(json.dumps(out,indent=2));return
 old={m:Policy(**s['models'][m]) for m in ('threshold','phys','chem')};out['old_baseline']={m:dict(fit=evaluate(q,f,'fit'),cal=evaluate(q,c,'cal'),fit_episode=episode_immediate(q,f),cal_episode=episode_immediate(q,c)) for m,q in old.items()}
 for mode in MODES:
  model=fit(f,c,mode,alpha=4.,minimum=1,max_false=0,ood_limit=8.);out['models'][mode]=dict(model=asdict(model),fit=evaluate(model,f,'fit'),cal=evaluate(model,c,'cal'),fit_episode=episode_immediate(model,f),cal_episode=episode_immediate(model,c));assert model.threshold is None or all(r['tp']>=1 and r['fp']==0 for r in out['models'][mode]['cal']), 'scalar CAL materialization mismatch';print(mode,'threshold',model.threshold,'CAL',[(r['owner'],r['tp'],r['fp']) for r in out['models'][mode]['cal']],flush=True)
 for score,mode in [('voltage','threshold'),('phys','phys')]:
  model=Policy(**out['models'][mode]['model'])
  if model.threshold is None or model.threshold<=0 or model.threshold>=1 or (score=='voltage' and model.weights[1]<=0):
   out['adaptive'][score]=dict(status='base_calibration_refused');continue
  cut=global_cut(model) if score=='voltage' else logit(model.threshold);attach(f+c,model,score)
  r=select_adaptive(f,c,cut,score);out['adaptive'][score]=r;print(score,'adaptive strict',r['strict_count'],'selected',r['selected'],'base cal',[(q['tp'],q['fp'],q['both2']) for q in r['base']['cal']],flush=True)
  if r['selected']:print('adaptive cal',[(q['tp'],q['fp'],q['both2']) for q in r['actual_replay']['adaptive']['cal']],flush=True)
 out['status']='sealed';a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
