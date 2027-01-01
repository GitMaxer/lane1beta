"""Predeclared owner-disjoint FIT/CAL availability heads, no held labels read."""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
from experiments.knowledge_core_unification.yellow.y508.availability_adapter import load,target_panel,NEUTRAL,TRAINED
from experiments.knowledge_core_unification.yellow.y491.domain_model import fit,evaluate,Policy,MODES
from experiments.knowledge_core_unification.yellow.y491.domain_train import select_adaptive,attach,global_cut,logit
from experiments.knowledge_core_unification.yellow.y489.adaptive import Config,config,replay

TARGETS=('stock_event','reachable','union')
def meta(p):return {k:p[k] for k in ('owner','regime','cohort','status','archive_sha','physical_ticks','admitted')}|({'labels':p['labels']} if p['admitted'] else {})
def learned_panel(p,target):
 q=target_panel(p,target)
 # Conservative pre refractory eligibility gate, not sufficient authorization.
 q['rows']=[dict(r,pre=dict(r['pre'],safe=bool(r['pre']['safe'] and r['pre']['pre_refr_any']))) for r in q['rows']];return q
def adaptive_panel(p,target):
 eps=[]
 for ep in p['episodes']:
  if any(r[target] is None for r in ep['rows']):return None
  rows=[dict(r,event=r[target],pre=dict(r['pre'],safe=bool(r['pre']['safe'] and r['pre']['pre_refr_any']))) for r in ep['rows']]
  eps.append(dict(ep,rows=rows))
 return dict(p,episodes=eps,rows=[r for ep in eps for r in ep['rows']])
def typed_accepted(model,owners,target,gate=True):
 out=[]
 for p in owners:
  cnt=dict(tp=0,fp=0,unknown=0,accepted_stock=0,accepted_reach=0,accepted_neither=0,pre_gate_refused=0,episodes_both2=0,episodes_both3=0)
  for ep in p['episodes']:
   ztrue=[0,0]
   for r in ep['rows']:
    pr=dict(r['pre']);pr['safe']=bool(pr['safe'] and (pr['pre_refr_any'] if gate else True));d=model.predict({'pre':pr});a=d['accepted'];y=r[target]
    cnt['pre_gate_refused']+=int(not pr['pre_refr_any']);cnt['unknown']+=int(a and y is None)
    if a and y is not None:
     cnt['tp']+=int(y);cnt['fp']+=int(not y);ztrue[r['column']]+=int(y)
    if a:
     cnt['accepted_stock']+=int(r['stock_event']);cnt['accepted_reach']+=int(r['reachable'] is True);cnt['accepted_neither']+=int(r['union'] is False)
   cnt['episodes_both2']+=int(min(ztrue)>=2);cnt['episodes_both3']+=int(min(ztrue)>=3)
  out.append(dict(owner=p['owner'],**cnt))
 return out

def old_controls(owners,base,old_adaptive):
 out={}
 old=Policy(**base['models']['threshold']);out['Y483_threshold']={t:typed_accepted(old,owners,t,gate=False) for t in TARGETS}
 for control in ('adaptive','frozen','shuffle'):
  m=old_adaptive['models']['voltage'];cfg=Config(**m['selected']) if control=='adaptive' else Config(**m['shuffle']) if control=='shuffle' else config(0,0.,m['base_cut'],m['base_cut'],'frozen');rows=[]
  for p in owners:
   cnt={t:dict(tp=0,fp=0,unknown=0,episodes_both2=0) for t in TARGETS}
   for ep in p['episodes']:
    rr=[]
    for r in ep['rows']:
     _,domain=old.score(r);rr.append(dict(r,event=r['stock_event'],pre=dict(r['pre'],voltage_domain=domain)))
    _,rec=replay(dict(ep,rows=rr),cfg);by={(r['column'],r['tick']):r for r in ep['rows']};zcount={t:[0,0] for t in TARGETS}
    for v in rec:
     if not v['decision']['accepted']:continue
     r=by[(v['zone'],v['decision']['tick'])]
     for t in TARGETS:
      y=r[t];cnt[t]['unknown']+=int(y is None)
      if y is not None:cnt[t]['tp']+=int(y);cnt[t]['fp']+=int(not y);zcount[t][v['zone']]+=int(y)
    for t in TARGETS:cnt[t]['episodes_both2']+=int(min(zcount[t])>=2)
   rows.append(dict(owner=p['owner'],targets=cnt))
  out['Y489_'+control]=rows
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--regime',choices=['neutral','trained'],required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--old-adaptive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ids=NEUTRAL if a.regime=='neutral' else TRAINED;raw=a.base.read_bytes();s=json.loads(raw);ar=a.old_adaptive.read_bytes();old=json.loads(ar);allf=[load(a.directory/f'{seed}.json') for seed in ids[:6]];allc=[load(a.directory/f'{seed}.json') for seed in ids[6:9]];f=[p for p in allf if p['admitted']];c=[p for p in allc if p['admitted']];out=dict(regime=a.regime,scope='pre-only availability heads; hypothetical stock-zero local tonic reachability distinct from actual stock Mesh event; no HELD read',base_sha=sha256(raw).hexdigest(),old_adaptive_sha=sha256(ar).hexdigest(),fit_all=list(map(meta,allf)),cal_all=list(map(meta,allc)),held_ids=ids[9:],models={},adaptive={},old_controls={})
 if len(f)<3 or len(c)<2:out['status']='insufficient_admitted_owners';a.out.write_text(json.dumps(out,indent=2));return
 out['old_controls']=dict(fit=old_controls(f,s,old),cal=old_controls(c,s,old))
 for target in TARGETS:
  ff=[learned_panel(x,target) for x in f];cc=[learned_panel(x,target) for x in c];out['models'][target]={}
  # No all-class fiction: absent both classes in admitted FIT/CAL refuses head.
  if any(not q['rows'] for q in ff+cc) or len({r['event'] for q in ff for r in q['rows']})<2:
   out['models'][target]['status']='insufficient_label_classes';continue
  for mode in MODES:
   model=fit(ff,cc,mode,alpha=4.,minimum=1,max_false=0,ood_limit=8.);fr=evaluate(model,ff,'fit');cr=evaluate(model,cc,'cal');assert model.threshold is None or all(r['tp']>=1 and r['fp']==0 for r in cr);ft=typed_accepted(model,f,target);ct=typed_accepted(model,c,target);qualification='calibrated' if model.threshold is not None else 'calibration_refusal'
   if any(r['unknown']>0 for r in ct):
    qualification='unknown_current_label_calibration_refusal';model=Policy(**dict(asdict(model),threshold=None));fr=evaluate(model,ff,'fit');cr=evaluate(model,cc,'cal');ft=typed_accepted(model,f,target);ct=typed_accepted(model,c,target)
   out['models'][target][mode]=dict(model=asdict(model),fit=fr,cal=cr,fit_typed=ft,cal_typed=ct,qualification=qualification);print(target,mode,'threshold',model.threshold,'CAL',sum(r['tp'] for r in cr),sum(r['fp'] for r in cr),flush=True)
 # Adaptive union head only, preserve interpretation of model target.
 for score,m in [('voltage','threshold'),('phys','phys')]:
  if m not in out['models']['union']:out['adaptive'][score]=dict(status='base_refused');continue
  model=Policy(**out['models']['union'][m]['model'])
  if model.threshold is None or model.threshold<=0 or model.threshold>=1 or (score=='voltage' and model.weights[1]<=0):out['adaptive'][score]=dict(status='base_calibration_refused');continue
  aa=[adaptive_panel(p,'union') for p in f];bb=[adaptive_panel(p,'union') for p in c]
  if any(p is None for p in aa+bb):out['adaptive'][score]=dict(status='incomplete_current_labels_refused');continue
  cut=global_cut(model) if score=='voltage' else logit(model.threshold);attach(aa+bb,model,score);r=select_adaptive(aa,bb,cut,score);out['adaptive'][score]=r;print('union adaptive',score,'strict',r['strict_count'],'selected',r['selected'],flush=True)
 out['status']='sealed';a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
