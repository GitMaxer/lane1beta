"""Prospective independent owner-held availability evaluation, no fitting."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from experiments.knowledge_core_unification.yellow.y508.availability_adapter import load,NEUTRAL,TRAINED
from experiments.knowledge_core_unification.yellow.y508.availability_train import learned_panel,adaptive_panel,typed_accepted,old_controls,meta,TARGETS
from experiments.knowledge_core_unification.yellow.y491.domain_model import Policy,evaluate
from experiments.knowledge_core_unification.yellow.y491.domain_train import attach,replay_owner
from experiments.knowledge_core_unification.yellow.y489.adaptive import Config,config,replay

def summary(rows):
 return {k:sum(r[k] for r in rows) for k in ('tp','fp','unknown','accepted_stock','accepted_reach','accepted_neither','episodes_both2','episodes_both3')}
def adaptive_eval(owners,cfg,score):
 out=[]
 for p in owners:
  values=dict(tp=0,fp=0,stock=0,reach=0,changes=0,episodes_both2=0,episodes_both3=0);eps=[]
  for ep in p['episodes']:
   r,t=replay(ep,cfg,score=score);by={(v['column'],v['tick']):v for v in ep['rows']};stock=reach=0
   for v in t:
    if v['decision']['accepted']:
     a=by[(v['zone'],v['decision']['tick'])];stock+=int(a['stock_event']);reach+=int(a['reachable'] is True)
   values['tp']+=r['tp'];values['fp']+=r['fp'];values['stock']+=stock;values['reach']+=reach;values['changes']+=r['learned_changes'];values['episodes_both2']+=int(r['both64']>=2);values['episodes_both3']+=int(r['both64']>=3);eps.append(dict(r,accepted_stock=stock,accepted_reach=reach))
  out.append(dict(owner=p['owner'],**values,episodes=eps))
 return dict(owners=out,summary={k:sum(r[k] for r in out) for k in ('tp','fp','stock','reach','changes','episodes_both2','episodes_both3')})
def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--regime',choices=['neutral','trained'],required=True);p.add_argument('--seal',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--old-adaptive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=a.seal.read_bytes();s=json.loads(raw);br=a.base.read_bytes();ar=a.old_adaptive.read_bytes();assert sha256(br).hexdigest()==s['base_sha'] and sha256(ar).hexdigest()==s['old_adaptive_sha'];ids=NEUTRAL if a.regime=='neutral' else TRAINED;assert tuple(s['held_ids'])==ids[9:];allh=[load(a.directory/f'{seed}.json') for seed in ids[9:]];h=[p for p in allh if p['admitted']];out=dict(regime=a.regime,scope='prospective held stock capture only: union includes conditional local reach, not future Mesh or causal tonic efficacy',seal_sha=sha256(raw).hexdigest(),held_all=list(map(meta,allh)),admitted_count=len(h),attempted_count=len(allh),physical_ticks_all_attempted=sum(p['physical_ticks'] for p in allh),models={},adaptive={})
 if not h or s['status']!='sealed':out['status']='no_qualified_evaluation';a.out.write_text(json.dumps(out,indent=2));return
 rows=[r for p in h for r in p['rows']];out['mechanistic_pre_gate']=dict(no_pre_eligible=sum(not r['pre']['pre_refr_any'] for r in rows),positive_stock_when_no_pre=sum(not r['pre']['pre_refr_any'] and r['stock_event'] for r in rows),positive_reach_when_no_pre=sum(not r['pre']['pre_refr_any'] and r['reachable'] is True for r in rows),positive_union_when_no_pre=sum(not r['pre']['pre_refr_any'] and r['union'] is True for r in rows),necessary_gate_only_false_union=sum(r['pre']['safe'] and r['pre']['pre_refr_any'] and r['union'] is False for r in rows));out['old_controls']=old_controls(h,json.loads(br),json.loads(ar))
 for target,modes in s['models'].items():
  out['models'][target]={}
  for mode,d in modes.items():
   if 'model' not in d:continue
   model=Policy(**d['model']);p=[learned_panel(x,target) for x in h];r=evaluate(model,p);typed=typed_accepted(model,h,target);st=summary(typed);st.update(macro_auc=sum(q['auc'] for q in r if q['auc'] is not None)/max(1,sum(q['auc'] is not None for q in r)),macro_brier=sum(q['brier'] for q in r)/len(r),known_positive=sum(q['positives'] for q in r),known_negative=sum(q['negatives'] for q in r),ood=sum(q['ood_refused'] for q in r));out['models'][target][mode]=dict(owners=r,typed=typed,summary=st);print(target,mode,st,flush=True)
 for score,m in [('voltage','threshold'),('phys','phys')]:
  r=s['adaptive'][score]
  if not r.get('selected'):out['adaptive'][score]=dict(status='configuration_refused');continue
  pp=[adaptive_panel(p,'union') for p in h]
  if any(p is None for p in pp):out['adaptive'][score]=dict(status='incomplete_current_labels_refused');continue
  model=Policy(**s['models']['union'][m]['model']);attach(pp,model,score);c=Config(**r['selected']);sh=Config(**r['shuffle']);frozen=config(0,0.,r['base_cut'],r['base_cut'],'frozen');out['adaptive'][score]={}
  for tag,cfg in [('adaptive',c),('frozen',frozen),('shuffle',sh)]:
   rr=adaptive_eval(pp,cfg,score);out['adaptive'][score][tag]=rr;print('union adaptive',score,tag,rr['summary'],flush=True)
 out['status']='complete';a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
