"""Prospective untouched trained-domain HELD evaluation; no fitting."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
from experiments.knowledge_core_unification.yellow.y491.domain_adapter import load,HELD
from experiments.knowledge_core_unification.yellow.y491.domain_model import Policy,evaluate
from experiments.knowledge_core_unification.yellow.y491.domain_train import meta,episode_immediate,attach,replay_owner
from experiments.knowledge_core_unification.yellow.y489.adaptive import Config,config

def immediate_summary(rows,eps):
 return dict(tp=sum(r['tp'] for r in rows),fp=sum(r['fp'] for r in rows),owner_tp=sum(r['tp']>0 for r in rows),owner_fp=sum(r['fp']>0 for r in rows),macro_auc=sum(r['auc'] for r in rows if r['auc'] is not None)/max(1,sum(r['auc'] is not None for r in rows)),macro_brier=sum(r['brier'] for r in rows)/max(1,len(rows)),ood=sum(r['ood_refused'] for r in rows),episodes_both2=sum(r['both2'] for r in eps),positive=sum(r['positives'] for r in rows),negative=sum(r['negatives'] for r in rows),safe=sum(r['safe'] for r in rows))
def adaptive_summary(rows):
 return dict(tp=sum(r['tp'] for r in rows),fp=sum(r['fp'] for r in rows),owner_tp=sum(r['tp']>0 for r in rows),owner_fp=sum(r['fp']>0 for r in rows),episodes_both2=sum(r['both2'] for r in rows),paired=sum(r['paired'] for r in rows),changes=sum(r['changes'] for r in rows))

def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--old-policy',type=Path,required=True);p.add_argument('--seal',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('held.json'));a=p.parse_args();raw=a.seal.read_bytes();s=json.loads(raw);old=a.old_policy.read_bytes();assert sha256(old).hexdigest()==s['old_policy_sha'] and tuple(s['held_ids'])==HELD;old=json.loads(old)
 allh=[load(a.directory/f'{seed}.json') for seed in HELD];h=[p for p in allh if p['admitted']];out=dict(scope='prospective trained-domain admitted HELD only, all attempted owners denominator retained; no native intervention or tuning',seal_sha=sha256(raw).hexdigest(),held_all=list(map(meta,allh)),admitted_count=len(h),attempted_count=len(allh),observed_episode_ticks=sum(len(p['rows'])//2 for p in h),physical_ticks_all_attempted=sum(p['physical_ticks'] for p in allh),models={},adaptive={})
 if not h or s['status']!='sealed':
  out['status']='no_qualified_evaluation';a.out.write_text(json.dumps(out,indent=2));return
 for m in ('threshold','phys','chem'):
  q=Policy(**old['models'][m]);r=evaluate(q,h);e=episode_immediate(q,h);out['models']['old_'+m]=dict(owners=r,episodes=e,summary=immediate_summary(r,e));print('old_'+m,out['models']['old_'+m]['summary'],flush=True)
 for m,r0 in s['models'].items():
  q=Policy(**r0['model']);r=evaluate(q,h);e=episode_immediate(q,h);out['models'][m]=dict(owners=r,episodes=e,summary=immediate_summary(r,e));print(m,out['models'][m]['summary'],flush=True)
 for score,m in [('voltage','threshold'),('phys','phys')]:
  r=s['adaptive'][score]
  if not r.get('selected'):out['adaptive'][score]=dict(status='configuration_refused');continue
  q=Policy(**s['models'][m]['model']);attach(h,q,score);c=Config(**r['selected']);sh=Config(**r['shuffle']);frozen=config(0,0.,r['base_cut'],r['base_cut'],'frozen');out['adaptive'][score]={}
  for label,cfg in [('adaptive',c),('frozen',frozen),('shuffle',sh)]:
   rr=[replay_owner(p,cfg,score) for p in h];out['adaptive'][score][label]=dict(owners=rr,summary=adaptive_summary(rr));print(score,label,adaptive_summary(rr),flush=True)
 out['status']='complete';a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
