"""Focused independent Y494 causal g state audit; raw archives only.
No native construction or new ticks; no HKB/semantic inference.
"""
import json,argparse
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,event_pair,unpack

def req(c,why):
 if not c:raise ValueError(why)
def eq(x,y):return digest(x)==digest(y)

def owner(path):
 raw=Path(path).read_bytes();doc=json.loads(raw);seed=doc['seed'];req(doc['status']=='complete' and len(doc['attempts'])==4,'complete attempted owner');out=[];route=tail=0
 for a in doc['attempts']:
  src=a['source'];policyout={}
  for control,p in a['policies'].items():
   req(control in ('adaptive','frozen','shuffle'),'explicit control');arms={}
   for mode,r in p['arms'].items():
    cnt=Counter();past=[[],[]];prev=[None,None];neg=[None,None];updates=[];start=r['start'][0]
    for i,row in enumerate(r['records']):
     q=row['receipt'];d=q['decision'];g=row['g_update'];t=d['tick'];req(t==start+i+1 and row['pre']['clock']==[t-1,t-1] and g['tick']==t,'unique consecutive actual route tick')
     ev=event_pair(q['frame'],t);req(list(ev)==q['events']==g['events'] and g['route_decision_sha']==d['sha'] and g['frame_sha']==digest(q['frame']) and g['policy']==p['policy_pin'],'same native frame/decision bound')
     req(g['sha']==digest({k:v for k,v in g.items() if k!='sha'}),'g update receipt SHA');updates.append(g)
     for z in range(2):
      pr=d['pred'][z];u=g['updates'][z];learn=u['update'];req(pr['zone']==u['zone']==z and pr['tick']==t and pr['g_policy']==g['policy'] and pr['g_state_before']==g['state_before'][z]==u['prior_state'] and g['state_after'][z]==u['next_state'] and pr['g_decision_sha']==u['predict_sha']==learn['decision_sha'],'prior forecast state/zone/tick exact')
      if prev[z] is not None:req(prev[z]==u['prior_state'],'after to next pre state chain')
      req(u['event']==learn['actual']==ev[z],'actual outcome same-tick only');past[z].append(ev[z]);expected_label=ev[z]
      if control=='shuffle':
       key=int(sha256(f'{seed}:{z}:{t}:Y489-shuffle'.encode()).hexdigest()[:16],16);expected_label=past[z][key%len(past[z])]
      req(learn['learn_label']==expected_label,'causal learned label or shuffled past/current only')
      safe=pr['status'] not in ('chemical_refusal','out_of_fit_domain');expected=neg[z]
      if control!='frozen' and safe and not expected_label:expected=pr['raw_score'] if expected is None else max(expected,pr['raw_score'])
      changed=expected!=neg[z];req(u['negative_before']==learn['negative_before']==neg[z] and u['negative_after']==learn['negative_after']==expected and u['envelope_changed']==learn['changed']==changed,'exact local negative-envelope update only after actual label')
      neg[z]=expected;prev[z]=u['next_state'];delta=q['deliveries'][z];delivered=bool(delta is not None and np.any(unpack(delta['realized'])>0));kind='nonzero' if delivered else 'zero';cnt['zone_ticks']+=1;cnt[kind+'_ticks']+=1;cnt[kind+'_events']+=int(ev[z]);cnt[kind+'_changes']+=int(changed);cnt['envelope_changes']+=int(changed);cnt['accepted']+=int(pr['accepted']);cnt['accepted_false']+=int(pr['accepted'] and not ev[z]);cnt['accepted_true']+=int(pr['accepted'] and ev[z]);cnt['missing_base']+=int(delta is None)
      if changed and control=='adaptive':req(not ev[z],'adaptive negative envelope not changed on true actual event')
    req(r['route_ticks']==len(updates) and r['g_updates']==[len(updates)]*2 and r['g_final_state']==prev and sum(r['g_envelope_changes'])==cnt['envelope_changes'] and r['g_receipt_sha']==digest(updates),'terminal causal update counts and exact chain')
    req(r['tail_ticks']==len(r['tail']) and r['physical_ticks']==len(updates)+len(r['tail']) and r['h_unchanged'],'terminal physical count and native h pin assertion')
    route+=r['route_ticks'];tail+=r['tail_ticks'];arms[mode]=dict(status=r['status'],qualified=r['field']['status']=='qualified_support_assisted',route_ticks=r['route_ticks'],tail_ticks=r['tail_ticks'],physical_ticks=r['physical_ticks'],counts=dict(cnt),g_final_state=r['g_final_state'])
   policyout[control]=dict(arms=arms,strict=p['strict']['strict'],matched_contrasting_ticks=p['strict']['matched_contrasting_ticks'],matched_no_contrast_ticks=p['strict']['matched_no_contrast_ticks'])
  out.append(dict(source=src,policies=policyout))
 req(doc['physical_ticks']==route+tail+8+(20 if doc['trained'] else 0),'all owner physical ticks route/tail/warmup/training')
 return dict(seed=seed,archive_sha=sha256(raw).hexdigest(),physical_ticks=doc['physical_ticks'],route_ticks=route,tail_ticks=tail,sources=out)

def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[owner(a.directory/f'{seed}.json') for seed in (27971,27973,27977)];agg={}
 for control in ('adaptive','frozen','shuffle'):
  agg[control]={}
  for mode in ('correct','sham'):
   arms=[s['policies'][control]['arms'][mode] for o in rows for s in o['sources']];c=Counter()
   for r in arms:c.update(r['counts'])
   agg[control][mode]=dict(qualified=sum(r['qualified'] for r in arms),attempts=len(arms),route_ticks=sum(r['route_ticks'] for r in arms),physical_ticks=sum(r['physical_ticks'] for r in arms),counts=dict(c))
  agg[control]['strict_pairs']=sum(s['policies'][control]['strict'] for o in rows for s in o['sources']);agg[control]['strict_correct_qualified']=sum(s['policies'][control]['strict'] and s['policies'][control]['arms']['correct']['qualified'] for o in rows for s in o['sources'])
 comparisons={}
 for other in ('frozen','shuffle'):
  ss=[s for o in rows for s in o['sources']];comparisons[other]=dict(gain=sum(s['policies']['adaptive']['arms']['correct']['qualified'] and not s['policies'][other]['arms']['correct']['qualified'] for s in ss),loss=sum(not s['policies']['adaptive']['arms']['correct']['qualified'] and s['policies'][other]['arms']['correct']['qualified'] for s in ss),same=sum(s['policies']['adaptive']['arms']['correct']['qualified']==s['policies'][other]['arms']['correct']['qualified'] for s in ss))
 out=dict(scope='focused independent causal local g update/zero-vs-nonzero dose stratification, no new physical ticks',owners=rows,aggregate=agg,comparisons=comparisons,physical_ticks=sum(o['physical_ticks'] for o in rows));a.out.write_text(json.dumps(out,indent=2));print(json.dumps(dict(aggregate=agg,comparisons=comparisons),indent=2))
if __name__=='__main__':main()
