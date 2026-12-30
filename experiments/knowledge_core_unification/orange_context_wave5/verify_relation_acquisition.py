#!/usr/bin/env python3
"""Receipt-only native relation acquisition and optional common-A fork audit."""
import json,sys
from pathlib import Path
from shared_pins import PINNED

def need(ok,msg):
 if not ok:raise ValueError(msg)

def check_eval(rows):
 for sid,r in rows.items():
  need(len(r['mesh'])==len(r['rows']) and all(m['vocab_count']==50257 for m in r['mesh']),'actual full vocabulary native free rows')
  for m,q in zip(r['mesh'],r['rows']):need(m['frame_ticks']==q['frame_ticks']and m['eventful']==q['eventful']and m['feature_sha']==q['feature_sha'],'actual free physical receipt mismatch')
  correct=bool(r['output']==r['expected']and r['finish']=='learned_eos'and all(m['eventful']for m in r['mesh'])and len(r['rows'])==len(r['expected_ids'])and all(v.get('target')==v['winner'] for v in r['rows']))
  need(correct==r['correct'],'strict free answer and EOS mismatch')
 return sum(v['correct']for v in rows.values())

def check_lesson(l):
 need(len(l['writes'])==1 and len(l['mesh'])==len(l['credit'])==2,'actual native two teacher positions')
 w=l['writes'][0];need(w['writer_source']=='native'and w['imprint_source_bpe']==w['native_filtered_source'],'actual native-filtered writer source mismatch')
 need(l['preparation'][0]['route']=='source_fallback'and l['preparation'][0]['source_policy']=='source_only'and l['preparation'][0]['bound'],'shared source-only clause acquisition missing')
 n=0
 for row,credit,target in zip(l['mesh'],l['credit'],w['actual_teacher_trace']):
  need(row['frame_ticks']==credit['ticks']and credit['target']==target and row['vocab_count']==50257,'actual pending teacher credit position mismatch')
  if credit['native_updated']:
   x=credit['local'];need(x and x['target']==target and x['applied_norm']<=x['certificate']['stock_budget']+2e-6,'applied native credit budget')
   n+=1
 return n

def verify(x):
 need(x['status']=='complete'and x['root_restored']and x['source_pins']==PINNED,'actual owner run incomplete')
 need([l['sid']for l in x['lessons']]==x['A']*x['a_waves'],'fixed A recipe')
 counts={};n=sum(check_lesson(l)for l in x['lessons']);need(len(x['evaluations']['0'])==len(x['A']+x['AH']),'baseline full gate')
 for wave,r in x['evaluations'].items():
  check_eval(r);counts[wave]=dict(train=sum(r[s]['correct']for s in x['A']),held=sum(r[s]['correct']for s in x['AH']),eventful_onset=sum(v['mesh'][0]['eventful']for v in r.values()),onset_winner_correct=sum(v['rows'][0].get('target')==v['rows'][0]['winner']for v in r.values()))
 last=x['evaluations'][str(x['a_waves'])];slots=[c for c in(0,1)if all(last[s]['correct']for s in x['A']if s.startswith(f'train-{c}-'))];need(slots==x['A_gate']['acquired_slots']and x['A_gate']['full']==all(last[s]['correct']for s in x['A']),'strict acquired A gate mismatch')
 arms={}
 if x['B_arms']:
  need(slots and set(x['B_arms'])=={'waterfill','guarded_waterfill'},'branch only from acquired A')
  need(x['B_fork_root']==x['B_fork_restored'],'exact actual A fork restoration')
  for mode,a in x['B_arms'].items():
   need(a['root']==x['B_fork_root']and [l['sid']for l in a['lessons']]==x['B']*x['B_waves'],'matched acquired owner & same B teacher schedule')
   m=sum(check_lesson(l)for l in a['lessons']);total_guard=0
   for l in a['lessons']:
    for w in l['captured_old_witnesses']:
     need(w['source']in x['B_witness_sources']and w['owner_sha']==l['current_owner_before']and l['current_old_correct'][w['source']],'non-current or held-out witness affected B guard')
    for c in l['credit']:
     if c['local'] is not None:
      need(c['local']['previous_rows']==len(l['captured_old_witnesses']),'actual current physical guard count drift')
      if mode=='guarded_waterfill':need(c['local']['previous_positive']==c['local']['previous_positive_retained'],'guard rounded positive margin lost')
    total_guard+=len(l['captured_old_witnesses'])
   end=a['evaluations'][str(x['B_waves'])];check_eval(end);old=[s for s in x['A']+x['AH']if last[s]['correct']]
   need(a['outcome']['A_previous_correct']==len(old)and a['outcome']['A_retained']==sum(end[s]['correct']for s in old),'retention denominator drift')
   arms[mode]=dict(outcome=a['outcome'],native_scored=m,train_ticks=sum(l['ticks']for l in a['lessons']),witness_ticks=sum(l['witness_read_ticks']for l in a['lessons']),witnesses=total_guard,applied_norm_sum=sum(c['local']['applied_norm']for l in a['lessons']for c in l['credit']if c['local']is not None))
 else:need(x['B_gate']in ('no_successful_A_binding','acquisition_only','deadline_before_fork'),'unexpected B gate')
 return dict(seed=x['seed'],shape=x['shape'],mode=x['mode'],A_ticks=sum(l['ticks']for l in x['lessons']),A_native_scored=n,A=counts,A_gate=x['A_gate'],B_gate=x['B_gate'],B=arms,root_restored=True)
if __name__=='__main__':print(json.dumps([verify(json.loads(Path(p).read_text())) for p in sys.argv[1:]],indent=2))
