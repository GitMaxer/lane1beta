#!/usr/bin/env python3
"""Receipt-only verification of phase/context native credit and free results."""
import json,sys,statistics
from pathlib import Path
from shared_pins import PINNED
from verify_relation_acquisition import need,check_eval,check_lesson
EOS=50256

def check(x,baseline=None):
 need(x['status']=='complete'and x['source_pins']==PINNED and set(x['arms'])==set(x['modes']),'complete phase comparison')
 check_eval(x['baseline']);out={}
 for mode,a in x['arms'].items():
  need(a['root_restored']and [l['sid']for l in a['lessons']]==x['A']*x['waves'],'exact root restore and identical fixed teacher schedule')
  n=sum(check_lesson(l)for l in a['lessons']);phase={'content':[],'stop':[]};witness_ticks=0
  for l in a['lessons']:
   w={v['source']:v for v in l['witnesses']};witness_ticks+=l['witness_ticks'];need(all(v['owner']==l['witness_owner']and v['source_bound']and v['source']in x['witnesses'] for v in w.values()),'actual current source-only witness')
   for credit in l['credit']:
    if credit['local'] is None:continue
    c=credit['local']['certificate'];name='stop'if credit['target']==EOS else'content';need(c['phase']==name,'actual native teacher phase mismatch');context=c['source_context']
    proposed=[z for z in w.values()if name=='stop'or z['context']!=context]
    need(c['witness_count']==len(proposed)and [z['source']for z in c['witnesses']]==[z['source']for z in proposed],'witness span missing/foreign phase')
    need(all(z['feature_sha']==w[z['source']]['feature_sha']for z in c['witnesses']),'actual geometry receipt mismatch')
    if mode=='phase_projected':need(c['protected_score_move']<=4e-6,'rounded projected protected span changed')
    phase[name].append(c)
  last=a['evaluations'][str(x['waves'])];check_eval(last);summ={}
  for name,cs in phase.items():
   active=[c for c in cs if c['witness_count']];summ[name]=dict(scored=len(cs),protected_updates=len(active),rejected=sum(c.get('rounded_rejected',False)or c.get('excluded',False)for c in cs),median_residual_ratio=statistics.median(c['residual_ratio']for c in active)if active else None,max_actual_protected_score_move=max(c['protected_score_move']for c in active)if active else None,median_actual_protected_score_move=statistics.median(c['protected_score_move']for c in active)if active else None,applied_norm_sum=sum(c['actual_norm']for c in cs))
  out[mode]=dict(outcome=a['outcome'],digest_parity=a.get('digest_parity',{}),cache_witness_groups=sum(l.get('cache_stats')is not None for l in a['lessons']),native_scored=n,train_ticks=sum(l['ticks']for l in a['lessons']),witness_ticks=witness_ticks,phase=summ,free_by_wave={w:dict(train=sum(z[s]['correct']for s in x['A']),held=sum(z[s]['correct']for s in x['AH']))for w,z in a['evaluations'].items()})
 if baseline is not None:
  need(baseline['seed']==x['seed']and baseline['A']==x['A'],'waterfill reference seed/inventory mismatch');ref=baseline['evaluations'][str(x['waves'])];check_eval(ref);cold=baseline['evaluations']['0'];parity=all(cold[sid]['mesh']==row['mesh']and cold[sid]['rows']==row['rows']and cold[sid]['output']==row['output']and cold[sid]['finish']==row['finish']for sid,row in x['baseline'].items());out['waterfill_reference']=dict(exact_root=baseline['root_sha']==x['root_sha'],cold_observed_parity=parity,train=sum(ref[s]['correct']for s in x['A']),held=sum(ref[s]['correct']for s in x['AH']),train_ticks=sum(l['ticks']for l in baseline['lessons'][:len(x['A'])*x['waves']]))
 return dict(seed=x['seed'],shape=x['shape'],waves=x['waves'],cache_parity=x.get('cache_parity'),witness_strategy=x.get('witness_strategy'),arms=out)
if __name__=='__main__':print(json.dumps(check(*(json.loads(Path(p).read_text())for p in sys.argv[1:])),indent=2))
