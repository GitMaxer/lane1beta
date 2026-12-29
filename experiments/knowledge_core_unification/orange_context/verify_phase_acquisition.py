#!/usr/bin/env python3
"""Receipt-only verification of phase/context native credit and free results."""
import json,sys,statistics,math,hashlib,struct
from pathlib import Path
from shared_pins import PINNED
from verify_relation_acquisition import need,check_eval,check_lesson
EOS=50256

def feature_sha32(values):
 # Native CPU receipt is a contiguous 1-D torch.float32 tensor. Use the
 # pinned trainer-handoff.data.v1 framing without importing a native owner.
 need(isinstance(values,list)and values and all(type(v) in (float,int)and math.isfinite(v)for v in values),'invalid physical feature values')
 inner=hashlib.sha256(struct.pack('<%df'%len(values),*values)).digest()
 raw=str(('torch.float32',(len(values),))).encode('ascii')+b'\0'+inner
 return hashlib.sha256(b'ziwago.trainer-handoff.data.v1\0'+b't'+struct.pack('>Q',len(raw))+raw).hexdigest()

def verify_feature(r):
 need(feature_sha32(r['feature'])==r['feature_sha'],'physical feature byte digest mismatch')

def check(x,baseline=None):
 need(x['status']=='complete'and x['source_pins']==PINNED and set(x['arms'])==set(x['modes']),'complete phase comparison')
 check_eval(x['baseline']);need(set(x['baseline'])==set(x['A']+x['AH']),'baseline source schedule');out={}
 for mode,a in x['arms'].items():
  need(a['root_restored']and [l['sid']for l in a['lessons']]==x['A']*x['waves'],'exact root restore and identical fixed teacher schedule')
  n=sum(check_lesson(l)for l in a['lessons']);phase={'content':[],'stop':[]};witness_ticks=0
  for l in a['lessons']:
   if x['witness_strategy']=='native_cache':
    cache=l.get('cache_stats');need(cache and cache['owner_sha']==l['witness_owner']and cache['sidecar_sha']==l['witness_sidecar']and cache['hits']==len(x['witnesses'])-1 and cache['misses']==1,'cached current owner/source receipt mismatch')
   for v in l['witnesses']:verify_feature(v)
   need(len({v['source']for v in l['witnesses']})==len(l['witnesses']),'duplicate physical witness')
   w={v['source']:v for v in l['witnesses']};witness_ticks+=l['witness_ticks'];need(all(v['owner']==l['witness_owner']and v['source_bound']and v['source']in x['witnesses'] for v in w.values()),'actual current source-only witness')
   for credit in l['credit']:
    if credit['local'] is None:continue
    verify_feature(credit['local']);c=credit['local']['certificate'];name='stop'if credit['target']==EOS else'content';need(c['phase']==name,'actual native teacher phase mismatch');context=c['source_context']
    proposed=[z for z in w.values()if name=='stop'or z['context']!=context]
    need(c['witness_count']==len(proposed)and [z['source']for z in c['witnesses']]==[z['source']for z in proposed],'witness span missing/foreign phase')
    need(all(z['feature_sha']==w[z['source']]['feature_sha']for z in c['witnesses']),'actual geometry receipt mismatch')
    if mode in ('phase_projected','phase_balanced'):need(c['protected_score_move']<=4e-6,'rounded projected protected span changed')
    if mode=='phase_balanced' and name=='content':
     need(c.get('balanced_content'),'missing balanced content receipt')
     if not c.get('excluded'):
      q=w[c['balanced_source']];need(q['context']==context and c['balanced_feature_sha']==q['feature_sha']and c['balanced_live_support']>0 and c['effective_norm']>0,'balanced current same-context source proof')
    phase[name].append(c)
  last=a['evaluations'][str(x['waves'])];check_eval(last);need(set(last)==set(x['A']+x['AH']),'final source schedule');summ={}
  for name,cs in phase.items():
   active=[c for c in cs if c['witness_count']];summ[name]=dict(scored=len(cs),protected_updates=len(active),rejected=sum(c.get('rounded_rejected',False)or c.get('excluded',False)for c in cs),median_residual_ratio=statistics.median(c['residual_ratio']for c in active)if active else None,max_actual_protected_score_move=max(c['protected_score_move']for c in active)if active else None,median_actual_protected_score_move=statistics.median(c['protected_score_move']for c in active)if active else None,applied_norm_sum=sum(c['actual_norm']for c in cs))
  out[mode]=dict(outcome=a['outcome'],digest_parity=a.get('digest_parity',{}),cache_witness_groups=sum(l.get('cache_stats')is not None for l in a['lessons']),native_scored=n,train_ticks=sum(l['ticks']for l in a['lessons']),witness_ticks=witness_ticks,phase=summ,free_by_wave={w:dict(train=sum(z[s]['correct']for s in x['A']),held=sum(z[s]['correct']for s in x['AH']))for w,z in a['evaluations'].items()})
 if baseline is not None:
  need(baseline['seed']==x['seed']and baseline['A']==x['A'],'waterfill reference seed/inventory mismatch');ref=baseline['evaluations'][str(x['waves'])];check_eval(ref);cold=baseline['evaluations']['0'];parity=all(cold[sid]['mesh']==row['mesh']and cold[sid]['rows']==row['rows']and cold[sid]['output']==row['output']and cold[sid]['finish']==row['finish']for sid,row in x['baseline'].items());out['waterfill_reference']=dict(exact_root=baseline['root_sha']==x['root_sha'],cold_observed_parity=parity,train=sum(ref[s]['correct']for s in x['A']),held=sum(ref[s]['correct']for s in x['AH']),train_ticks=sum(l['ticks']for l in baseline['lessons'][:len(x['A'])*x['waves']]))
 return dict(seed=x['seed'],shape=x['shape'],waves=x['waves'],cache_parity=x.get('cache_parity'),witness_strategy=x.get('witness_strategy'),arms=out)
if __name__=='__main__':print(json.dumps(check(*(json.loads(Path(p).read_text())for p in sys.argv[1:])),indent=2))
