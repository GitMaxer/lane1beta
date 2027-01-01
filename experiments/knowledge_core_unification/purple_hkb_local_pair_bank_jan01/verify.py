from pathlib import Path
from ..purple_hkb_continuous_interaction_jan01.records import load,split

def verify():
 p=Path(__file__).parent;ds=list(load(p));assert len(ds)==4
 stages=ok=near=refused=target=guard=truth=local=prior=retained=whole=0
 for d in ds:
  assert d['initial']['accepted']and d['initial']['heap']==3933 and d['initial_numeric_bytes']==96 and d['initial_record_bytes']==256 and d['initial_actual']['scope']=={'near_exact':32,'refused':0}and d['rollback_exact'];prev=16
  assert d['caller_held_handles_heap']==1668
  for v in d['stages']:
   assert not v['lag']['accepted']and v['all_unaffected_exact']and v['heap']<=4096 and v['record_bytes']-v['numeric_bytes']==160;retained+=(prev-1)*16;prev=v['active'];stages+=1;target+=v['target_ops'];guard+=v['guard_ops'];truth+=v['held_truth_ops'];a=v['actual']['scope'];assert set(a)<={'near_exact','refused'} and sum(a.values())==32;near+=a['near_exact'];refused+=a['refused'];ok+=v['admitted']['accepted']
   assert a['near_exact']==2*v['active'];assert v['heap']==3933+16*v['escapes']
   if 'guard_aba'in v:assert v['guard_aba']['exact_all']and v['guard_aba']['old_stale'];local+=1
   if 'whole_refit'in v:assert v['whole_refit']['old_unaffected_exact']==0 and v['whole_refit']['old_unaffected_count']==240;whole+=240
  if 'prior_cycle'in d:assert all(v['exact_all']for v in d['prior_cycle'])and sum(v['old_category_current']for v in d['prior_cycle'])==1;prior+=len(d['prior_cycle'])
  if 'reclaim'in d:
   q=d['reclaim'];assert q['no_auto_revival']and q['restored']['accepted']and q['explicit_reissue']['accepted']and q['heap']==4093 and q['actual']['scope']=={'near_exact':26,'refused':6}
 assert (stages,ok,near,refused,target,guard,truth,local,prior,retained,whole)==(41,34,1286,26,820,328,164,4,2,9744,2880)
 print('4 transparent records:41 stages,1286 issued exact,26 refusal,9744 exact old category outputs; hard cap and explicit reclaim,4 actual guard ABA,2 prior conflict')
if __name__=='__main__':verify()
