from pathlib import Path
from ..purple_hkb_continuous_interaction_jan01.records import load,split

def verify():
 p=Path(__file__).parent;ds=list(load(p));assert len(ds)==13
 positive=locked=local=guard=transition=0
 for d in ds:
  if 'actual'not in d:
   assert d['rep']==302300 and d['initial_actual']['scope']=={'near_exact':32,'refused':0}
   assert [s['selected_rank']for s in d['stages']]==[2,1,None] and d['stages'][1]['restored_outputs_exact']
   assert [s['actual']['scope']['near_exact']for s in d['stages']]==[32,32,0] and all(not s['delayed']['accepted']and s['old_always_stale']and s['exact_exterior']for s in d['stages']);transition+=1;continue
  outside=d['actual']['compressed']['outside'];n=d['scope_counts'][-1];assert n==32 and sum(outside.values())+n==d['counts'][-1]
  for k,a in d['actual'].items():assert a['outside']==outside and sum(a['scope'].values())==n and set(a['scope'])<={'near_exact','refused'}
  a=d['arms']['compressed']['adapter'];q=d['arms']['full']['adapter'];assert d['arms']['compressed']['heap']<=4096 and not q['accepted']
  if q.get('projected')is not None:assert q['projected']>4096
  if a['accepted']:
   r=a['selected'][-1];assert r in(1,2)and a['precision']==4 and a['numeric_bytes']==(88 if r==1 else 152)and a['heap']==(4004 if r==1 else 4068)and a['global_bound']<=1e-6
   assert d['actual']['compressed']['scope']['near_exact']==32;assert d['diagnostics']['full']['near_exact']==32 and q['diagnostic']['proof']['global_accepted'];assert d['local_revoke']['exact_all']and d['local_revoke']['old_stale'];local+=1
   if d['mode']not in ('product',):
    assert d['actual']['typed']['scope']['near_exact']==0;positive+=32
  else:assert d['actual']['compressed']['scope']['near_exact']==0
  if 'guard_acquisition'in d:
   r=d['guard_acquisition'];assert r['receipts']==12 and r['actual']['scope']['near_exact']==32 and r['revoke_reissue']['exact_all']and r['revoke_reissue']['old_stale'];guard+=1
 assert positive==192 and local==7 and guard==1 and transition==1 # includes locked rank1/rank2 repeats64
 print('13 transparent records; primary natural128, locked64, typed32; 7 guard ABA, independent guard acquisition+12, actual rank transition and exact restoration')
if __name__=='__main__':verify()
