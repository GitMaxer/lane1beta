from pathlib import Path
from ..purple_hkb_continuous_interaction_jan01.records import load,split

def verify():
 p=Path(__file__).parent;ds=list(load(p));assert len(ds)==2
 sums={'raw':[0,0,0,0,0,0,0],'shared':[0,0,0,0,0,0,0]};reuse=0
 for d in ds:
  assert d['initial_raw']['heap']==3933 and d['initial_shared']['heap']==3935 and len(d['stages'])==16
  prev={'raw':16,'shared':16}
  for v in d['stages']:
   assert v['raw']['target_ops']==v['shared']['target_ops']and v['raw']['guard_ops']==v['shared']['guard_ops']and v['raw']['held_truth_ops']==v['shared']['held_truth_ops']
   for k in ('raw','shared'):
    a=v[k];s=a['scope'];assert a['all_unaffected_exact']and not a['lag']['accepted']and a['heap']<=4096 and s['wrong']==0 and s['near_exact']==2*a['active'];z=sums[k];z[0]+=s['near_exact'];z[1]+=s['refused'];z[2]+=a['admitted']['accepted'];z[3]+=a['target_ops'];z[4]+=a['guard_ops'];z[5]+=a['held_truth_ops'];z[6]+=(prev[k]-1)*16;prev[k]=a['active']
   g=v['shared'];assert g['basis_exact_from_first'];reuse+=g['admitted'].get('mode')=='residual-reuse'
   if v['category'] in range(1,14):assert g['admitted']['mode']==('residual-new'if v['category']==1 else'residual-reuse')and g['scope']['near_exact']==32
   if v['category']==14:assert g['admitted']['mode']=='escape'and g['scope']['near_exact']==32
  assert d['origin_aba']['basis_exact']and d['origin_aba']['old_stale']and d['origin_aba']['all_outputs_exact'];assert d['origin_restore']['raw_explicit_reclaim']['accepted'];assert d['final_raw_heap']==4093 and d['final_shared_heap']==4015
  assert d['final_actual_raw']['scope']=={'near_exact':24,'refused':8}and d['final_actual_shared']['scope']=={'near_exact':30,'refused':2}
 assert sums=={'raw':[964,60,22,640,256,128,7360],'shared':[1020,4,30,640,256,128,7680]}and reuse==24
 print('2 exact transparent records;32 same-budget stages, shared1020 vs raw964, exact old outputs7680, immutable origin ABA, final30 vs24 per world')
if __name__=='__main__':verify()
