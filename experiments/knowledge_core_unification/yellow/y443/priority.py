"""Both source-priority and fixed coordinate-sham candidates must be certified
and have exactly equal bounded quantized tonic L1 before either may execute.
No answer labels, native basal dominance or adaptive target fitting.
"""
import numpy as np
from experiments.knowledge_core_unification.yellow.y393.fast import fast
from experiments.knowledge_core_unification.yellow.y391.guard import Q,BASE
from experiments.knowledge_core_unification.yellow.y434.calibration import predict,MAX_TONIC_L1

def matched(gap,slope,eligible,priority,target,*,sham):
 p=np.asarray(priority,dtype=float)
 if p.shape!=(128,) or not np.isfinite(p).all() or np.any(p<0):raise ValueError('invalid qualified priority')
 if target is None:return None,dict(admitted_mask=False,reason='neutral_anchor_no_feasible_target')
 if type(target) is not int or not 1<=target<=32:raise ValueError('invalid anchor target')
 sols=[];receipts=[]
 for pp in (p,np.roll(p,17)):
  sol,status,shortcut=fast(gap,slope,eligible,pp,target)
  if sol is None:receipts.append(dict(status=status,shortcut=bool(shortcut),cost_l1_q=None));sols.append(None);continue
  cur,mask,cert=sol;cur=np.asarray(cur).reshape(128);mask=np.asarray(mask,dtype=bool).reshape(128)
  quant=np.rint((cur-BASE)*Q).astype(np.int64);assert np.max(abs(cur-(BASE+quant/Q)))<1e-8
  cost=int(np.abs(quant).sum());receipts.append(dict(status=status,shortcut=bool(shortcut),cost_l1_q=cost,current_q=quant.tolist(),mask=mask.tolist(),priority_overlap=float(pp[mask].sum()),source_support=int(np.sum(mask&(pp>0)))))
  sols.append(cur)
 rec=dict(candidates=receipts,target=target,eligible_count=int(eligible.sum()),priority_support=int(np.sum(p>0)),matched_cost=False,admitted_mask=False)
 if any(s is None for s in sols):rec['reason']='candidate_unreachable';return None,rec
 a,b=[r['cost_l1_q'] for r in receipts]
 if a!=b:rec['reason']='unequal_exact_tonic_cost';return None,rec
 if a>MAX_TONIC_L1*Q:rec['reason']='held_cost_exceeds_anchor_cap';return None,rec
 rec.update(matched_cost=True,admitted_mask=True,tonic_l1=a/Q,mask_equal=receipts[0]['mask']==receipts[1]['mask'],selected=1 if sham else 0)
 return sols[int(sham)].astype(np.float32),rec

def propose(pool,args,kw,priority,target,*,sham):
 if target is None:return None,dict(admitted_mask=False,reason='neutral_anchor_no_feasible_target')
 try:g,k,e,s=predict(pool,args,kw)
 except ValueError as exc:return None,dict(admitted_mask=False,reason=str(exc))
 current,rec=matched(g,k,e,priority,target,sham=sham)
 rec.update(base_count=int(s.sum()),gap=g,slope=k,eligible=e)
 return current,rec
