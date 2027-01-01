"""Source-free neutral-anchor local reachability, exact original guard.

Only fit the neutral native query from the same frozen post-training state.
No HKB support, source ID, answer, held correctness or source label enters the
calibration. A disposable local clone is not counted as a physical tick.
"""
from dataclasses import dataclass
from functools import wraps
from contextlib import ExitStack
from hashlib import sha256
import random
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y387.local import clone_pool,arr
from experiments.knowledge_core_unification.yellow.y393.fast import fast
from experiments.knowledge_core_unification.yellow.y391.guard import GUARD,BASE,CAP,Q
from ziwago.organism.trainer_handoff import data_sha256
ANCHOR='Observe a neutral laboratory reference.'
CAP_TARGET=32
MAX_TONIC_L1=64.

def state_hash(core):return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
def rng_pin():
 n=np.random.get_state();return data_sha256((torch.random.get_rng_state(),(n[0],n[1].tolist(),*n[2:]),random.getstate()))
def clocks(core):return int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)

def predict(pool,args,kwargs):
 if pool.cfg.g_d<=0 or len(args)<4 or 'i_ext' in kwargs or kwargs.get('integration_factors') is not None or args[0].device.type!='cpu':raise ValueError('unsupported local predictor')
 if not np.all(arr(args[3])==1.5):raise ValueError('stock tonic current expected')
 rng=torch.random.get_rng_state();c=clone_pool(pool);f={}
 try:o=type(pool).step(c,*args,**dict(kwargs,integration_factors=f))
 finally:torch.random.set_rng_state(rng)
 gap=arr(o.v_s_pre_reset)-arr(o.theta_eff);slope=arr(f['s_from_d'])/float(pool.cfg.g_d)
 eligible=(arr(pool.refr)<=0)&~arr(f['down']).astype(bool);spike=arr(o.s)>0
 if not np.array_equal(spike,eligible&(gap>0)):raise ValueError('baseline comparator mismatch')
 return gap,slope,eligible,spike

def allocate_anchor(gap,slope,eligible,spike):
 """Largest positive feasible count ≤32, with L1 ≤64, no source priority.

 Refuse unresolved candidates, do not claim infeasible simply on timeout.
 Deterministic coordinate priority merely breaks otherwise equal choices.
 """
 if (gap.shape!=(128,) or slope.shape!=(128,) or eligible.shape!=(128,) or eligible.dtype!=bool or not np.isfinite(gap).all() or not np.isfinite(slope).all() or np.any(slope<=0)):raise ValueError('invalid comparator state')
 on=(BASE+(GUARD+1e-10-gap)/slope)*Q;off=(BASE+(-GUARD-1e-10-gap)/slope)*Q
 can_on=eligible&(on<CAP*Q);can_off=(~eligible)|(off>=0)
 lo=int((~can_off).sum());hi=int(can_on.sum());trials=[]
 chosen=None;tonic=None
 for k in range(min(CAP_TARGET,hi),max(0,lo-1),-1):
  if k<=0:break
  # Coordinate order only, no field/answer; actual native reachability governs.
  sol,status,shortcut=fast(gap,slope,eligible,-np.arange(128,dtype=float),k)
  cost=None if sol is None else float(np.abs(sol[0]-BASE).sum());trials.append(dict(target=k,status=status,shortcut=bool(shortcut),tonic_l1=cost))
  if sol is not None and cost<=MAX_TONIC_L1:
   chosen=k;tonic=cost;break
 return dict(target=chosen,anchor_tonic_l1=tonic,eligible=int(eligible.sum()),base_spikes=int(spike.sum()),can_on=hi,must_on=lo,trials=trials,gap=gap.tolist(),slope=slope.tolist(),eligible_mask=eligible.tolist())

@dataclass(frozen=True)
class AnchorPlan:
 baseline_sha:str
 rng_sha:str
 start:tuple
 targets:tuple
 anchor_prompt_sha:str
 receipt_sha:str
 def target(self,tick,zone):
  if not 0<=tick<len(self.targets) or not 0<=zone<2:return None
  return self.targets[tick][zone]
 def validate(self,core):
  if self.baseline_sha!=state_hash(core) or self.rng_sha!=rng_pin() or self.start!=clocks(core) or self.anchor_prompt_sha!=sha256(ANCHOR.encode()).hexdigest():raise ValueError('stale anchor calibration')

def fit_anchor(core):
 baseline=state_hash(core);rp=rng_pin();start=clocks(core);rows={};C=type(core);P=type(core.moe_cortex.columns[0].pyr);orig=P.step;tick_orig=C._single_tick_cortical_step
 index={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};active_tick=None;observed=[]
 @wraps(tick_orig)
 def tick(self,*a,**kw):
  nonlocal active_tick
  if self is not core:return tick_orig(self,*a,**kw)
  before=clocks(core);active_tick=before[0]-start[0]
  try:o=tick_orig(self,*a,**kw)
  finally:active_tick=None
  after=clocks(core)
  if after!=(before[0]+1,before[1]+1):raise RuntimeError('anchor tick mismatch')
  f=o.zone_event_frames[-1];observed.append(dict(tick=int(f.tick_id),clocks=[before,after],active=list(map(int,f.active_zone_ids))))
  return o
 @wraps(orig)
 def pyr(self,*a,**kw):
  if id(self) not in index or active_tick is None:return orig(self,*a,**kw)
  zone=index[id(self)];key=(active_tick,zone)
  if key in rows:raise RuntimeError('duplicate anchor zone')
  try:
   gap,slope,e,s=predict(self,a,kw);r=allocate_anchor(gap,slope,e,s)
  except ValueError as exc:r=dict(target=None,reason=str(exc))
  o=orig(self,*a,**kw);r['actual_spikes']=int(o.s.sum());r['refr_before']=None;rows[key]=r
  if 'base_spikes' in r and r['base_spikes']!=r['actual_spikes']:raise RuntimeError('neutral local predictor diverged')
  return o
 with ExitStack() as st:
  st.enter_context(scoped(C,'_single_tick_cortical_step',tick));st.enter_context(scoped(P,'step',pyr))
  with core.evaluation_context():
   q=core.compute_stimulus_vec64(core.encode_text(ANCHOR));core._prepare_language_query(ANCHOR,q,fast=True,hippocampal_learning_override=False)
   if clocks(core)!=(start[0]+len(observed),start[1]+len(observed)):raise RuntimeError('anchor global clock')
 if state_hash(core)!=baseline or rng_pin()!=rp or clocks(core)!=start:raise RuntimeError('anchor rollback failed')
 target=[];receipt=[]
 for i,ob in enumerate(observed):
  if set(ob['active'])!={z for t,z in rows if t==i}:raise RuntimeError('anchor route mismatch')
  target.append(tuple(rows.get((i,z),{}).get('target') for z in range(2)));receipt.append(dict(**ob,local={str(z):rows[(i,z)] for z in ob['active']}))
 if not receipt:raise RuntimeError('no anchor ticks')
 plan=AnchorPlan(baseline,rp,start,tuple(target),sha256(ANCHOR.encode()).hexdigest(),data_sha256(receipt));plan.validate(core)
 return plan,dict(anchor=ANCHOR,baseline_sha=baseline,rng_sha=rp,start=start,targets=target,receipt_sha=plan.receipt_sha,rollback_exact=True,physical_ticks=len(receipt),rows=receipt,cap_target=CAP_TARGET,max_tonic_l1=MAX_TONIC_L1)
