"""Actual native continuity diagnostic, additive binding of frozen G13e runner."""
from __future__ import annotations
import argparse,contextlib,hashlib,json,sys
from dataclasses import dataclass
from pathlib import Path
import run_readwindow as base
from read_window_scope import FixedReadScope,POLICIES
from continuous_recovery_scope import ContinuousRecoveryScope,verify_pins
from continuity_reference import ContinuityReference
BASE_SHA='14b9c50e8f398740302a974e3fdcc27d36ddc0b830bb49a83b8600857c78dabe'
def require(v,why):
 if not v:raise RuntimeError(why)
@dataclass(frozen=True)
class Plan:
 name:str
 base:object
 carry:object
 @property
 def cap(self):return self.base.cap
 @property
 def dwell(self):return self.base.dwell
 @property
 def recovery(self):return self.base.recovery
PLANS=(Plan('fixed_1plus1',POLICIES[0],False),Plan('fixed_2plus0',POLICIES[1],None),Plan('fixed_1plus1_carry',POLICIES[0],True))
class ComposedScope:
 def __init__(self,core,plan,reference):
  require(type(plan)is Plan and plan in PLANS and plan.cap==2,'exact predeclared cap2 control plan')
  self.core=core;self.plan=plan;self.reference=reference;self.rows=[]
 @contextlib.contextmanager
 def scope(self):
  p=self.plan
  # The two existing historical observed control arms must be reproduced
  # in this fresh current owner before any actuation. No re-selection.
  gate=self.reference.control_result()
  if p.carry is True:require(gate['all_historical_control_observations_exact'],'historical observed split/continuous controls not exact, refuse carry before generation')
  fixed=FixedReadScope(self.core,p.base)
  cont=None
  with contextlib.ExitStack()as stack:
   stack.enter_context(fixed.scope())
   if p.carry is not None:cont=stack.enter_context(ContinuousRecoveryScope(self.core,carry=p.carry).scope())
   yield self
  require(len(fixed.rows)>0 and (cont is None or len(cont.rows)==len(fixed.rows)),'one native continuity receipt per logical output decision')
  for i,t in enumerate(fixed.rows):
   require(t['cap']==2 and t['physical_ticks']<=2,'preserve native same cap2 budget')
   row=dict(t); row['arm_plan']=p.name
   if cont is not None:
    c=cont.rows[i];require(c['physical_ticks']==t['physical_ticks'] and c['window_ticks']==[p.dwell]*t['actual_windows'] and [z['tick']for z in c['actual_ticks']]==t['decoder_frames'],'native continuity, physical clock and original allocator join')
    row['continuity_receipt']=c
   else: row['continuity_receipt']=None
   if p.carry is True:row['control_gate']=gate
   self.rows.append(row)
def source_clone(reference):
 require(hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()==BASE_SHA,'exact frozen parent read-window private clone')
 verify_pins()
 f=base.source_clone(reference);ns=f.__globals__
 require(ns['POLICIES']==POLICIES and ns['FixedReadScope'] is FixedReadScope and ns['TEACHER_ARMS']==('ordered',),'exact frozen base private clone seams')
 # Private function namespace only; no donor globals or source files mutate.
 ns['POLICIES']=PLANS
 ns['FixedReadScope']=lambda core,plan:ComposedScope(core,plan,reference)
 return f
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--prior',required=True,type=Path);p.add_argument('--window-prior',required=True,type=Path);p.add_argument('--check',action='store_true');a=p.parse_args()
 ref=ContinuityReference(a.prior,a.window_prior);fn=source_clone(ref)
 if a.check:
  require(fn.__globals__['POLICIES']==PLANS and len(PLANS)==3 and all(x.cap==2 for x in PLANS),'three same-cap actual controls')
  print('exact frozen sole ordered teacher clone + three native read-only continuity plans; no owner created');return
 sys.argv=[sys.argv[0],'--repo',str(a.repo),'--assets',str(a.assets),'--out',str(a.out)]
 require(not a.out.exists(),'fresh exclusive raw output')
 try:fn()
 except BaseException as e:
  seen=False
  if a.out.exists():
   for l in a.out.open():
    try:seen=json.loads(l).get('stage')=='terminal'
    except json.JSONDecodeError:break
  if not seen:
   with a.out.open('a')as f:f.write(json.dumps(dict(stage='terminal',status='FAIL_CONTINUITY_DIAGNOSTIC',error_type=type(e).__name__,reason=str(e),release_permitted=False,discarded_disposable_owner=True,observed_control_gate=ref.control_result()),sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
  raise
if __name__=='__main__':main()
