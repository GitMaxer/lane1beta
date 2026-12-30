"""Call actual frozen Flat recovery, Integrated.present and Integrated.tick.

Synthetic tick implementation only. No organism constructed, no native efficacy.
"""
import torch
from dataclasses import dataclass
from types import SimpleNamespace
from continuous_recovery_scope import ContinuousRecoveryScope,verify_pins,Flat,IntegratedOrganism
@dataclass
class Result:
 combined_spikes:torch.Tensor
 combined_l5_drive:torch.Tensor
 gating_weights:torch.Tensor
 active_expert_ids:list
 active_expert_names:list
 spike_count_window:torch.Tensor
 zone_event_frames:tuple
 mean_somatic_fep_error:float=0.
 mean_apical_fep_error:float=0.
 dwell_telemetry:dict=None
 combined_formal_l5_drive:torch.Tensor=None
class FakeLife:
 present=IntegratedOrganism.present
 tick=IntegratedOrganism.tick
 _frame_has_valid_zonal_event=staticmethod(IntegratedOrganism._frame_has_valid_zonal_event)
 def __init__(self,width=1,transition=None,early=False,fault=False):
  self.cfg=SimpleNamespace(ticks_per_token=4,language_full_window=True,validate_controls=lambda:None)
  self.training_active=False;self.dwell_refractory_continuation_enabled=False
  self.width=width;self.transition=transition;self.early=early;self.fault=fault;self.seen=[]
 def _assert_tick_consistent(self,*a):pass
 def allocate_dwell_budget(self,core,val,*,min_ticks=1,max_ticks=None):
  return dict(allocated_ticks=self.width,status='adaptive',min_ticks=1,max_ticks=4)
 def _tick_impl(self,core,x,**kw):
  # Fixture dynamics: endogenous initial route [3,1], changed second fresh
  # router [0,2], second/4th spike only with retained original route.
  t=core.chemistry.tick+1
  if self.fault and t==2:raise ValueError('injected fixture exception pre-mutation')
  if self.transition==t:core.chemistry.phase='nrem'
  lock=kw['route_lock_ids']
  # Mirror exact checked phase invalidation seam; not real physiology.
  if kw['_auto_route_lock_phase'] is not None and core.chemistry.phase!=kw['_auto_route_lock_phase']:lock=None
  ids=list(lock) if lock is not None else ([3,1]if t==1 else[0,2])
  event=bool(self.early and t==1 or (t%2==0 and ids==[3,1]))
  core.chemistry.tick=t;self.seen.append((t,kw['token_event'],ids,kw['_auto_route_lock_phase'],kw['route_lock_ids']))
  frame=SimpleNamespace(tick_id=t,mesh_activity=torch.tensor([event],dtype=torch.float32))
  return Result(torch.tensor([float(event)]),torch.tensor([float(event)]),torch.ones(4),ids,[str(z)for z in ids],torch.tensor([[float(event)]]),(frame,))
class Core:
 _present_language_window=Flat._present_language_window
 def __init__(self,**kw):
  self.life=FakeLife(**kw);self.chemistry=SimpleNamespace(tick=0,phase='awake')
  self.moe_cortex=SimpleNamespace(n_columns=4)
  self.spiking_language_loop=SimpleNamespace(stop_on_zonal_event=False,_final_zonal_source_mask=lambda frame:frame.mesh_activity.bool())
 def _require_life(self):return self.life
def run(carry,*,width=1,recovery=1,transition=None,early=False,fault=False,hippo=None):
 c=Core(width=width,transition=transition,early=early,fault=fault)
 base=c._present_language_window;tick=c.life.tick
 args=dict(concepts=[],cortical_learning=False,hippocampal_learning=hippo,dwell_value_signal=.5,min_dwell=1,extra_windows=recovery)
 x=torch.ones(64)
 if carry is None:r=base(x,**args);return c,r,None
 with ContinuousRecoveryScope(c,carry=carry,fixture=True).scope()as observer:
  r=c._present_language_window(x,**args)
 assert c._present_language_window==base and c.life.tick==tick and '_present_language_window'not in vars(c)and 'tick'not in vars(c.life)
 return c,r,observer.rows
def test():
 verify_pins()
 a,ra,ar=run(False)
 b,rb,br=run(True)
 q,rq,_=run(None,width=2,recovery=0)
 # Actual methods used: real split reset vs carried split and native contiguous
 assert [z[2]for z in a.life.seen]==[[3,1],[0,2]]
 assert [z[2]for z in b.life.seen]==[z[2]for z in q.life.seen]==[[3,1],[3,1]]
 assert ar[0]['physical_ticks']==br[0]['physical_ticks']==len(rq.zone_event_frames)==2
 assert [z['carried']for z in ar[0]['actual_ticks']]==[False,False]
 assert [z['carried']for z in br[0]['actual_ticks']]==[False,True]
 assert b.life.seen[0][1]and not b.life.seen[1][1]
 assert torch.equal(rb.combined_spikes,rq.combined_spikes) and not torch.equal(rb.combined_spikes,ra.combined_spikes)
 # Real recovery decides early stop, route injection never occurs.
 c,r,rows=run(True,early=True);assert c.chemistry.tick==1 and not any(z['carried']for z in rows[0]['actual_ticks'])
 # Phase change occurs in second synthetic implementation; native guard seam
 # receives the original awake phase and ignores supplied previous route.
 c,r,rows=run(True,transition=2);assert c.chemistry.tick==2 and c.life.seen[-1][2]==[0,2] and rows[0]['actual_ticks'][-1]['transition_invalidates_carry']
 # Explicit None and False hippocampal overrides both read-only.
 c,r,rows=run(True,hippo=False);assert c.chemistry.tick==2
 # Unsupported active training / external phase / hippo learning / recovery
 for failure in ('training','phase','hippo','recovery','fault'):
  c=Core(fault=failure=='fault');base=c._present_language_window;tick=c.life.tick
  if failure=='training':c.life.training_active=True
  if failure=='phase':c.chemistry.phase='nrem'
  try:
   with ContinuousRecoveryScope(c,carry=True,fixture=True).scope():
    c._present_language_window(torch.ones(64),concepts=[],cortical_learning=False,hippocampal_learning=True if failure=='hippo'else None,dwell_value_signal=.5,min_dwell=1,extra_windows=2 if failure=='recovery'else 1)
   raise AssertionError('unsafe scope allowed')
  except (RuntimeError,ValueError):pass
  assert c._present_language_window==base and c.life.tick==tick and '_present_language_window' not in vars(c) and 'tick' not in vars(c.life)
  assert c.chemistry.tick==(1 if failure=='fault'else 0)
 print('PASS exact frozen Flat recovery + Integrated.present + Integrated.tick on synthetic tick_impl; route carry/control/contiguous, timing, onset, early stop, transition guard receipt, failure restoration. No owner.')
if __name__=='__main__':test()
