"""Small detached call-shape fixture and exact real native API inspection only."""
import inspect
from types import SimpleNamespace
from read_window_scope import FixedReadScope,POLICIES,file_sha,FLAT_SHA,INTEGRATED_SHA
def fixture(event_first=False):
 class Life:
  def __init__(self):
   self.cfg=SimpleNamespace(ticks_per_token=4,language_full_window=False);self.training_active=False;self.dwell_refractory_continuation_enabled=False
  def allocate_dwell_budget(self,core,value_signal,*,min_ticks=1,max_ticks=None):
   assert min_ticks==max_ticks
   return dict(min_ticks=min_ticks,max_ticks=max_ticks,allocated_ticks=min_ticks)
 class Core:
  def __init__(self):
   self.life=Life();self.chemistry=SimpleNamespace(tick=100,phase='awake');self.spiking_language_loop=SimpleNamespace(stop_on_zonal_event=False);self.calls=[]
  def _require_life(self):return self.life
  def _language_token_distribution(self,q,prefix,pos,*,mesh_recovery_extra_windows=0):
   assert self.life.cfg.language_full_window is True
   ticks=[];reports=[]
   for attempt in range(mesh_recovery_extra_windows+1):
    alloc=self.life.allocate_dwell_budget(self,.5,min_ticks=4)
    d=alloc['allocated_ticks'];before=self.chemistry.tick
    ticks.extend(range(before+1,before+d+1));self.chemistry.tick+=d;self.calls.append(d)
    event=event_first and attempt==0;reports.append(dict(window=attempt,actual_ticks=d,final_zonal_event=event))
    if event:break
   return [],None,SimpleNamespace(zone_event_frames=[SimpleNamespace(tick_id=t)for t in ticks],dwell_telemetry=dict(recovery_windows=reports)),None
 return Core()
def test():
 for policy in POLICIES:
  for event_first in (True,False):
   core=fixture(event_first);orig=core._language_token_distribution;alloc=core.life.allocate_dwell_budget
   with FixedReadScope(core,policy,fixture=True).scope()as scope:
    core._language_token_distribution(None,[],0,mesh_recovery_extra_windows=policy.recovery)
   row=scope.rows[0];expected=policy.dwell if event_first else policy.cap
   assert row['physical_ticks']==expected and row['budget_filled']==(expected==policy.cap)and core.life.cfg.ticks_per_token==4 and not core.life.cfg.language_full_window and core._language_token_distribution==orig and core.life.allocate_dwell_budget==alloc and '_language_token_distribution'not in vars(core)and 'allocate_dwell_budget'not in vars(core.life)
 for broken in ('recovery','training','phase'):
  core=fixture();p=POLICIES[0]
  if broken=='training':core.life.training_active=True
  if broken=='phase':core.chemistry.phase='asleep'
  try:
   with FixedReadScope(core,p,fixture=True).scope():core._language_token_distribution(None,[],0,mesh_recovery_extra_windows=0 if broken=='recovery'else p.recovery)
   raise AssertionError('unsafe scope accepted')
  except RuntimeError:pass
  assert core.chemistry.tick==100 and not core.life.cfg.language_full_window and '_language_token_distribution'not in vars(core)
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 from ziwago.organism.integrated import IntegratedOrganism,IntegrationConfig
 from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
 assert file_sha(inspect.getsourcefile(Flat._language_token_distribution))==FLAT_SHA and file_sha(inspect.getsourcefile(IntegratedOrganism.allocate_dwell_budget))==INTEGRATED_SHA
 assert 'max_ticks'in inspect.signature(IntegratedOrganism.allocate_dwell_budget).parameters and IntegrationConfig.ticks_per_token==4 and IntegrationConfig.language_full_window is False and CoincidenceLanguageLoop.stop_on_zonal_event is False and IntegratedOrganism.dwell_refractory_continuation_enabled is False
 print('fixed read window fixtures PASS all four caps / early stop / restoration / strict read-only rejects; exact native allocator max_ticks API pinned; no owner created')
if __name__=='__main__':test()
