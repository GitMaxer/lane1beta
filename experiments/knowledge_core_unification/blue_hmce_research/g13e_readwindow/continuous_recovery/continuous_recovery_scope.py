"""Experimental native read-only continuity of an endogenous awake route.

No imposed expert ID, target, phase label, token, supervision, schedule extension
or direct decoder operation. Explicit opt-in; no default modification.
"""
from __future__ import annotations
import contextlib,functools,hashlib,inspect,os,threading
from pathlib import Path
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.integrated import IntegratedOrganism
from ziwago.cortex.afferent_delivery import recovery_window,current_delivery
from ziwago.cortex.routing_ids import validate_route_lock_ids
PINS={
 Flat._present_language_window:'65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30',
 IntegratedOrganism.present:'41af6a017496758433a9c3aa48c3e4448032c9a16de2d41e1c3c8a68d23b5575',
 IntegratedOrganism.tick:'41af6a017496758433a9c3aa48c3e4448032c9a16de2d41e1c3c8a68d23b5575',
 recovery_window:'7367effd57c4417017c0dc4f34e6766a0e19f264d4a32c8f7a45cd95b0ad0bbd',
 validate_route_lock_ids:'7dab2effa70e34838e916a1381409ace6ac3b66a090edca9d371c6df252cd17e',
}
def require(v,why):
 if not v:raise RuntimeError(why)
def same(fn,native):
 f=inspect.unwrap(fn)
 return getattr(f,'__func__',f) is inspect.unwrap(native)
def verify_pins():
 for fn,expected in PINS.items():
  p=Path(inspect.getsourcefile(inspect.unwrap(fn)))
  require(hashlib.sha256(p.read_bytes()).hexdigest()==expected,'exact frozen native source '+p.name)
@contextlib.contextmanager
def hooked(obj,name,fn):
 old=vars(obj).get(name);had=name in vars(obj)
 setattr(obj,name,fn)
 try:yield
 finally:
  require(vars(obj).get(name)is fn,'foreign replacement during continuity scope')
  if had:setattr(obj,name,old)
  else:delattr(obj,name)
class ContinuousRecoveryScope:
 """Carry actual first awake tick's ordered route into a later recovery call.

    Intercepts only the exact existing native _present_language_window and
    its synchronous actual tick calls. Native present remains responsible
    for dwell budget, onset, frame merge, recovery stop and physics.
    Native _auto_route_lock_phase='awake' still invalidates the lock on a
    physiological phase transition *inside* the actual tick.
 """
 def __init__(self,core,*,carry:bool,fixture=False):
  require(type(carry)is bool,'explicit carry or pass-through control')
  self.core=core;self.carry=carry;self.fixture=fixture;self.rows=[];self._active=False
 @contextlib.contextmanager
 def scope(self):
  verify_pins()
  core=self.core;life=core._require_life();fn=core._present_language_window;tick=life.tick
  if not self.fixture:require(type(core)is Flat and type(life)is IntegratedOrganism,'exact native core/life classes')
  require(same(fn,Flat._present_language_window)and same(tick,IntegratedOrganism.tick)and same(life.present,IntegratedOrganism.present),'exact actual native presentation/tick call chain')
  require(not self._active,'non-nested single owner continuity scope')
  owner_thread=(os.getpid(),threading.get_ident());self._active=True
  @functools.wraps(fn)
  def presentation(x,*,concepts,cortical_learning,hippocampal_learning,dwell_value_signal,min_dwell,extra_windows):
   require(self._active and owner_thread==(os.getpid(),threading.get_ident()),'owning thread')
   require(str(core.chemistry.phase)=='awake' and not life.training_active and cortical_learning is False and (hippocampal_learning is None or hippocampal_learning is False),'read-only awake native scope')
   require(life.cfg.language_full_window is True and life.cfg.ticks_per_token==4 and not getattr(life,'dwell_refractory_continuation_enabled',False) and not getattr(core.spiking_language_loop,'stop_on_zonal_event',False),'same full-frame policy; no hidden refractory retry')
   require(type(extra_windows)is int and extra_windows==1 and current_delivery() is None,'exact one ordinary recovery call, no competing afferent delivery')
   require(same(life.tick,IntegratedOrganism.tick),'unmodified native entry tick')
   origin=None;closed=False;rows=[];before=int(core.chemistry.tick)
   @functools.wraps(tick)
   def scoped_tick(actual_core,actual_x,**kwargs):
    nonlocal origin,closed
    require(actual_core is core and actual_x is x and kwargs.get('hippocampal_learning_override') is hippocampal_learning and current_delivery() is None and not life.training_active and kwargs.get('capture_refractory_dwell') is False,'exact native read tick, no training or input rewrite')
    onset=kwargs.get('token_event');native_phase=kwargs.get('_auto_route_lock_phase');native_route=kwargs.get('route_lock_ids')
    require(type(onset)is bool and onset==(not rows),'one actual logical onset')
    pre=str(core.chemistry.phase);prev=int(core.chemistry.tick)
    require(prev==before+len(rows),'no extra or hidden physical ticks')
    if not rows:require(pre=='awake' and native_phase=='awake' and native_route is None,'initial routing from actual native router')
    if pre!='awake':closed=True
    if native_route is not None:validate_route_lock_ids(native_route,int(core.moe_cortex.n_columns))
    # A missing lock in later awake tick is the reinitializing present seam.
    # Do NOT override the native call's own existing route or phase policy.
    apply=bool(self.carry and origin is not None and not closed and not onset and native_route is None and native_phase=='awake' and pre=='awake')
    if apply:kwargs['route_lock_ids']=list(origin)
    result=tick(actual_core,actual_x,**kwargs)
    post=str(core.chemistry.phase);now=int(core.chemistry.tick)
    require(now==prev+1,'exact one actual native tick')
    route=tuple(validate_route_lock_ids(list(result.active_expert_ids),int(core.moe_cortex.n_columns)))
    if not rows and pre==post=='awake':origin=route
    if post!='awake':closed=True
    frames=tuple(result.zone_event_frames)
    require(len(frames)==1 and int(frames[0].tick_id)==now,'actual physical frame proven')
    # Native tick's own transition guard authorizes dropping on phase change.
    rows.append(dict(tick=now,phase_before=pre,phase_after=post,token_onset=onset,native_auto_lock_phase=native_phase,native_requested_route=None if native_route is None else list(native_route),origin_route=None if origin is None else list(origin),carried=apply,applied_route=None if kwargs.get('route_lock_ids')is None else list(kwargs['route_lock_ids']),actual_active_route=list(route),transition_invalidates_carry=bool(apply and post!='awake')))
    return result
   with hooked(life,'tick',scoped_tick):
    result=fn(x,concepts=concepts,cortical_learning=cortical_learning,hippocampal_learning=hippocampal_learning,dwell_value_signal=dwell_value_signal,min_dwell=min_dwell,extra_windows=extra_windows)
   counts=[z['actual_ticks']for z in result.dwell_telemetry['recovery_windows']];elapsed=int(core.chemistry.tick)-before
   require(len(counts)in (1,2) and sum(counts)==elapsed==len(rows) and 0<elapsed<=8 and len(result.zone_event_frames)==elapsed,'actual native recovery stop and bounded physical/read frame receipts')
   # Carry iff entering another window in awake phase; there must never be
   # an originated override *inside* the first native presentation.
   require(not any(z['carried']for z in rows[:counts[0]]) and sum(z['carried']for z in rows)<=1,'carry only across window boundary')
   if len(counts)==2 and self.carry and origin is not None and rows[counts[0]]['native_auto_lock_phase']=='awake' and rows[counts[0]]['phase_before']=='awake':
    require(rows[counts[0]]['carried'],'awake continuation lock seam')
   self.rows.append(dict(carry=self.carry,physical_ticks=elapsed,window_ticks=counts,origin_route=None if origin is None else list(origin),actual_ticks=rows))
   return result
  try:
   with hooked(core,'_present_language_window',presentation):yield self
  finally:self._active=False
