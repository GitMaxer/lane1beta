"""Process-only, native read-window *policy* scope; no owner construction or writes."""
from __future__ import annotations
import contextlib,functools,hashlib,inspect,math,threading,os
from dataclasses import dataclass
from pathlib import Path
FLAT_SHA='65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30'
INTEGRATED_SHA='41af6a017496758433a9c3aa48c3e4448032c9a16de2d41e1c3c8a68d23b5575'
def req(v,m):
 if not v:raise RuntimeError(m)
@dataclass(frozen=True)
class Policy:
 name:str
 dwell:int
 recovery:int
 def __post_init__(self):
  req(type(self.name)is str and type(self.dwell)is int and type(self.recovery)is int and self.dwell in (1,2,4) and self.recovery in (0,1) and self.dwell*(self.recovery+1)<=4,'fixed prospective native read cap')
 @property
 def cap(self):return self.dwell*(self.recovery+1)
POLICIES=(Policy('fixed_1plus1',1,1),Policy('fixed_2plus0',2,0),Policy('fixed_2plus2',2,1),Policy('fixed_4plus0',4,0))
def file_sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fn_base(fn):
 x=inspect.unwrap(fn);return getattr(x,'__func__',x)
@contextlib.contextmanager
def hook(obj,name,fn):
 old=vars(obj).get(name);had=name in vars(obj)
 setattr(obj,name,fn)
 try:yield
 finally:
  req(vars(obj).get(name)is fn,'foreign replacement of exact instance read-window scope')
  if had:setattr(obj,name,old)
  else:delattr(obj,name)
class FixedReadScope:
 """Set full-window mode only inside actual distribution incl. native observer.
 No change to life.cfg.ticks_per_token or route machinery; native allocator's
 existing min/max parameters are constrained to N. Public recovery remains native.
 """
 def __init__(self,core,policy,*,fixture=False):
  req(type(policy)is Policy and policy in POLICIES,'fixed admissible read policy')
  self.core=core;self.policy=policy;self.fixture=fixture;self.rows=[];self._active=False;self._thread=None;self._in=False;self.allocations=[]
 @contextlib.contextmanager
 def scope(self):
  core=self.core;life=core._require_life();p=self.policy
  req(not self._active,'one live owner scope')
  dist=core._language_token_distribution;allocator=life.allocate_dwell_budget
  if not self.fixture:
   from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
   from ziwago.organism.integrated import IntegratedOrganism
   req(type(core)is Flat and type(life)is IntegratedOrganism and fn_base(dist)is Flat._language_token_distribution and fn_base(allocator)is IntegratedOrganism.allocate_dwell_budget,'exact actual native owner/read and allocator API')
   req(file_sha(inspect.getsourcefile(fn_base(dist)))==FLAT_SHA and file_sha(inspect.getsourcefile(fn_base(allocator)))==INTEGRATED_SHA,'exact frozen native API source')
  req('max_ticks'in inspect.signature(allocator).parameters and life.cfg.ticks_per_token==4 and not getattr(life,'dwell_refractory_continuation_enabled',False) and not getattr(core.spiking_language_loop,'stop_on_zonal_event',False),'exact no hidden retries / native max ticks policy')
  self._active=True;self._thread=(os.getpid(),threading.get_ident())
  @functools.wraps(dist)
  def read(*args,**kwargs):
   req(self._active and not self._in and self._thread==(os.getpid(),threading.get_ident()),'live exact scope/thread')
   req(kwargs.get('mesh_recovery_extra_windows',0)==p.recovery,'actual native recovery request matches policy')
   req(str(core.chemistry.phase)=='awake' and not life.training_active,'awake read-only actual native distribution')
   if not self.fixture:
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    require_quiescent_prediction_credit(core.spiking_language_loop,'G13e fixed read window-only diagnostic')
   cfg=life.cfg;old=cfg.language_full_window;req(type(old)is bool and cfg.ticks_per_token==4,'exact unchanged native max tick config')
   before=int(core.chemistry.tick);alloc=[];self._in=True
   @functools.wraps(allocator)
   def allocate(actual_core,value_signal,*,min_ticks=1,max_ticks=None):
    req(self._in and actual_core is core and life.cfg is cfg and cfg.language_full_window is True and cfg.ticks_per_token==4 and min_ticks==4 and max_ticks is None,'actual native full-window allocator call site')
    report=allocator(actual_core,value_signal,min_ticks=p.dwell,max_ticks=p.dwell)
    req(type(report)is dict and report['min_ticks']==report['max_ticks']==report['allocated_ticks']==p.dwell,'native allocator exact fixed requested interval')
    alloc.append(dict(actual_tick_before=int(core.chemistry.tick),value_signal=float(value_signal),requested_native_min=min_ticks,requested_native_max=max_ticks,applied_min=p.dwell,applied_max=p.dwell,actual_native_report=report))
    return report
   try:
    cfg.language_full_window=True
    with hook(life,'allocate_dwell_budget',allocate):out=dist(*args,**kwargs)
    end=int(core.chemistry.tick)
    tokens,logits,co,l5=out
    frames=[f.tick_id for f in co.zone_event_frames]
    elapsed=end-before
    # Native stop after first event permitted. Never create ticks to fill cap.
    req(0<elapsed<=p.cap and frames==list(range(before+1,end+1)),'native full decoder-visible bounded read window evidence')
    dwell=dict(getattr(co,'dwell_telemetry',{})or{})
    planned_ok=(1<=len(alloc)<=p.recovery+1 and elapsed==p.dwell*len(alloc))
    if p.recovery:
     reports=dwell['recovery_windows'];req(len(reports)==len(alloc) and len(reports)<=p.recovery+1 and sum(r['actual_ticks']for r in reports)==elapsed,'actual native recovery receipt and allocation join')
     req(all(r['actual_ticks']==p.dwell for r in reports),'actual fixed native window width; failure is not matched budget')
    else:req(len(alloc)==1 and elapsed==p.dwell,'one actual fixed native window')
    req(planned_ok,'all native fixed allocation slots accounted; no hidden tick fallback')
    pref=list(args[1]if len(args)>1 else kwargs['prefix']);pos=int(args[2]if len(args)>2 else kwargs['pos'])
    self.rows.append(dict(position=pos,prefix=pref,policy=p.name,cap=p.cap,dwell=p.dwell,recovery=p.recovery,tick_before=before,tick_after=end,physical_ticks=elapsed,decoder_frames=frames,actual_windows=len(alloc),budget_filled=elapsed==p.cap,allocation_receipts=alloc,dwell_telemetry=dwell))
    return out
   finally:
    cfg.language_full_window=old;self._in=False
    req(cfg.ticks_per_token==4,'unchanged native routing max tick config')
  try:
   with hook(core,'_language_token_distribution',read):yield self
  finally:
   self._active=False;self._thread=None
