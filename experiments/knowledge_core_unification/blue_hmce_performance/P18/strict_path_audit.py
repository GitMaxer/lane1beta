"""Independent immutable reference re-audit, no native owner and no actuator.
Input rows MUST be independently parsed/verified actual native receipts, not fixture
metadata. This module verifies ledger consistency, not external raw authenticity.
"""
from dataclasses import dataclass,asdict
import hashlib,json,math,sys
from pathlib import Path
from types import MappingProxyType
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'blue_hmce_engineering'))
from temporal_dose_v18 import Slot,Actual,Reference,PHASES,tolerance,valid_digest,ABS_TOL,REL_TOL
def req(v,m):
 if not v:raise RuntimeError(m)
def H(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
@dataclass(frozen=True)
class Anchor:
    owner_sha:str;W_sha:str;tick:int
    def __post_init__(self):
        req(valid_digest(self.owner_sha) and valid_digest(self.W_sha) and type(self.tick)is int and self.tick>=0,'typed actual anchor')
@dataclass(frozen=True)
class FrozenReference:
    """Immutable independent parsed stock calibration; exact schedule and owner restore."""
    anchor:Anchor
    restored:Anchor
    slots:tuple
    stock:tuple
    teacher_windows:tuple
    train_sources:tuple
    fraction:float=.65
    abs_tol:float=ABS_TOL
    rel_tol:float=REL_TOL
    def __post_init__(self):
        req(type(self.anchor)is Anchor and self.anchor==self.restored,'complete reference owner restoration')
        req(type(self.slots)is tuple and type(self.stock)is tuple and type(self.teacher_windows)is tuple and len(self.slots)==len(self.stock)==len(self.teacher_windows)>0,'complete frozen reference')
        req(type(self.train_sources)is tuple and len(self.train_sources)==len(set(self.train_sources)) and all(valid_digest(s)for s in self.train_sources),'exact frozen train-only source roster')
        req(type(self.fraction)is float and self.fraction==.65 and type(self.abs_tol)is float and self.abs_tol==ABS_TOL and type(self.rel_tol)is float and self.rel_tol==REL_TOL,'fixed prospective fraction and tolerances')
        req(all(type(s)is Slot and s.index==i and s.source_sha in self.train_sources for i,s in enumerate(self.slots)),'exact source/teacher roster/order; no held reference')
        verify_chain(self.stock,self.teacher_windows,self.slots,self.anchor)
    @property
    def digest(self):return H(asdict(self))
    def ref(self):
        return tuple(Reference(s,r.applied,r.eventful,r.receipt_sha)for s,r in zip(self.slots,self.stock))
def verify_chain(rows,windows,slots,anchor):
    req(type(rows)is tuple and type(windows)is tuple and len(rows)==len(windows)==len(slots),'complete actual native slot count')
    prev=None
    for i,(r,w,s) in enumerate(zip(rows,windows,slots)):
        req(type(r)is Actual and r.slot==s and type(w)is tuple and 0<len(w) and all(type(t)is int for t in w),'exact typed actual source/teacher/window slot')
        req(w==tuple(range(r.tick_start+1,r.tick_end+1)),'actual native chronological contiguous window')
        req(r.w_before==(anchor.W_sha if prev is None else prev.w_after)and r.tick_start>=(anchor.tick if prev is None else prev.tick_end),'actual W/tick continuity and exact initial anchor')
        prev=r
    req(prev is not None,'nonempty actual chain')
@dataclass(frozen=True)
class Arm:
    anchor:Anchor;restored:Anchor;rows:tuple;windows:tuple;reference_sha:str
def score(reference,expected_reference_sha,arm):
    req(type(reference)is FrozenReference and valid_digest(expected_reference_sha) and reference.digest==expected_reference_sha==arm.reference_sha,'exact independently pinned frozen calibration, no substitution')
    req(type(arm)is Arm and arm.anchor==arm.restored==reference.anchor,'exact complete native owner restore')
    verify_chain(arm.rows,arm.windows,reference.slots,reference.anchor)
    cumulative={p:[] for p in PHASES};targets={p:[] for p in PHASES};per=[]
    for i,(r,r0,w,w0) in enumerate(zip(arm.rows,reference.stock,arm.windows,reference.teacher_windows)):
        target=reference.fraction*r0.applied;phase=r.slot.phase;req(r.applied<=target,'exact per-slot represented dose no overspend')
        cumulative[phase].append(r.applied);targets[phase].append(target)
        a=math.fsum(cumulative[phase]);t=math.fsum(targets[phase]);slot_ok=(target-r.applied<=tolerance(target,reference.abs_tol,reference.rel_tol)and(target==0 or(r.eventful and r.applied>0)));prefix_ok=t-a<=tolerance(t,reference.abs_tol,reference.rel_tol)
        per.append(dict(index=i,phase=phase,target=target,actual=r.applied,target_prefix=t,actual_prefix=a,dose_slot_qualified=slot_ok,dose_prefix_qualified=prefix_ok,reference_eventful=r0.eventful,actual_eventful=r.eventful,event_mask_match=r.eventful==r0.eventful,reference_tick_tuple=w0,actual_tick_tuple=w,native_window_offsets_match=tuple(x-arm.anchor.tick for x in w)==tuple(x-reference.anchor.tick for x in w0)))
    dose=all(x['dose_slot_qualified']and x['dose_prefix_qualified']for x in per);event=all(x['event_mask_match']for x in per);time=all(x['native_window_offsets_match']for x in per)
    return dict(reference_sha=reference.digest,fraction=reference.fraction,abs_tol=reference.abs_tol,rel_tol=reference.rel_tol,slots=per,matched_W_path_and_event_mask=dose and event,matched_observed_teacher_tick_path=time,qualified_W_and_observed_tick_path=dose and event and time,scope='ledger consistency only, actual raw source/owner receipts required externally; matched physical ticks not matched physiology',native_activation=False)

def paired(reference,expected_reference_sha,arms):
    req(type(arms)is tuple and len(arms)>=2,'independent complete comparison arms')
    r=tuple(score(reference,expected_reference_sha,a)for a in arms)
    spread=[]
    for i in range(len(reference.slots)):
        rows=[x['slots'][i]for x in r];t=rows[0]['target'];pt=rows[0]['target_prefix']
        sd=max(x['actual']for x in rows)-min(x['actual']for x in rows);pd=max(x['actual_prefix']for x in rows)-min(x['actual_prefix']for x in rows)
        spread.append(dict(index=i,slot_spread=sd,prefix_spread=pd,matched=sd<=tolerance(t,reference.abs_tol,reference.rel_tol) and pd<=tolerance(pt,reference.abs_tol,reference.rel_tol)))
    dose=all(x['matched_W_path_and_event_mask']for x in r) and all(x['matched']for x in spread)
    time=all(x['matched_observed_teacher_tick_path']for x in r)
    return dict(reference_sha=expected_reference_sha,arms=r,spreads=spread,matched_W_path_and_event_mask=dose,matched_observed_teacher_tick_path=time,qualified_W_and_observed_tick_path=dose and time,native_activation=False)
