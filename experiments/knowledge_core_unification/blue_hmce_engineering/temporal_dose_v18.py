"""Prospective CPU-FP32 per-slot dose matcher (component, never writes native W).

The native observer, owner/source/teacher and physical-tick provenance are
external prerequisites. A reference is independently verified stock TRAIN
calibration, not inferred from held answers. The schedule never carries
unused dose forward. No native owner, hook, activation, or training here.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib, math
import torch

PHASES = ('ONSET', 'CONTINUE', 'STOP')
ABS_TOL = 2e-6
REL_TOL = 1e-5

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def valid_digest(x):
    return type(x) is str and len(x) == 64 and all(c in '0123456789abcdef' for c in x)

def tolerance(target, abs_tol=ABS_TOL, rel_tol=REL_TOL):
    return max(abs_tol, rel_tol * target)

def tensha(t):
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()

@dataclass(frozen=True)
class Slot:
    index: int
    source_sha: str
    lesson: str
    position: int
    phase: str
    teacher_sha: str
    def __post_init__(self):
        require(type(self.index) is int and self.index >= 0 and valid_digest(self.source_sha)
                and type(self.lesson) is str and bool(self.lesson) and type(self.position) is int
                and self.position >= 0 and self.phase in PHASES and valid_digest(self.teacher_sha),
                'exact ordered teacher slot')

@dataclass(frozen=True)
class Reference:
    slot: Slot
    stock_actual: float
    eventful: bool
    audit_sha: str
    def __post_init__(self):
        require(type(self.slot) is Slot and type(self.eventful) is bool and valid_digest(self.audit_sha)
                and type(self.stock_actual) in (float, int) and not isinstance(self.stock_actual, bool)
                and math.isfinite(self.stock_actual) and self.stock_actual >= 0
                and (self.eventful or self.stock_actual == 0), 'verified external stock dose record')

@dataclass(frozen=True)
class Actual:
    slot: Slot
    eventful: bool
    applied: float
    tick_start: int
    tick_end: int
    w_before: str
    w_after: str
    writer_count: int
    receipt_sha: str
    def __post_init__(self):
        require(type(self.slot) is Slot and type(self.eventful) is bool and type(self.applied) in (float,int)
                and not isinstance(self.applied,bool) and math.isfinite(self.applied) and self.applied >= 0
                and type(self.tick_start) is int and type(self.tick_end) is int
                and 0 <= self.tick_start < self.tick_end and type(self.writer_count) is int
                and self.writer_count == int(self.eventful) and all(valid_digest(s) for s in
                (self.w_before, self.w_after, self.receipt_sha)), 'actual slot witness')
        require(self.eventful or (self.applied == 0 and self.w_before == self.w_after),
                'eventless slot cannot write W')

class TemporalDoseLedger:
    def __init__(self, reference, fraction=.65, abs_tol=ABS_TOL, rel_tol=REL_TOL):
        self.reference=tuple(reference)
        require(self.reference and all(type(r) is Reference and r.slot.index==i
                for i,r in enumerate(self.reference)), 'complete ordered calibration schedule')
        require(len({(r.slot.lesson,r.slot.position) for r in self.reference})==len(self.reference), 'duplicate slot')
        require(type(fraction) in (float,int) and math.isfinite(fraction) and 0 < fraction <= 1,
                'bounded fixed reference fraction')
        require(type(abs_tol) is float and type(rel_tol) is float and
                0 < abs_tol <= ABS_TOL and 0 < rel_tol <= REL_TOL, 'tolerance cannot be widened')
        self.fraction=float(fraction); self.abs_tol=abs_tol; self.rel_tol=rel_tol
        self._actual=[]; self._targets={p:[] for p in PHASES}; self._seen={p:[] for p in PHASES};self._passed=[]
    def offer(self, slot):
        i=len(self._actual)
        require(i<len(self.reference) and slot==self.reference[i].slot, 'exact next calibration slot')
        return self.fraction*self.reference[i].stock_actual # deliberately never uses previous actual
    def settle(self, row):
        require(type(row) is Actual, 'actual receipt required')
        target=self.offer(row.slot); p=row.slot.phase
        if self._actual:
            prev=self._actual[-1]
            require(row.w_before==prev.w_after and row.tick_start>=prev.tick_end, 'ordered native W/tick chain')
        # Never overspend the fixed per-slot target, including tiny slots.
        require(row.applied<=target, 'per-slot actual dose overspend')
        self._targets[p].append(target); self._seen[p].append(float(row.applied))
        t=math.fsum(self._targets[p]); a=math.fsum(self._seen[p]); underfill=target-row.applied
        # A nonzero target cannot qualify an unavailable event or an actually zero update.
        pass_slot=(underfill<=tolerance(target,self.abs_tol,self.rel_tol) and
                   (target==0 or (row.eventful and row.applied>0)))
        pass_prefix=t-a<=tolerance(t,self.abs_tol,self.rel_tol)
        result=dict(index=row.slot.index,phase=p,target=target,applied=row.applied,underfill=underfill,
                    target_prefix=t,actual_prefix=a,prefix_underfill=t-a,eventful=row.eventful,
                    reference_eventful=self.reference[row.slot.index].eventful,
                    event_mask_match=row.eventful==self.reference[row.slot.index].eventful,
                    slot_qualified=pass_slot,prefix_qualified=pass_prefix)
        self._actual.append(row); self._passed.append(result)
        return dict(result)
    def summary(self):
        complete=len(self._actual)==len(self.reference)
        return dict(complete=complete,qualified=complete and all(x['slot_qualified'] and x['prefix_qualified'] for x in self._passed),
                    event_mask_match=complete and all(x['event_mask_match'] for x in self._passed),
                    actual_by_phase={p:math.fsum(v) for p,v in self._seen.items()},
                    target_by_phase={p:math.fsum(v) for p,v in self._targets.items()},
                    slots=[dict(x) for x in self._passed], native_activation=False)

def _validate(w,read,err,gain):
    require(all(type(t) is torch.Tensor and t.device.type=='cpu' and t.dtype==torch.float32
                and torch.isfinite(t).all().item() for t in (w,read,err)), 'finite CPU FP32 only')
    require(w.ndim==2 and w.numel()>0 and read.shape==(w.shape[0],) and err.shape==(w.shape[1],)
            and type(gain) in (float,int) and math.isfinite(gain) and gain>=0, 'exact SGD rank-one shape and gain')

@torch.no_grad()
def _measure(w,read,err,gain,scale,certificate=False):
    # Exact native tile size and multiply-then-add order; 2-norm accumulated in
    # the native FP32 reduction, not ideal float64 outer norm or inferred dose.
    y=read if scale==1. else read*scale
    rows=max(1,(4<<20)//(w.element_size()*w.size(1)))
    norms=[]; oldsha=hashlib.sha256();newsha=hashlib.sha256();dsha=hashlib.sha256()
    for i in range(0,len(w),rows):
        old=w[i:i+rows].detach(); new=old.clone().add_(torch.outer(y[i:i+len(old)],err),alpha=gain)
        require(torch.isfinite(new).all().item(), 'nonfinite rounded write proposal')
        norms.append((old-new).norm())
        if certificate:
            oldsha.update(old.contiguous().numpy().tobytes());newsha.update(new.contiguous().numpy().tobytes())
            dsha.update((new-old).contiguous().numpy().tobytes())
    norm=float(torch.stack(norms).norm())
    require(math.isfinite(norm), 'nonfinite represented norm')
    return (norm,dict(before=oldsha.hexdigest(),expected_after=newsha.hexdigest(),rounded_delta_sha=dsha.hexdigest(),
                      rounded_norm=norm,write_read_sha=tensha(y),error_sha=tensha(err))) if certificate else norm

@torch.no_grad()
def match_slot(w,read,error,gain,target,*,max_evaluations=12,abs_tol=ABS_TOL,rel_tol=REL_TOL):
    """Return a conservative scalar and exact candidate hash; do not mutate W.

    Search starts from ideal norm only as a proposal; all eligibility uses
    represented FP32 dose. For finite SGD with nonnegative scale the magnitude
    of each rounded coordinate is monotone. Returned witness is checked even
    if platform reduction/search behaves unexpectedly. No amplification.
    """
    _validate(w,read,error,gain)
    require(type(target) in (float,int) and not isinstance(target,bool) and math.isfinite(target) and target>=0
            and type(max_evaluations) is int and 2<=max_evaluations<=32
            and type(abs_tol) is float and type(rel_tol) is float and 0<abs_tol<=ABS_TOL and 0<rel_tol<=REL_TOL,
            'fixed bounded scale search and tolerances')
    target=float(target); tol=tolerance(target,abs_tol,rel_tol)
    lo=0.; best=0.; hi=1.; evaluations=0; observed=[]
    def probe(s):
        nonlocal evaluations
        d=_measure(w,read,error,gain,s);evaluations+=1;observed.append((s,d));return d
    # Ideal scalar proposal (saves full native-size scans near the root).
    ideal=float(read.double().norm()*error.double().norm())*gain
    if target>0 and ideal>0:
        trial=min(1.,target/ideal)
        while evaluations<max_evaluations and hi>lo:
            d=probe(trial)
            if d<=target:
                lo=trial;best=d
                if target-d<=tol and d>0:break
                if lo==1.:break
            else:hi=trial
            # Secant-like proportional correction near exact root; otherwise bisection.
            est=trial*(target/d) if d>0 else (lo+hi)/2
            if not (lo < est < hi):est=(lo+hi)/2
            # A tiny conservative correction often avoids many FP32 plateau probes.
            if d>target and lo==0. and trial>0:est=min(est,trial*(1.-1e-6))
            trial=est if lo<est<hi else (lo+hi)/2
            if not (lo<trial<hi):break
    actual,cert=_measure(w,read,error,gain,lo,certificate=True)
    require(actual<=target and (lo==0. or actual==best), 'conservative exact final certificate')
    qualified=target-actual<=tol and (target==0. or actual>0.)
    return dict(scale=lo,target=target,actual=actual,underfill=target-actual,qualified=qualified,
                evaluations=evaluations,observations=observed,certificate=cert,native_activation=False)
