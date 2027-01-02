"""Experimental single-Window wave seam; opt-in, read-only, no ASAP or decoder change.

The original Integrated.present owns all physics. A tick observer runs only
after its real tick returns, while the same NKB Window is still live.
Immutable byte receipts are diagnostic; the original frames enter MESH.
"""
from __future__ import annotations
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from hashlib import sha256
import math
import numpy as np
import torch

from ziwago.memory.native_knowledge_port import _WINDOW, Lane
from ziwago.memory.native_knowledge_core import digest
from ziwago.organism.evaluation_ownership import require_evaluation_access

MODES=('observe','relative','permuted_amplitude','reverse_order','unread_first','repeat_prefix','balanced_relative','balanced_permuted')
MAX_TICKS=16

@dataclass(frozen=True)
class Bits:
    dtype:str
    shape:tuple
    data:bytes
    def __post_init__(self):
        if (type(self.dtype) is not str or not self.dtype or type(self.shape) is not tuple
                or any(type(n) is not int or n<0 for n in self.shape) or type(self.data) is not bytes):
            raise ValueError('immutable typed tensor bytes required')
    @property
    def sha(self):
        return sha256(repr((self.dtype,self.shape)).encode()+self.data).hexdigest()

def bits(t):
    if t is None:return None
    if isinstance(t,torch.Tensor):
        if t.layout!=torch.strided or t.is_quantized or t.is_complex():raise ValueError('unsupported tensor')
        x=t.detach().cpu().contiguous()
        if x.is_floating_point() and not bool(torch.isfinite(x).all()):raise ValueError('nonfinite tensor')
        return Bits(str(x.dtype),tuple(x.shape),x.reshape(-1).view(torch.uint8).numpy().tobytes())
    a=np.asarray(t)
    if a.dtype.kind not in 'fbiu' or not np.isfinite(a).all():raise ValueError('invalid array')
    return Bits(a.dtype.str,tuple(a.shape),np.ascontiguousarray(a).tobytes())

@dataclass(frozen=True)
class Resonance:
    record:str
    zone:int
    fields:tuple
    relations:tuple
    score:float
    weight:float
    def __post_init__(self):
        if (type(self.record) is not str or not self.record or type(self.zone) is not int or self.zone<0
                or type(self.fields) is not tuple or type(self.relations) is not tuple
                or not all(math.isfinite(v) for v in (*self.fields,*self.relations,self.score,self.weight))):
            raise ValueError('bad resonance')

@dataclass(frozen=True)
class Delivery:
    tick:int
    zone:int
    record:str
    kind:str
    tile:int
    source:str
    geometry:Bits
    original_weight:float
    applied_weight:float
    raw_norm:float
    base:Bits
    afferent:Bits
    actual_delta:Bits
    base_norm:float
    requested_dose:float
    measured_delta_norm:float
    current_energy:float
    def __post_init__(self):
        if (not all(type(v) is str and v for v in (self.source,self.record,self.kind))
                or any(type(v) is not int for v in (self.tick,self.zone,self.tile))
                or self.tick<1 or self.zone<0 or self.tile<0
                or not all(isinstance(v,Bits) for v in (self.geometry,self.base,self.afferent,self.actual_delta))
                or not all(math.isfinite(v) for v in (self.original_weight,self.applied_weight,self.raw_norm,
                    self.base_norm,self.requested_dose,self.measured_delta_norm,self.current_energy))
                or not 0<=self.applied_weight<=self.original_weight+1e-8 or not 0<=self.original_weight<=1
                or not 0<=self.current_energy<=1 or min(self.raw_norm,self.base_norm,self.requested_dose,self.measured_delta_norm)<0):
            raise ValueError('invalid physical delivery')

@dataclass(frozen=True)
class PhysicalFrame:
    tick:int
    active:tuple
    spikes:Bits
    mesh:Bits|None
    final_source:Bits|None
    proposals:Bits|None
    zone_weights:Bits
    actual_afferents:Bits|None
    chemistry:Bits|None
    def __post_init__(self):
        if (type(self.tick) is not int or self.tick<1 or type(self.active) is not tuple
                or len(set(self.active))!=len(self.active) or any(type(z) is not int or z<0 for z in self.active)
                or not all(isinstance(v,Bits) for v in (self.spikes,self.zone_weights))
                or any(v is not None and not isinstance(v,Bits) for v in (self.mesh,self.final_source,self.proposals,self.actual_afferents,self.chemistry))):
            raise ValueError('invalid immutable frame')
    @property
    def missing_mesh_tag(self):return self.final_source is None

def physical_frame(f):
    if type(f.tick_id) is not int or f.tick_id<1:raise ValueError('invalid physical tick')
    c=getattr(f,'chemistry',None)
    if c is not None and c.tick_id!=f.tick_id:raise ValueError('chemistry clock mismatch')
    return PhysicalFrame(f.tick_id,tuple(map(int,f.active_zone_ids)),bits(f.spikes_by_zone),
         bits(getattr(f,'mesh_activity',None)),bits(getattr(f,'mesh_final_source',None)),
         bits(getattr(f,'mesh_winner_zones',None)),bits(f.zone_weights),
         bits(getattr(f,'zone_afferents',None)),bits(c.zone_state if c is not None else None))

@dataclass(frozen=True)
class PrefixReceipt:
    owner:int
    position:int
    start:int
    boundary:int
    source:str
    bank:str
    revision:int
    ca3:str
    resonances:tuple[Resonance,...]
    frames:tuple[PhysicalFrame,...]
    deliveries:tuple[Delivery,...]
    def __post_init__(self):
        if not (all(type(v) is int for v in (self.owner,self.position,self.start,self.boundary,self.revision))
                and self.owner>0 and all(type(v) is str and v for v in (self.source,self.bank,self.ca3))
                and self.position>=0 and self.start>=0 and self.revision>=0 and self.start<self.boundary<=self.start+MAX_TICKS
                and all(type(v) is tuple for v in (self.resonances,self.frames,self.deliveries))
                and all(isinstance(v,Resonance) for v in self.resonances)
                and all(isinstance(v,PhysicalFrame) for v in self.frames)
                and all(isinstance(v,Delivery) for v in self.deliveries)):
            raise ValueError('invalid prefix identity')
        if tuple(f.tick for f in self.frames)!=tuple(range(self.start+1,self.boundary+1)):
            raise ValueError('noncontinuous prefix')
        order=[(d.tick,d.zone) for d in self.deliveries]
        if (order!=sorted(order,key=lambda p:p[0]) or len(set(order))!=len(order)
                or any(d.source!=self.source or not self.start<d.tick<=self.boundary
                       or d.zone not in self.frames[d.tick-self.start-1].active for d in self.deliveries)):
            raise ValueError('invalid delivery provenance')
    @property
    def payload_bytes(self):
        n=0
        for f in self.frames:
            n+=sum(len(v.data) for v in (f.spikes,f.mesh,f.final_source,f.proposals,f.zone_weights,f.actual_afferents,f.chemistry) if v is not None)
        for d in self.deliveries:
            n+=sum(len(v.data) for v in (d.geometry,d.base,d.afferent,d.actual_delta))
        return n

@contextmanager
def local_method(obj,name,fn):
    d=vars(obj); exists=name in d; prev=d.get(name)
    setattr(obj,name,fn)
    try:yield
    finally:
        if exists:setattr(obj,name,prev)
        else:delattr(obj,name)

def lane_key(z,l):
    return int(z),l.record,l.kind,l.index,digest(l.values)

def relative_inventory(inventory,mode):
    """Preserve raw lane norm ratios as attenuations under existing gain cap.

    A hypothesis, not a normative HKB scaling choice. No extra lane copy in
    durable memory. Each zone's reference norm is the largest original lane.
    The sham permutes scales, not payload identity; actual dose equality must
    be measured, not inferred from equal scale multisets.
    """
    if mode=='observe':return inventory
    if mode=='reverse_order':return {z:tuple(reversed(ls)) for z,ls in inventory.items()}
    if mode not in ('relative','permuted_amplitude'):raise ValueError('mode')
    out={}
    for z,ls in inventory.items():
        if not ls:out[z]=ls;continue
        norms=np.asarray([np.linalg.norm(l.values.astype(np.float64)) for l in ls])
        if not np.isfinite(norms).all() or norms.max()<=0:raise ValueError('invalid lane norm')
        scale=norms/norms.max()
        if mode=='permuted_amplitude':scale=np.roll(scale,1)
        out[z]=tuple(Lane(l.record,l.kind,l.index,l.values,float(l.weight*s)) for l,s in zip(ls,scale))
    return out

def balanced_inventory(inventory,prefix,limit,mode):
    """Match prospectively scheduled scalar weight budget, not achieved dose.

    Both arms attenuate within the original cap. On the finite remaining slot
    schedule, one retains relative raw-norm * relevance, the other permutes
    the exact same effective weights. Repeated slots are permuted only where
    multiplicity is equal, so scheduled sum stays invariant. Actual energy,
    basal norms and sparse route may still diverge; measure those receipts.
    """
    if mode not in ('balanced_relative','balanced_permuted'):raise ValueError('mode')
    elapsed=prefix.boundary-prefix.start
    if not elapsed<limit<=MAX_TICKS:raise ValueError('remaining budget')
    out={}
    for z,ls in inventory.items():
        if not ls:out[z]=ls;continue
        n=len(ls)
        ids=[(k+5*prefix.position+3*z)%n for k in range(elapsed,limit)]
        unique=tuple(dict.fromkeys(ids));weights=np.array([ls[i].weight for i in unique],dtype=float)
        norm=np.array([np.linalg.norm(ls[i].values.astype(np.float64)) for i in unique])
        prod=weights*norm
        if not np.isfinite(prod).all() or prod.max()<=0 or weights.min()<=0:
            out[z]=ls;continue
        gain=prod/prod.max()*weights.min()
        if mode=='balanced_permuted':
            counts={i:ids.count(i) for i in unique}
            for c in set(counts.values()):
                slots=[j for j,i in enumerate(unique) if counts[i]==c]
                gain[slots]=np.roll(gain[slots],1)
        updated=list(ls)
        for i,g in zip(unique,gain,strict=True):
            l=ls[i];updated[i]=Lane(l.record,l.kind,l.index,l.values,float(g))
        out[z]=tuple(updated)
    return out

def ordered_remaining(inventory,prefix,mode):
    """Deterministic local continuation. Never creates a new route or lane.
    
    Only the real previous positive deliveries enter the unread set. The
    physical clock is not reset; skipped zones/ticks remain actual refusals.
    """
    if mode not in ('unread_first','repeat_prefix'):raise ValueError('mode')
    seen={(d.zone,d.record,d.kind,d.tile,d.geometry.data) for d in prefix.deliveries if d.requested_dose>0}
    out={}
    elapsed=prefix.boundary-prefix.start
    for z,ls in inventory.items():
        if not ls:out[z]=ls;continue
        n=len(ls)
        offset=(elapsed+5*prefix.position+3*z)%n
        next_order=ls[offset:]+ls[:offset]
        def visited(l):return (z,l.record,l.kind,l.index,bits(l.values).data) in seen
        if mode=='repeat_prefix':
            shift=elapsed%n
            out[z]=ls[-shift:]+ls[:-shift] if shift else ls
        else:
            # Stable order within new and old sublists; no priority by answer.
            if not any(visited(l) for l in next_order):out[z]=ls;continue
            ordered=tuple(l for l in next_order if not visited(l))+tuple(l for l in next_order if visited(l))
            out[z]=ordered[-offset:]+ordered[:-offset] if offset else ordered
    return out

@contextmanager
def observe_window(owner,mode,records,*,boundary=4,limit=8,protocol=None):
    """Scope one owner; experimental fixed budget (not adaptive stop).
    
    Call only around free evaluation. The boundary changes remaining lane
    weights/order only in the experimental arms. Integrated.present is not
    replaced or re-entered, no early Window.finish or decode. The hook
    never touches HKB, CA3, learning or output logits.
    """
    if mode not in MODES or type(boundary) is not int or type(limit) is not int or not 1<=boundary<limit<=MAX_TICKS:
        raise ValueError('invalid fixed window')
    original=owner._present_language_window
    def present(x,*,concepts,cortical_learning,hippocampal_learning,dwell_value_signal,min_dwell,extra_windows):
        require_evaluation_access(owner)
        life=owner._require_life()
        if (owner.learning_enabled or owner._evaluation_depth<=0 or cortical_learning is not False
                or (hippocampal_learning is not False and hippocampal_learning is not None) or extra_windows!=0
                or not life.cfg.language_full_window or int(life.cfg.ticks_per_token)!=limit):
            raise RuntimeError('requires exclusive read-only full fixed single-window evaluation')
        win=_WINDOW.get()
        if win is None or win.session.owner is not owner or win.session.mode!='CB':
            raise RuntimeError('requires own CB knowledge Window')
        s=win.session; initial_windows=len(s.windows); bank=s.core.fingerprint(); rev=s.core.revision
        source=s.source.fingerprint
        if s.ambiguous or bank!=s.core_before or rev!=s.core_revision:raise RuntimeError('stale Window')
        inv=win.by_zone
        # A caller-scoped experimental protocol may validate the existing
        # Window and produce typed metadata. It must not alter native readout,
        # routing, source, plan, learning, ticks or decoder.
        admission=None if protocol is None else protocol.admit(owner,win)
        weight={lane_key(z,l):float(l.weight) for z,ls in inv.items() for l in ls}
        if sum(map(len,inv.values()))!=len(weight):raise RuntimeError('ambiguous lane identity')
        resonances=(tuple(Resonance(r['record'],int(r['zone']),tuple(r['fields']),tuple(r['relations']),float(r['score']),float(r['weight'])) for r in win.readout)
                    if protocol is None else protocol.resonance_rows(admission,win))
        deliveries=[]; captured=[]; live_frames=[]; prefixes=[]; token_events=[]
        raw_afferent=win.afferent; raw_tick=life.tick
        def unchanged():
            if (_WINDOW.get() is not win or s.owner is not owner or s.source.fingerprint!=source
                    or s.core.revision!=rev or s.core.fingerprint()!=bank or len(s.windows)!=initial_windows
                    or s.ambiguous):
                raise RuntimeError('foreign or changed owner/source/HKB/window')
            if protocol is not None:protocol.guard(admission,owner,win)
        def afferent(z,x,tick):
            group=win.by_zone.get(z,())
            if not group:return raw_afferent(z,x,tick)
            l=group[(tick-win.start-1+5*win.position+3*z)%len(group)]
            n=len(win.delivered)
            a=bits(x);y=raw_afferent(z,x,tick)
            if len(win.delivered)!=n+1:raise RuntimeError('native port receipt absent')
            d=win.delivered[-1]
            if ((int(tick),int(z),l.record,l.kind,l.index,digest(l.values)) !=
                    (d['tick'],d['zone'],d['record'],d['kind'],d['tile'],d['geometry'])):
                raise RuntimeError('actual native delivery identity drift')
            delta=y.detach().double()-x.detach().double()
            deliveries.append(Delivery(int(tick),int(z),l.record,l.kind,l.index,source,bits(l.values),
                weight[lane_key(z,l)],float(l.weight),float(np.linalg.norm(l.values.astype(np.float64))),
                a,bits(y),bits(delta),float(d['base_norm']),float(d['dose']),float(delta.norm()),
                float(d['energy'])))
            return y
        def tick(core,tick_input,*args,**kwargs):
            if core is not owner:raise RuntimeError('foreign physical tick')
            unchanged()
            if len(captured)>=limit:raise RuntimeError('physical budget overflow')
            out=raw_tick(core,tick_input,*args,**kwargs)
            if protocol is not None:unchanged()
            fs=tuple(out.zone_event_frames)
            if len(fs)!=1 or fs[0].tick_id!=win.start+len(captured)+1:
                raise RuntimeError('missing or noncontinuous physical frame')
            captured.append(physical_frame(fs[0]));live_frames.append(fs[0])
            token_events.append(bool(kwargs.get('token_event',False)))
            if len(captured)==boundary:
                unchanged()
                prefixes.append(PrefixReceipt(id(owner),win.position,win.start,fs[0].tick_id,source,bank,rev,win.ca3,
                    resonances,tuple(captured),tuple(deliveries)))
                # The only optional intervention: modify future lane schedule,
                # not the first wave or present/tick count. Retain native routing.
                if protocol is not None:
                    win.by_zone=protocol.schedule(admission,inv,prefixes[-1],mode,limit)
                    unchanged()
                elif mode in ('unread_first','repeat_prefix'):
                    win.by_zone=ordered_remaining(inv,prefixes[-1],mode)
                elif mode in ('balanced_relative','balanced_permuted'):
                    win.by_zone=balanced_inventory(inv,prefixes[-1],limit,mode)
                else:win.by_zone=relative_inventory(inv,mode)
            return out
        try:
            with ExitStack() as stack:
                stack.enter_context(local_method(win,'afferent',afferent))
                stack.enter_context(local_method(life,'tick',tick))
                out=original(x,concepts=concepts,cortical_learning=cortical_learning,
                    hippocampal_learning=hippocampal_learning,dwell_value_signal=dwell_value_signal,
                    min_dwell=min_dwell,extra_windows=extra_windows)
            unchanged()
            if len(captured)!=limit or len(prefixes)!=1 or token_events!=[True]+[False]*(limit-1):
                raise RuntimeError('fixed physical window/onset mismatch')
            frames=tuple(out.zone_event_frames)
            if len(frames)!=limit or any(a is not b for a,b in zip(frames,live_frames,strict=True)):
                raise RuntimeError('native ordered frame objects not preserved')
            if tuple(map(physical_frame,frames))!=tuple(captured):raise RuntimeError('earlier frame mutated')
            final=PrefixReceipt(id(owner),win.position,win.start,frames[-1].tick_id,source,bank,rev,win.ca3,
                resonances,tuple(captured),tuple(deliveries))
            if final.frames[:boundary]!=prefixes[0].frames or final.deliveries[:len(prefixes[0].deliveries)]!=prefixes[0].deliveries:
                raise RuntimeError('first wave overwritten')
            if protocol is not None:protocol.record(admission,prefixes[0],final,tuple(token_events),initial_windows)
            records.append((prefixes[0],final,token_events,initial_windows))
            return out
        finally:win.by_zone=inv
    with local_method(owner,'_present_language_window',present):yield
