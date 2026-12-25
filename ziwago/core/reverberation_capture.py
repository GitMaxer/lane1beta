"""Read-only per-physical-tick capture, not a runtime regulator."""
from dataclasses import dataclass
import math
import torch
from ..cortex.moe_cortex import ZoneEventFrame
from .reverberation_diagnostics import estimate_reverberation

@dataclass(frozen=True)
class ZoneCountSample:
    tick: int
    time_ms: float
    phase: str
    counts: tuple  # None means unexposed, never fabricated zero

class ZoneReverberationCapture:
    def __init__(self, *, n_zones, dt_ms=1.0, max_samples=8192, trajectory_id):
        if type(n_zones) is not int or n_zones<1 or type(max_samples) is not int or max_samples<1 or not math.isfinite(dt_ms) or dt_ms<=0 or not isinstance(trajectory_id,str) or not trajectory_id.strip():
            raise ValueError('invalid capture configuration')
        self.n_zones=n_zones;self.dt_ms=float(dt_ms);self.max_samples=max_samples;self.trajectory_id=trajectory_id
        self._samples=[];self._owner=None;self._width=None

    @property
    def samples(self):return tuple(self._samples)

    def record_native_step(self, core, output):
        """Call immediately after ONE integrated physical tick, before any rollback.

        Source-tag validation is observational, not cryptographic proof. No
        hooks, model mutations, active-learning changes, or extra ticks.
        """
        frames=getattr(output,'zone_event_frames',None)
        if not isinstance(frames,(tuple,list)) or len(frames)!=1 or not isinstance(frames[0],ZoneEventFrame):raise ValueError('requires exactly one ZoneEventFrame from physical native step')
        f=frames[0];ch=core.chemistry;tick=ch.tick;tm=float(ch.time_ms);phase=ch.phase
        owner=(core,ch)
        if self._owner is not None and (owner[0] is not self._owner[0] or owner[1] is not self._owner[1]):raise ValueError('capture owner changed')
        if type(tick) is not int or type(f.tick_id) is not int or tick!=f.tick_id or tick<0 or not math.isfinite(tm) or tm<0 or not isinstance(phase,str) or not phase:raise ValueError('frame/physical clock mismatch')
        cs=f.chemistry
        if cs is None or cs.tick_id!=tick or cs.phase!=phase:raise ValueError('requires same-tick integrated chemical provenance')
        if len(self._samples)>=self.max_samples:raise ValueError('capture capacity reached; start explicit new window')
        if self._samples and (tick<=self._samples[-1].tick or tm<=self._samples[-1].time_ms):raise ValueError('duplicate/nonmonotonic physical sample or rollback')
        s=f.spikes_by_zone
        if not isinstance(s,torch.Tensor) or s.layout!=torch.strided or s.is_complex() or s.ndim!=3 or s.shape[:2]!=(self.n_zones,1) or s.shape[2]<1:raise ValueError('requires fixed zones × single trajectory × population')
        if self._width is not None and s.shape[2]!=self._width:raise ValueError('population width changed')
        ids=f.active_zone_ids
        if not isinstance(ids,tuple) or not ids or any(type(i) is not int or i<0 or i>=self.n_zones for i in ids) or len(set(ids))!=len(ids):raise ValueError('invalid active zone exposure')
        if not bool(torch.isfinite(s).all()) or not bool(((s==0)|(s==1)).all()):raise ValueError('requires raw binary unweighted events')
        raw=s.detach().sum(dim=(1,2),dtype=torch.int64).cpu().tolist();active=set(ids)
        if any(raw[i]!=0 for i in range(self.n_zones) if i not in active):raise ValueError('inactive zone contains contradictory events')
        sample=ZoneCountSample(tick,tm,phase,tuple(raw[i] if i in active else None for i in range(self.n_zones)))
        self._samples.append(sample);self._owner=owner;self._width=s.shape[2]
        return sample

    def diagnose(self, zone, **kwargs):
        if type(zone) is not int or not 0<=zone<self.n_zones:raise ValueError('invalid zone')
        samples=self.samples
        base={'provenance':'integrated_zone_event_frame_observational','trajectory_id':self.trajectory_id,'zone':zone,'dt_ms':self.dt_ms,'num_samples':len(samples),'exposed_samples':sum(x.counts[zone] is not None for x in samples),'first_tick':samples[0].tick if samples else None,'last_tick':samples[-1].tick if samples else None}
        def no(reason):return {**base,'ready':False,'reason':reason,'result':None}
        if not samples:return no('insufficient_samples')
        if any(b.tick!=a.tick+1 or not math.isclose(b.time_ms-a.time_ms,self.dt_ms,rel_tol=0.,abs_tol=max(1e-9,self.dt_ms*1e-7)) for a,b in zip(samples,samples[1:])):return no('nonuniform_or_missing_physical_tick')
        if len({x.phase for x in samples})!=1:return no('mixed_physiology_phase')
        if base['exposed_samples']!=len(samples):return no('incomplete_exposure')
        result=estimate_reverberation([x.counts[zone] for x in samples],[x.tick for x in samples],dt_ms=self.dt_ms,**kwargs)
        return {**base,'phase':samples[0].phase,'ready':result.ready,'reason':result.reason,'result':result}
