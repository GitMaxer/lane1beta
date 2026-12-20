"""I-09: availability-aware cold SEM evaluation and isolated release interventions.
No host writes, no live graph mutation. First-level independent SEM only.
"""
from dataclasses import dataclass, replace
import math
import numpy as np
from .adaptive_runtime import AdaptiveMesh
from .functional_credit import cold_consolidate, choose

@dataclass(frozen=True)
class Exposure:
    opportunities: int
    qualified: int
    expressed: int
    silent: int

@dataclass(frozen=True)
class AvailabilityPolicy:
    min_opportunities: int = 6
    min_expressed: int = 4
    min_silent: int = 4
    min_expression: float = .6

    def __post_init__(self):
        if any(type(x) is not int or x<1 for x in (self.min_opportunities,self.min_expressed,self.min_silent)) or not math.isfinite(self.min_expression) or not 0<=self.min_expression<=1:
            raise ValueError('invalid availability policy')

    def classify(self, exposure):
        if exposure.opportunities<self.min_opportunities:return 'insufficient_exposure'
        if exposure.expressed<self.min_expressed or exposure.expressed/exposure.opportunities<self.min_expression:return 'insufficient_expression'
        if exposure.silent<self.min_silent:return 'insufficient_contrast'
        return 'eligible'

class AvailabilityReplay(AdaptiveMesh):
    """Isolated frozen replay. Neutral-release interventions are diagnostics only.
    Opportunity: a distinct ordered pair is present in the selected TDR inputs.
    Qualification: at least one such pair meets the runtime q>=.18 gate.
    Expression: an actual emitted spike, not a surrogate membrane estimate.
    """
    @classmethod
    def from_scout(cls,scout):
        slots=[c.slot for c in scout.banks[0]['contacts'][0].values()]
        fresh,mapping=cold_consolidate(scout,slots)
        if any(k!=v for k,v in mapping.items()):raise ValueError('contiguous scout slots required')
        c=fresh._streams[0]
        obj=cls(fresh.cfg,c.edges,adaptive=fresh.adaptive,stream_ids=fresh.stream_ids,pairs=c.pairs,population_zones=c.population_zones,start_tick=fresh.start_tick)
        obj.banks=fresh.banks;obj.imported_memory=True
        return obj

    def step(self,*args,**kwargs):
        raise RuntimeError('use observe() for diagnostic replay')

    def _level(self,bank,level,inputs,tick,act,zones,learn):
        if level!=0 or learn:raise ValueError('independent frozen SEM only')
        act=self._sem_act
        a=self.adaptive;win=a.window1
        current=set(self._select(tuple(inputs),tick));release_now=np.power(act.release,a.sem_release_power)
        previous={}
        for old,src,release in bank['traces'][0]:
            if 0<tick-old<=win:
                previous.setdefault(src,[]).append((old,release))
        for (src,dst),c in bank['contacts'][0].items():
            if a.tdr and dst in current and src in previous:
                self._opportunity[c.slot]=True
                q=max(r*float(release_now[zones[dst]])*math.exp(-(tick-old)/(2*win)) for old,r in previous[src])
                self._qualified[c.slot]=q>=.18
        return super()._level(bank,level,inputs,tick,act,zones,False)

    def observe(self,spikes,act,*,base_neutral=False,sem_neutral=False):
        """Run one diagnostic tick, preserving host threshold/inhibition/coincidence.
        Release is replaced by one only in explicitly chosen virtual branch.
        Telemetry is ephemeral, not part of the persisted graph or snapshot.
        """
        if self.adaptive.hierarchy or self.adaptive.grow or len(self.banks)!=1 or self._streams[0].recurrent:raise ValueError('frozen independent single-stream replay required')
        # Validate original host chemistry even when the intervention masks release.
        r=np.asarray(act.release)
        if r.shape!=(self.cfg.zones,) or not np.all(np.isfinite(r)) or np.any((r<0)|(r>1)):raise ValueError('invalid release')
        neutral=replace(act,release=np.ones(self.cfg.zones))
        self._sem_act=neutral if sem_neutral else act
        self._opportunity=np.zeros(self.cfg.populations,dtype=bool);self._qualified=self._opportunity.copy()
        try:
            f=super().step(spikes,neutral if base_neutral else act,stream_ids=self.stream_ids,learn=False)
            return f.activity[0].copy(),self._opportunity.copy(),self._qualified.copy()
        finally:
            del self._sem_act,self._opportunity,self._qualified


def exposure_by_slot(rows,opportunity,qualified,records,slots,*,last=False):
    """Window counts; only frames before the committed prediction boundary.
    A spontaneous/residual spike without a matched opportunity does not certify
    expression. No target is read by this diagnostic.
    """
    f,o,q=map(np.asarray,(rows,opportunity,qualified))
    if f.ndim!=2 or o.shape!=f.shape or q.shape!=f.shape:raise ValueError('invalid exposure arrays')
    if not all(np.all((x==0)|(x==1)) for x in (f,o,q)):raise ValueError('nonbinary exposure arrays')
    f,o,q=(x.astype(bool,copy=False) for x in (f,o,q))
    if np.any(q & ~o):raise ValueError('qualification without opportunity')
    out={}
    for s in slots:
        if type(s) is not int or not 0<=s<f.shape[1]:raise ValueError('invalid slot')
        counts=[0,0,0,0]
        for record in records:
            a,b=record['begin'],record['prefix_end']
            if not 0<=a<b<=len(f):raise ValueError('invalid prefix')
            if last:a=b-1
            opp=bool(o[a:b,s].any());qual=bool(q[a:b,s].any());fire=bool(f[a:b,s].any())
            counts[0]+=opp;counts[1]+=qual;counts[2]+=bool((o[a:b,s]&f[a:b,s]).any());counts[3]+=not fire
        out[s]=Exposure(*counts)
    return out


def qualified_choose(fit,validation,base_width,candidates,budget,classes,fit_exposure,validation_exposure,*,policy=AvailabilityPolicy(),**kwargs):
    """Defer under-exposed or under-expressed candidates, don't erase them.
    FEC still evaluates full, chronologically split receipts, not an easier subset.
    Returns a cold selection proposal; caller retains deferred trial graphs.
    """
    fit,validation=tuple(fit),tuple(validation);candidates=tuple(candidates)
    if not fit or not validation or any(type(s) is not int or not base_width<=s<fit[0].frames.shape[1] for s in candidates):raise ValueError('invalid candidate domain')
    if len(set(candidates))!=len(candidates) or set(fit_exposure)!=set(candidates) or set(validation_exposure)!=set(candidates):raise ValueError('exposure/candidate mismatch')
    status={}
    for s in candidates:
        for group,e in ((fit,fit_exposure[s]),(validation,validation_exposure[s])):
            if not isinstance(e,Exposure) or any(type(x) is not int or not 0<=x<=len(group) for x in (e.opportunities,e.qualified,e.expressed,e.silent)) or e.qualified>e.opportunities or e.expressed>e.opportunities or e.expressed+e.silent>len(group):raise ValueError('invalid exposure counts')
        a,b=policy.classify(fit_exposure[s]),policy.classify(validation_exposure[s])
        status[s]={'fit':a,'validation':b,'decision':'deferred' if a!='eligible' or b!='eligible' else 'eligible'}
    eligible=[s for s in candidates if status[s]['decision']=='eligible']
    result=choose(fit,validation,base_width,eligible,budget,classes,**kwargs)
    compared={r['slot'] for step in result['history'] for r in step['candidates']}
    for s in eligible:
        status[s]['decision']='selected' if s in result['selected'] else 'tested_not_selected' if s in compared else 'eligible_not_tested'
    result['availability']=status
    result['deferred']=[s for s in candidates if status[s]['decision']=='deferred']
    return result
