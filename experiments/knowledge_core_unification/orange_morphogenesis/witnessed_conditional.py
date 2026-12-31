"""M47 explicit observed action identity witness is separate from sensor
geometry. A source-registry receipt binds real recorded event, raw sample
receipt, and declared action alias. Geometry fit still accepts only raw Pair;
independent lexical observations validate its candidate conditional effect.
Similar physical effects may represent distinct externally witnessed types;
this is not autonomous semantic identity or new geometric rank. Source truth
remains external; trusted registry pin is supplied by caller.
"""
from dataclasses import dataclass,field,replace
import numpy as np
from .intervention_geometry import _pin,_key,Observation
from .revision_intervention import Pair
from .conditional_chart import ConditionalOwner,ChartAlias,_issue,_mat,_loss

@dataclass(frozen=True)
class WitnessRegistry:
    source_pin:str
    records:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('witness-registry.v1',self.source_pin,self.records))
    def current(self):return self._seal==self.digest()


def issue_registry(source_pin,records):
    # Source pin must originate from independently verified observed archive.
    # This constructor does NOT authenticate labels; records are explicit
    # external declared observations, never action instructions.
    if type(source_pin)is not str or len(source_pin)!=64 or any(c not in '0123456789abcdef' for c in source_pin):raise ValueError('canonical source pin')
    records=tuple(records)
    if not records or len(records)>8192:raise ValueError('bounded witnessed registry')
    for r in records:
        if type(r)is not tuple or len(r)!=3 or type(r[0])is not str or not r[0] or type(r[1])is not str or len(r[1])!=64 or any(c not in '0123456789abcdef' for c in r[1]):raise ValueError('witness row')
        _key(r[2])
    if len({r[0] for r in records})!=len(records):raise ValueError('unique event witness')
    o=WitnessRegistry(source_pin,tuple(sorted(records)));object.__setattr__(o,'_seal',o.digest());return o


def acquire_witnessed(owner,registry,fr,cr,lf,lc,*,expected_owner,expected_registry):
    if type(owner)is not ConditionalOwner or not owner.current() or owner.digest()!=expected_owner or type(registry)is not WitnessRegistry or not registry.current() or registry.digest()!=expected_registry:raise ValueError('trusted current source witness')
    fr,cr,lf,lc=tuple(fr),tuple(cr),tuple(lf),tuple(lc);raw=fr+cr;lex=lf+lc
    if min(len(fr),len(cr))<4 or min(len(lf),len(lc))<3 or any(type(r)is not Pair for r in raw) or any(type(r)is not Observation for r in lex):raise ValueError('independent source witness groups')
    table={g:(p,k) for g,p,k in registry.records};rows=raw+lex;keys=set()
    for r in rows:
        v=table.get(r.group)
        if v is None or v[0]!=r.digest():raise ValueError('witness/sample mismatch')
        keys.add(v[1])
        if type(r)is Observation and r.key!=v[1]:raise ValueError('alias/witness mismatch')
    if len(keys)!=1:raise ValueError('conflicting observed types')
    key=next(iter(keys));owner._verify(expected_owner)
    if any(a.key==key for a in owner.aliases):raise ValueError('explicit source revision required')
    if len({r.group for r in rows})!=len(rows) or set(g for g,p in owner.inventory).intersection(r.group for r in rows):raise ValueError('source overlap')
    # Independently qualify single conditional geometry batch, with no class
    # identity in fit. Do not treat physical overlap as new geometric rank.
    chart_owner=ConditionalOwner(owner.width);chart_owner=chart_owner.acquire(fr,cr,expected_digest=chart_owner.digest())
    if not chart_owner.active_charts():return owner,'geometry_rejected',None
    chart=chart_owner.active_charts()[0];X,D=_mat(lf);Y,T=_mat(lc);fl,fc=_loss(chart.predict_unchecked(X),D);cl,cc=_loss(chart.predict_unchecked(Y),T)
    if max(fl,cl)>.85 or min(fc,cc)<.45:return owner,'lexical_cal_rejected',None
    novelty=min((_loss(c.predict_unchecked(Y),T)[0] for c in owner.active_charts()),default=float('inf'))-cl
    # Not anonymous numeric alias comparison: external event annotation
    # explicitly supplies type and source. Still require geometry and lexical
    # CAL error; witness permits typed overlap, which is reported separately.
    wi=tuple(sorted(_pin(('observed-action.v1',registry.source_pin,r.group,r.digest(),key)) for r in rows));alias=ChartAlias(key,chart.identity,tuple(sorted(set(tuple(r.digest() for r in lex)+wi))))
    inv=tuple(sorted(owner.inventory+tuple((r.group,r.digest()) for r in rows)));new=_issue(replace(owner,charts=owner.charts+(chart,),aliases=tuple(sorted(owner.aliases+(alias,),key=lambda a:a.key)),inventory=inv,epoch=owner.epoch+1))
    return new,'source_witnessed',bool(novelty>.05)
