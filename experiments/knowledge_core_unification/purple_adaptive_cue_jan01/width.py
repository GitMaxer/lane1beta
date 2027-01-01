"""Research-only source-neutral fixed/adaptive width admission.
Width selection uses address/mask geometry and declared sensor-noise policy,
not cue targets or source values. All codecs must exactly reproduce source.
"""
from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType
from time import perf_counter
from ..hkb.contract import require
from ..hkb.superposition import Slot
from ..hkb.budget_pages import _geometry,CAP
from ..hkb.compact_hybrid import CompactPage
from ..purple_compact_sole_jan01.carrier import CompactM,raw_cost,domain
from ..purple_compact_sole_jan01.gate import CompactGate,CompactIssued,combined_cost,verify
from ..purple_hkb_delta_issuance_jan01.directory import records
from ..purple_compact_walsh_jan01.walsh import Layout,PairCache,exact_gram
import numpy as np
@dataclass(frozen=True)
class WidthPolicy:
    mode:str
    uncertainty:float=.03
    def __post_init__(self):
        require(self.mode in ('256','512','adaptive')and type(self.uncertainty)is float and 0<=self.uncertainty<=.2,'width policy')

def plan(g,policy):
    inv=records(g.issued.root);groups=defaultdict(list)
    for k,(m,p)in inv.items():
        s=Slot(k,int(m,16),p);groups[domain(s,g.policy)].append(s)
    choices=[];attempts=0
    widths=(256,512)if policy.mode=='adaptive'else(int(policy.mode),)
    for d,slots in sorted(groups.items()):
        slots=tuple(sorted(slots,key=lambda x:x.key));n=len(slots);dp=[None]*(n+1);dp[0]=(0.,0,())
        for i in range(n):
            if dp[i]is None:continue
            base,bbytes,parts=dp[i]
            facets=0
            for j in range(i+1,n+1):
                facets+=slots[j-1].mask.bit_count()
                if 4*facets>max(widths):break
                for w in widths:
                    if 4*facets>w or (j-i>1 and 4*facets>w*.75):continue
                    for geo in ('hybrid','bound'):
                        key=tuple((s.key,s.mask)for s in slots[i:j]);cond=_geometry(key,g.policy.seed,w,geo);attempts+=1
                        if cond is None:continue
                        raw=raw_cost(slots[i:j],w,geo)
                        if bbytes+raw>g.policy.layout_budget:continue
                        # Predeclared uncertainty controls conservative
                        # conditioning penalty, not semantic score. Lower
                        # condition helps numeric stability under perturbation,
                        # but source admission remains exact.
                        cost=raw+policy.uncertainty*120.*facets*cond**2
                        value=(base+cost,bbytes+raw,parts+((slots[i:j],w,geo,cond),))
                        if dp[j]is None or value[:2]<dp[j][:2]:dp[j]=value
        require(dp[n]is not None,'no conditioned width layout')
        choices+=list(dp[n][2])
    require(sum(raw_cost(s,w,z)for s,w,z,_ in choices)<=g.policy.layout_budget,'fixed raw cap')
    return tuple(choices),attempts
def admit_width(g,policy):
    require(type(g)is CompactGate and g.issued.current(),'qualified sole issuance')
    old=g.issued;root=old.source_seal;epoch=old.epoch;source=g.owner.dumps();t=perf_counter()
    # No raw decoded M or retained second distributed representation. Source
    # acquisition uses declared actual records, verified exact candidate M.
    _geometry.cache_clear()
    try:
        parts,attempts=plan(g,policy);ptime=(perf_counter()-t)*1e3
        captured=tuple(CompactPage.capture(g.owner,s,w,g.policy.seed,z)for s,w,z,_ in parts);require(all(p is not None for p in captured),"unrecoverable candidate width");pages=tuple(sorted(captured,key=lambda p:min(s.key for s in p.slots)))
        require(all(p is not None for p in pages),'unrecoverable candidate width')
        m=CompactM.assemble(g.owner,g.policy,epoch,pages);pins,info=verify(m,old.root,old.count);cost=combined_cost(m,g.incidence,old.root)
        require(cost['combined']<=g.combined_budget and old.current() and source==g.owner.dumps(),'width transaction cap or stale')
        new=CompactIssued(g,m,epoch,old.root,old.count,m.generation,m.pages,root,MappingProxyType(info))
        oldpins=g._page_pins
        try:g._page_pins=pins;g.issued=new;require(new.current()and not old.current(),'width CAS')
        except Exception:g._page_pins=oldpins;g.issued=old;raise
        return dict(plan_ms=ptime,total_ms=(perf_counter()-t)*1e3,attempts=attempts,conditions=[x[3]for x in parts],max_condition=max(x[3]for x in parts),widths={str(w):sum(p.width==w for p in pages)for w in (256,512)},raw=sum(raw_cost(s,w,z)for s,w,z,_ in parts),cost=cost,old_generation=old.generation,generation=new.generation,epoch=epoch,source_seal=root,verified=info['verification_fact_reads'],cache_peak_entries=_geometry.cache_info().currsize)
    finally:_geometry.cache_clear()
