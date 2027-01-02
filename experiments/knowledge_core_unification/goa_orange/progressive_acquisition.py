"""Progressive bounded target acquisition with independent DEV and final CAL.

Source-only acquisition order fixed up-front. Each stage adds only newly
requested target observations. DEV decides continue/stop, never final CAL.
At cap failure explicitly refuse. No replacement for missing target values,
no retries after a target association failure, no factual execution.
"""
from __future__ import annotations
from dataclasses import dataclass,field,replace
from time import perf_counter
import numpy as np
from .anchor_acquisition import AnchorInventory,acquire_indices,_rows,_source_components
from .cross_space import Atlas,RegionSpec,extract,_region
from .cross_space_ranked import align_ranked
from ..hkb.contract import Query

@dataclass(frozen=True)
class StageDecision:
    budget:int
    new_target_reads:int
    development_status:str
    development_qualified:bool
    fit_ms:float
    validation_overlap_max:float|None
    validation_coverage:float|None
    baseline_gain:float|None

@dataclass(frozen=True)
class ProgressiveHKBResult:
    status:str
    plan:object|None
    stages:tuple[StageDecision,...]
    atlas:Atlas|None
    alignment:object|None
    source_reads:int
    fit_target_reads:int
    dev_target_reads:int
    cal_target_reads:int
    source_bytes:int
    fit_target_bytes:int
    dev_target_bytes:int
    cal_target_bytes:int
    inspected:int
    final_fit_ms:float
    execution_permitted:bool=field(default=False,init=False)


def acquire_progressive_hkb(body,source:RegionSpec,target:RegionSpec,fit_inventory:tuple[AnchorInventory,...],
                            dev_inventory:tuple[AnchorInventory,...],cal_inventory:tuple[AnchorInventory,...],*,
                            stages=(10,20,40),seed=0,method='d_opt',ranks=(1,2),tolerance=.045,min_cal_coverage=.3,target_read_cap=None):
    inv=(*fit_inventory,*dev_inventory,*cal_inventory);nf=len(fit_inventory);nd=len(dev_inventory)
    if (type(stages)is not tuple or not stages or tuple(sorted(set(stages)))!=stages or
        any(type(k)is not int or not 1<=k<=nf for k in stages)or nf<3 or nd<2 or len(cal_inventory)<2
        or len(inv)>128 or any(type(v)is not AnchorInventory or type(v.caller_group)is not int for v in inv)
        or len({v.anchor for v in inv})!=len(inv)or source.key==target.key or source.scope!=target.scope):
        raise ValueError('explicit FIT/DEV/final CAL inventory and bounded stages')
    total_cap=stages[-1]+nd+len(cal_inventory)
    if target_read_cap is not None and (type(target_read_cap)is not int or target_read_cap<total_cap):
        raise ValueError('explicit total target read cap below worst-case FIT+DEV+CAL')
    for spec,side in ((source,'source'),(target,'target')):
        canonical=[]
        for v in inv:
            raw=getattr(v,side+'_packet');q=Query.parse(raw)
            if raw not in spec.packets or (q.scope,q.context,q.time)!=(spec.scope,spec.context,spec.time)or len(q.orientations)!=1:
                raise ValueError('inventory query/context')
            canonical.append(q.wire())
        if len(set(canonical))!=len(inv):raise ValueError('canonical duplicate inventory query')
    src=extract(body,(source,));a=src.region(source.key);points=_rows(a,inv,'source')
    plan=None;decisions=[];fr=dr=cr=fb=db=cb=0;inspected=src.hkb_inspected;final_ms=0.
    def result(status,atlas=None,alignment=None):
        return ProgressiveHKBResult(status,plan,tuple(decisions),atlas,alignment,src.hkb_calls,fr,dr,cr,src.receipt_bytes,fb,db,cb,inspected,final_ms)
    if points is None:return result('source_inventory_not_observed')
    groups=_source_components(points,inv);gf,gd,gc=map(set,(groups[:nf],groups[nf:nf+nd],groups[nf+nd:]))
    if gf&gd or gf&gc or gd&gc:return result('source_partition_dependency')
    plan=acquire_indices([p.coordinate for p in points[:nf]],groups[:nf],stages[-1],method=method,seed=seed)
    by_anchor={p.anchor:p.identity for p in points}
    def read(items):
        t=extract(body,(replace(target,packets=tuple(v.target_packet for v in items)),))
        b=t.region(target.key);p=_rows(b,items,'target')
        ok=p is not None and all(by_anchor[v.anchor]==v.identity for v in p)
        return t,b,ok
    def merged(receipts):
        rr=tuple(sorted(receipts,key=lambda r:r.packet));b=_region(replace(target,packets=tuple(v.packet for v in rr)),rr)
        # Only actual FIT/DEV or FIT/final CAL receipts as specified. DEV
        # observations never become final map dependencies or training rows.
        return Atlas(src.namespace,tuple(sorted((a,b),key=lambda r:r.spec.key)),src.hkb_calls+len(rr),src.hkb_inspected+sum(r.frame.inspected for r in rr))
    # Fixed independent DEV target panel, one read per supplied DEV anchor.
    dreg,dev,ok=read(dev_inventory);dr=dreg.hkb_calls;db=dreg.receipt_bytes;inspected+=dreg.hkb_inspected
    if not ok:return result('development_inventory_not_observed')
    fit_receipts=[];prev=0;selected=()
    for budget in stages:
        new=tuple(fit_inventory[i]for i in plan.selected[prev:budget]);treg,region,ok=read(new)
        fr+=treg.hkb_calls;fb+=treg.receipt_bytes;inspected+=treg.hkb_inspected
        if not ok:return result('target_inventory_not_observed')
        fit_receipts.extend(region.receipts);selected=tuple(fit_inventory[i].anchor for i in plan.selected[:budget])
        # Actual observed target witness groups can join FIT/DEV. Such a
        # dependence is a hard refusal, not a reason to acquire another row.
        atlas=merged((*fit_receipts,*dev.receipts));start=perf_counter()
        m=align_ranked(atlas,source.key,target.key,fit_anchors=selected,validation_anchors=tuple(v.anchor for v in dev_inventory),
                        ranks=ranks,tolerance=tolerance,min_cal_coverage=min_cal_coverage)
        decisions.append(StageDecision(budget,len(new),m.status,m.candidate is not None,1000*(perf_counter()-start),
                                       m.validation_overlap_max,m.validation_coverage,m.baseline_gain))
        if m.status=='nonindependent_validation_groups':return result('development_partition_dependency')
        if m.status=='insufficient_independent_groups' and m.validation_components<2:return result('development_partition_dependency')
        prev=budget
        if m.candidate is not None:break
    if not decisions[-1].development_qualified:return result('cap_development_refused')
    # Only now open final CAL. No retry or additional FIT read even if final
    # CAL rejects. Refit exact original FIT rank selection; DEV excluded.
    c_reg,cal,ok=read(cal_inventory);cr=c_reg.hkb_calls;cb=c_reg.receipt_bytes;inspected+=c_reg.hkb_inspected
    if not ok:return result('final_cal_inventory_not_observed')
    # Check DEV versus final CAL actual target group dependency too, even
    # though DEV not present in the final map. Source disjoint checked above.
    dev_g={pin[2]for p in (*dev.points,*points[nf:nf+nd]) for pin in p.pins};cal_g={pin[2]for p in (*cal.points,*points[nf+nd:]) for pin in p.pins}
    if dev_g&cal_g:return result('development_final_cal_dependency')
    final=merged((*fit_receipts,*cal.receipts));start=perf_counter()
    m=align_ranked(final,source.key,target.key,fit_anchors=selected,validation_anchors=tuple(v.anchor for v in cal_inventory),
                   ranks=ranks,tolerance=tolerance,min_cal_coverage=min_cal_coverage)
    final_ms=1000*(perf_counter()-start)
    return result(m.status,final,m)
