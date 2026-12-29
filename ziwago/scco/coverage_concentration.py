"""Wave72: preserve the native postsynaptic footprint under sparse replay."""
import math
import heapq
from collections import defaultdict
from .replay_mass import MASS_TOL, bounded_capture_factor
from .replay_concentration import FACTOR_MULTIPLIER, MAX_CELLS, plan_post_concentration


def select_coverage_prefix(candidates, baseline_mass, target):
    """Cover every represented baseline row, then fill proportionate headroom.

    All keys are (column, post-row); scores use only the admitted cue and
    representable native capacity. Never add a row absent in the uniform plan.
    """
    if not math.isfinite(target) or target<0 or any(not math.isfinite(v) or v<=0 for v in baseline_mass.values()):
        raise ValueError("Invalid row coverage dose")
    groups=defaultdict(list); seen=set()
    for c in candidates:
        cid,r,col,cap,score=c
        if c[:3] in seen or not math.isfinite(cap) or cap<=0 or not math.isfinite(score) or score<=0:
            raise ValueError("Invalid row coverage candidate")
        seen.add(c[:3])
        if (cid,r) in baseline_mass:
            groups[cid,r].append(c)
    if not target or not baseline_mass or set(groups)!=set(baseline_mass):
        return [],0.
    chosen=[];total=0.;heap=[]
    for key in sorted(groups):
        g=sorted(groups[key],key=lambda c:(-c[4],c[2]))
        groups[key]=g
        c=g[0];chosen.append(c);total+=c[3]
        if len(g)>1:
            heapq.heappush(heap,(c[3]/baseline_mass[key],key,1,c[3]))
    while total<target and heap:
        _,key,i,prior=heapq.heappop(heap)
        g=groups[key];c=g[i];chosen.append(c);total+=c[3];prior+=c[3]
        if i+1<len(g):
            heapq.heappush(heap,(prior/baseline_mass[key],key,i+1,prior))
    return chosen,total


def row_distance(a,b):
    """Total variation of actual normalized slow-transfer mass, not a score."""
    x=sum(a.values());y=sum(b.values())
    if not x and not y:return 0.
    if not x or not y:return 1.
    return .5*sum(abs(a.get(k,0.)/x-b.get(k,0.)/y) for k in sorted(set(a)|set(b)))


def delta_rows(cid,delta):
    """Observed native row L1/count from represented per-contact deltas."""
    out=[]
    for r in delta.ne(0).any(dim=1).nonzero().flatten().tolist():
        v=delta[r]
        out.append({"column_id":cid,"row":r,"contacts":int(v.ne(0).sum()),
                    "mass_l1":float(v.double().abs().sum())})
    return out


def _profile(synapses,masks,factor):
    import torch
    from .replay_qualification import plan_capture
    rows=[];mass=0.;contacts=0
    for cid,s,cue in synapses:
        hit,_,_,actual=plan_capture(s,cue,factor,contact_mask=masks[id(s)])
        delta=torch.zeros_like(s.w_slow);delta[hit]=actual
        rows.extend(delta_rows(cid,delta))
        mass+=float(actual.abs().sum());contacts+=int(actual.ne(0).sum())
    return {"rows":sorted(rows,key=lambda x:(x["column_id"],x["row"])),
            "row_count":len(rows),"contacts":contacts,"mass_l1":mass}


def _row_mass(p):
    return {(r["column_id"],r["row"]):r["mass_l1"] for r in p["rows"]}


def plan_coverage_concentration(synapses,masks,base_factor,target):
    """Native same-prewrite uniform and Wave70 references; no state writes."""
    import torch
    from .replay_qualification import plan_capture,preview_capture
    from ..organism.trainer_handoff import data_sha256
    synapses=list(synapses)
    ref_masks,ref=plan_post_concentration(synapses,masks,base_factor,target)
    if sum(s.mask.numel() for _,s,_ in synapses)>MAX_CELLS:
        return ref_masks,{**ref,"mode":"native_post_row_coverage","coverage":None}
    baseline=_profile(synapses,masks,base_factor)
    reference=_profile(synapses,ref_masks,ref["factor"])
    base_rows=_row_mass(baseline);ref_rows=_row_mass(reference)
    ref_distance=row_distance(base_rows,ref_rows)
    if baseline["mass_l1"]!=target or reference["mass_l1"]!=ref["predicted_post_l1"]:
        raise RuntimeError("Wave72 prewrite references disagree")
    limit=min(1.,FACTOR_MULTIPLIER*base_factor)
    extra={"candidate_contacts":0}
    def finish(status,selected,factor,actual):
        actual_rows=_row_mass(actual)
        return selected,{"mode":"native_post_row_coverage","status":status,"native_post_factor":base_factor,
            "factor":factor,"factor_limit":limit,"target_post_l1":target,
            "predicted_post_l1":actual["mass_l1"],"match_error_l1":target-actual["mass_l1"],
            "baseline_contacts":baseline["contacts"],"planned_nonzero_contacts":actual["contacts"],**extra,
            "by_column":[{"id":cid,"mask_contacts":int(selected[id(s)].sum()),
                          "indices_sha256":data_sha256(selected[id(s)].nonzero())} for cid,s,_ in synapses],
            "coverage":{"baseline":baseline,"capacity_reference":{**reference,"factor":ref["factor"],
                            "status":ref["status"],"row_distance":ref_distance},
                        "actual":actual,"retained_baseline_rows":len(set(actual_rows)&set(base_rows)),
                        "outside_baseline_rows":len(set(actual_rows)-set(base_rows)),
                        "all_baseline_rows_preserved":set(actual_rows)==set(base_rows),
                        "row_distance":row_distance(base_rows,actual_rows)}}
    def fallback(reason):
        return finish(reason,masks,base_factor,baseline)
    if not target or not baseline["contacts"]:
        return fallback("zero_post")
    if limit<=base_factor or baseline["contacts"]<=baseline["row_count"]:
        return fallback("no_row_sparse_headroom")
    candidates=[]
    for cid,s,cue in synapses:
        hit,_,_,actual=plan_capture(s,cue,limit,contact_mask=masks[id(s)])
        moved=actual.ne(0);coords=hit.nonzero()[moved]
        caps=actual[moved].abs();amps=cue.to(s.mask.device).abs()[coords[:,1]]
        candidates.extend((cid,r,c,float(cap),float(cap)*float(amp))
                          for (r,c),cap,amp in zip(coords.tolist(),caps.tolist(),amps.tolist(),strict=True)
                          if (cid,r) in base_rows)
    extra["candidate_contacts"]=len(candidates)
    chosen,capacity=select_coverage_prefix(candidates,base_rows,target)
    extra.update(selected_prefix_contacts=len(chosen),prefix_capacity_l1=capacity)
    if not chosen or capacity+MASS_TOL<target:
        return fallback("insufficient_row_capacity")
    selected={id(s):torch.zeros_like(masks[id(s)]) for _,s,_ in synapses}
    by_id={cid:id(s) for cid,s,_ in synapses}
    for cid,r,c,_,_ in chosen:selected[by_id[cid]][r,c]=True
    def preview(f):
        return sum(preview_capture(s,cue,f,contact_mask=selected[id(s)])[1] for _,s,cue in synapses)
    if preview(limit)+MASS_TOL<target:
        return fallback("native_rounding_capacity")
    factor,mass=bounded_capture_factor(preview,limit,target)
    actual=_profile(synapses,selected,factor)
    if actual["mass_l1"]!=mass or mass>target or target-mass>MASS_TOL or not 0<actual["contacts"]<baseline["contacts"]:
        return fallback("no_mass_matched_sparse_advantage")
    actual_rows=_row_mass(actual)
    if set(actual_rows)!=set(base_rows):
        return fallback("row_footprint_lost_to_rounding")
    if row_distance(base_rows,actual_rows)>ref_distance+1e-12:
        return fallback("row_mass_distribution_worse_than_capacity")
    return finish("concentrated",selected,factor,actual)
