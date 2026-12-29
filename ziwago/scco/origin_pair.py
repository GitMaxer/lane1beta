"""Wave71: certified, additive origin-component counterfactuals.

Mixed-origin contacts are admissible only when observed signed increments
telescope exactly to both certified endpoints. No reconstruction of history.
"""
import math
from .replay_mass import MASS_TOL, bounded_capture_factor

ORIGIN_MATCH = ("fresh_post", "carried")
# Absolute per-contact rounding accumulates even when the aggregate matched
# dose cancels to sub-micro precision. Bound both absolute and relative error.
MAX_ROUNDING_L1 = 5*MASS_TOL
MAX_RELATIVE_ROUNDING = .001


def match_origin_dose(previews):
    """Match positive representable slow dose and verify fast dose separately."""
    if set(previews) != set(ORIGIN_MATCH):
        raise ValueError("Missing origin preview")
    def checked(p,f):
        s,t=p(f)
        if any(not math.isfinite(x) or x<0 for x in (s,t)):
            raise ValueError("Invalid origin dose")
        return float(s),float(t)
    full={k:checked(p,1.) for k,p in previews.items()}
    target=min(v[0] for v in full.values())
    receipt={"full_l1":{k:{"slow":v[0],"fast":v[1]} for k,v in full.items()},
             "target_slow_l1":target,"mass_tolerance_l1":MASS_TOL,"plans":{},
             "matched":False,"status":"no_common_positive_dose"}
    if target<=MASS_TOL:
        return receipt
    for k in ORIGIN_MATCH:
        p=previews[k]
        factor,slow=bounded_capture_factor(lambda f:checked(p,f)[0],1.,target)
        s,fast=checked(p,factor)
        if s!=slow:
            raise RuntimeError("Origin preview is not deterministic")
        receipt["plans"][k]={"factor":factor,"slow_l1":slow,"fast_l1":fast}
    a,b=(receipt["plans"][k] for k in ORIGIN_MATCH)
    matched=(all(target-MASS_TOL<=r["slow_l1"]<=target and min(r["slow_l1"],r["fast_l1"])>MASS_TOL
                 and abs(r["slow_l1"]-r["fast_l1"])<=MASS_TOL for r in (a,b))
             and abs(a["slow_l1"]-b["slow_l1"])<=MASS_TOL
             and abs(a["fast_l1"]-b["fast_l1"])<=MASS_TOL)
    return {**receipt,"matched":matched,"status":"matched" if matched else "unmatched_representable_dose"}


def plan_origin_reversals(journal):
    """Return bounded native-weight edits and a read-only audit receipt.

    Use the *same* closed paired endpoint for both origin arms, including
    mixed contacts. Only an observed fraction of an origin's signed transfer
    is subtracted; other origins and unqualified cells remain untouched.
    """
    import torch
    from .compartment_journal import ORIGINS,_effective
    from ..organism.trainer_handoff import data_sha256
    if journal.active or not journal.core.chemistry.is_awake or getattr(journal.core,"_evaluation_depth",0):
        raise RuntimeError("Origin decomposition requires closed awake journal")
    candidates={k:[] for k in ORIGIN_MATCH}
    rows=[]
    with torch.no_grad():
        for cid in sorted(journal.columns):
            s,f,syn,_,_,_,_,paired=journal._certificates(cid)
            old_s=syn.w_slow; old_f=syn.w_fast
            first_s=s["first"]; first_f=f["first"]
            ds=old_s.double()-first_s.double()
            df=old_f.double()-first_f.double()
            d=f["by_origin"]
            # Exact telescoping of represented values, no approximation of
            # lost/interleaved history. Require monotone signed components.
            total_s=sum(d[k]["slow"] for k in ORIGINS)
            total_f=sum(d[k]["fast"] for k in ORIGINS)
            monotone=torch.ones_like(paired)
            provenance=torch.ones_like(paired)
            for k,bit in ORIGINS.items():
                os,of=d[k]["slow"],d[k]["fast"]
                monotone &= ((os==0)|(os*ds>0)) & ((of==0)|(of*df>0))
                provenance &= (((s["origin"] & bit)!=0)==((os!=0)|(of!=0)))
            closed=paired & (total_s==ds) & (total_f==df) & monotone & provenance & syn._mutable_weight_mask()
            mixed=(s["origin"] & (s["origin"]-1))!=0
            row={"column_id":cid,"paired_contacts":int(paired.sum()),"closed_contacts":int(closed.sum()),
                 "rejected_contacts":int((paired&~closed).sum()),"mixed_closed_contacts":int((closed&mixed).sum()),
                 "by_origin":{}}
            for k,bit in ORIGINS.items():
                os,of=d[k]["slow"],d[k]["fast"]
                eligible=closed & ((s["origin"] & bit)!=0) & os.ne(0) & of.ne(0)
                row["by_origin"][k]={"contacts":int(eligible.sum()),"mixed_contacts":int((eligible&mixed).sum()),
                    "slow_l1":float(os[eligible].abs().sum()),"fast_l1":float(of[eligible].abs().sum()),
                    "indices_sha256":data_sha256(eligible.nonzero())}
                if k in candidates and bool(eligible.any()):
                    candidates[k].append((cid,eligible.clone(),old_s[eligible].clone(),old_f[eligible].clone(),
                        first_s[eligible].clone(),first_f[eligible].clone(),os[eligible].clone(),of[eligible].clone()))
            rows.append(row)
        def preview(k,factor,*,collect=False):
            edits=[]; reports=[]; slow_mass=fast_mass=round_s=round_f=0.
            for cid,mask,old_s,old_f,first_s,first_f,ds,df in candidates[k]:
                ns=(old_s.double()-factor*ds).to(old_s.dtype)
                nf=(old_f.double()-factor*df).to(old_f.dtype)
                # A partially rounded edit must never overshoot the original
                # certified before/after interval, change sign, or move only
                # one compartment. In a one-sided rounding case abstain.
                if not bool(((ns>=torch.minimum(old_s,first_s)) & (ns<=torch.maximum(old_s,first_s))
                    & (nf>=torch.minimum(old_f,first_f)) & (nf<=torch.maximum(old_f,first_f))).all()):
                    raise RuntimeError("Origin reversal escaped certified interval")
                both=(ns!=old_s)&(nf!=old_f)
                ns=torch.where(both,ns,old_s);nf=torch.where(both,nf,old_f)
                sl=float((old_s.double()-ns.double()).abs().sum())
                fl=float((old_f.double()-nf.double()).abs().sum())
                slow_mass+=sl;fast_mass+=fl
                if collect:
                    round_s+=float((old_s.double()-ns.double()-factor*ds).abs().sum())
                    round_f+=float((old_f.double()-nf.double()-factor*df).abs().sum())
                if collect and bool(both.any()):
                    moved=mask.clone();moved[mask]=both
                    edits.append((cid,moved,old_s[both],old_f[both],ns[both],nf[both]))
                    syn=journal._syn(cid)
                    a=syn.w_slow.clone();b=syn.w_fast.clone()
                    eff0=_effective(syn,a,b)[moved];a[moved]=ns[both];b[moved]=nf[both]
                    eff1=_effective(syn,a,b)[moved]
                    reports.append({"column_id":cid,"contacts":int(both.sum()),
                        "indices_sha256":data_sha256(moved.nonzero()),"slow_l1":sl,"fast_l1":fl,
                        "sum_delta_l1":float(((ns[both]+nf[both]).double()-(old_s[both]+old_f[both]).double()).abs().sum()),
                        "effective_delta_l1":float((eff1.double()-eff0.double()).abs().sum()),
                        "before_sha256":data_sha256((old_s[both],old_f[both])),
                        "after_sha256":data_sha256((ns[both],nf[both]))})
            return (slow_mass,fast_mass,edits,reports,round_s,round_f) if collect else (slow_mass,fast_mass)
        receipt=match_origin_dose({k:lambda factor,k=k:preview(k,factor) for k in ORIGIN_MATCH})
        output={}
        if receipt["matched"]:
            for k,p in receipt["plans"].items():
                sl,fl,edits,reports,rs,rf=preview(k,p["factor"],collect=True)
                if (sl,fl)!=(p["slow_l1"],p["fast_l1"]):
                    raise RuntimeError("Origin plan disagrees with represented dose")
                p.update(rounding_slow_l1=rs,rounding_fast_l1=rf,
                         columns=reports,contacts=sum(r["contacts"] for r in reports),
                         sum_delta_l1=sum(r["sum_delta_l1"] for r in reports),
                         effective_delta_l1=sum(r["effective_delta_l1"] for r in reports))
                output[k]=edits
            rounding_limit=min(MAX_ROUNDING_L1,MAX_RELATIVE_ROUNDING*receipt["target_slow_l1"])
            receipt["rounding_tolerance_l1"]=rounding_limit
            if any(max(p["rounding_slow_l1"],p["rounding_fast_l1"],p["sum_delta_l1"])>rounding_limit
                   for p in receipt["plans"].values()):
                output={}
                receipt.update(matched=False,status="origin_rounding_or_pair_conservation_limit")
    return output,{**receipt,"columns":rows,"paired_contacts":sum(r["paired_contacts"] for r in rows),
                   "closed_contacts":sum(r["closed_contacts"] for r in rows),
                   "mixed_closed_contacts":sum(r["mixed_closed_contacts"] for r in rows),
                   "semantics":"local_signed_component_counterfactual_not_historical_undo"}
