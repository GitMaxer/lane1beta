"""Wave67 offline margin localization on actual, eventful native logits."""
from collections import Counter
import math

MAX_SCORE_TOKENS=4096


def score_receipt(logits,token_ids):
    # Caller already verified native event, shape and finiteness. Independent
    # size bound: never truncate the vocabulary into a misleading margin.
    ids=list(token_ids)
    if len(ids)>MAX_SCORE_TOKENS:
        return {"available":False,"reason":"native_vocabulary_exceeds_budget","vocabulary":len(ids)}
    if len(set(ids))!=len(ids) or any(type(i) is not int for i in ids):
        raise ValueError("Invalid native vocabulary")
    return {"available":True,"ids":ids,"scores":logits.detach().cpu().tolist()}


def margin_rows(trace,options,eos):
    """References first enter here, after the prompt-only native run is over."""
    refs=[tuple(o)+(eos,) for o in options]
    rows=[]
    for r in trace:
        pos=r["position"]; prefix=tuple(r["prefix"])
        base={"position":pos,"prefix":list(prefix)}
        expected=sorted({x[pos] for x in refs if pos<len(x) and x[:pos]==prefix}) if pos==len(prefix) else []
        if not expected:
            rows.append({**base,"available":False,"reason":"off_reference_prefix"});continue
        base["expected_ids"]=expected
        receipt=(r.get("competition") or {}).get("wave67_scores") or {}
        if r.get("event") is not True:
            rows.append({**base,"available":False,"reason":"no_native_event" if r.get("event") is False else "missing_event"});continue
        if not receipt.get("available"):
            rows.append({**base,"available":False,"reason":receipt.get("reason","missing_valid_scores")});continue
        ids=receipt["ids"]; values=receipt["scores"]
        if (len(ids)!=len(values) or len(set(ids))!=len(ids)
                or not all(type(v) in (float,int) and math.isfinite(v) for v in values)):
            raise ValueError("Invalid captured native scores")
        missing=sorted(set(expected)-set(ids))
        if missing:
            rows.append({**base,"available":False,"reason":"expected_id_absent_from_native_vocab","missing_ids":missing});continue
        # Tie order matches native first-column argmax.
        best=lambda ix:min(ix,key=lambda i:(-values[i],i))
        candidates=[i for i,t in enumerate(ids) if t in expected]
        alternatives=[i for i,t in enumerate(ids) if t not in expected]
        if not alternatives:
            rows.append({**base,"available":False,"reason":"no_competing_token"});continue
        target,competitor=best(candidates),best(alternatives)
        overall=best(range(len(ids)))
        if r.get("argmax_id")!=ids[overall]:
            raise RuntimeError("Captured raw logits disagree with native argmax")
        rank=1+sum(v>values[target] or v==values[target] and i<target for i,v in enumerate(values))
        eos_logit=values[ids.index(eos)] if eos in ids else None
        rows.append({**base,"available":True,"kind":"closure" if expected==[eos] else
                     "mixed" if eos in expected else "content",
                     "target_id":ids[target],"target_logit":values[target],"target_rank":rank,
                     "competitor_id":ids[competitor],"competitor_logit":values[competitor],
                     "margin":values[target]-values[competitor],"eos_logit":eos_logit,
                     "target_minus_eos":values[target]-eos_logit if eos_logit is not None and eos not in expected else None,
                     "argmax_id":ids[overall],"argmax_expected":ids[overall] in expected})
    return rows


def _index(rows):
    out={}
    for r in rows:
        k=(r["position"],tuple(r["prefix"]))
        if k in out:raise ValueError("Ambiguous selected prefix")
        out[k]=r
    return out


def compare_margins(intact,other):
    if set(intact)!=set(other):raise ValueError("Unmatched Wave67 margin panel")
    totals=Counter(); cases={}
    for key,a in intact.items():
        b=other[key]
        if a["expected_ids"]!=b["expected_ids"] or a["split"]!=b["split"]:
            raise ValueError("Unmatched Wave67 reference panel")
        x,y=_index(a["wave67_margin"]),_index(b["wave67_margin"])
        both=sorted(set(x)&set(y))
        counts=Counter(common_prefixes=len(both),intact_only_prefixes=len(set(x)-set(y)),
                       intervention_only_prefixes=len(set(y)-set(x)))
        rows=[]
        for k in both:
            p,q=x[k],y[k]
            if p.get("expected_ids")!=q.get("expected_ids"):
                raise RuntimeError("Unmatched reference at a selected prefix")
            if not p["available"] or not q["available"]:
                counts["unavailable"]+=1
                rows.append({"position":k[0],"prefix":list(k[1]),"available":False,
                    "intact_reason":p.get("reason"),"intervention_reason":q.get("reason")});continue
            counts["comparable"]+=1
            delta=q["margin"]-p["margin"]
            counts["margin_different"]+=delta!=0
            counts["margin_increased"]+=delta>0
            counts["margin_decreased"]+=delta<0
            counts["newly_correct_argmax"]+=not p["argmax_expected"] and q["argmax_expected"]
            counts["lost_correct_argmax"]+=p["argmax_expected"] and not q["argmax_expected"]
            rows.append({"position":k[0],"prefix":list(k[1]),"available":True,
                "kind":p["kind"],"intact_margin":p["margin"],"intervention_margin":q["margin"],
                "margin_delta":delta,"intact_target_rank":p["target_rank"],"intervention_target_rank":q["target_rank"],
                "intact_competitor_id":p["competitor_id"],"intervention_competitor_id":q["competitor_id"]})
        totals.update(counts)
        cases[key]={"counts":dict(counts),"rows":rows}
    return {"counts":dict(totals),"cases":cases}


def associate_drive(trace,scope_rows,tracked_columns):
    """Associate exact native frame/column IDs; reject ambiguous speculative rows."""
    by_key={}
    for r in scope_rows:
        by_key.setdefault((r["tick"],r["column_id"]),[]).append(r)
    tracked=set(tracked_columns)
    counts=Counter(observed_drive_rows=len(scope_rows)); used=set(); positions=[]
    expected_frequency=Counter()
    for row in trace:
        expected_frequency.update({(f["tick_id"],cid) for f in row["physical"].get("frames") or []
                                   for cid in f["active_zones"] if cid in tracked})
    for row in trace:
        p={"position":row["position"],"prefix":row["prefix"],"rows":[]}
        seen=set()
        for frame in row["physical"].get("frames") or []:
            for cid in frame["active_zones"]:
                k=(frame["tick_id"],cid)
                if cid not in tracked or k in seen:continue
                seen.add(k); counts["expected_rows"]+=1
                found=by_key.get(k,[])
                if len(found)==1 and expected_frequency[k]==1:
                    counts["matched_rows"]+=1
                    p["rows"].append(found[0]);used.add(k)
                elif found:counts["ambiguous_rows"]+=1
                else:counts["missing_rows"]+=1
        positions.append(p)
    counts["unassigned_observed_rows"]=len(scope_rows)-sum(len(by_key[k]) for k in used)
    return {"counts":dict(counts),"positions":positions}


def compare_drives(intact,other):
    if set(intact)!=set(other):raise ValueError("Unmatched Wave67 drive panel")
    total=Counter(); cases={}
    for key,a in intact.items():
        b=other[key]
        x,y=_index(a["wave67_drive"]["positions"]),_index(b["wave67_drive"]["positions"])
        both=sorted(set(x)&set(y))
        c=Counter(common_prefixes=len(both),intact_only_prefixes=len(set(x)-set(y)),
                  intervention_only_prefixes=len(set(y)-set(x)))
        rows=[]
        for k in both:
            p={(r["tick"],r["column_id"]):r for r in x[k]["rows"]}
            q={(r["tick"],r["column_id"]):r for r in y[k]["rows"]}
            common=set(p)&set(q)
            c["intact_only_drive_rows"]+=len(set(p)-set(q))
            c["intervention_only_drive_rows"]+=len(set(q)-set(p))
            c["matched_drive_rows"]+=len(common)
            for i in sorted(common):
                r,s=p[i],q[i]
                if r["tracked_contacts"]!=s["tracked_contacts"]:raise RuntimeError("Unmatched tracked contacts")
                changed=[]
                for name,field in (("input","input_sha256"),("gate","gate_sha256"),
                                   ("ff_drive","native_ff_drive_sha256"),("ampa","native_ampa_sha256"),
                                   ("contact_terms","term_sha256"),("subset_row","subset_row_sha256")):
                    c[name+"_comparable"]+=1
                    if r[field]!=s[field]:
                        c[name+"_different"]+=1;changed.append(name)
                for side,t in (("intact",r),("intervention",s)):
                    c[side+"_open_contact_samples"]+=t["open_contact_samples"]
                    c[side+"_nonzero_terms"]+=t["nonzero_terms"]
                    c[side+"_rows_with_transmission"]+=t["nonzero_terms"]>0
                available=r["effective"]["available"] and s["effective"]["available"]
                c["effective_comparable" if available else "effective_unavailable"]+=1
                if available and r["effective"]["sha256"]!=s["effective"]["sha256"]:
                    c["effective_different"]+=1;changed.append("effective")
                rows.append({"position":k[0],"prefix":list(k[1]),"tick":i[0],"column_id":i[1],
                    "changed":changed,"intact_term_l1":r["term_l1"],"intervention_term_l1":s["term_l1"],
                    "intact_native_ff_l1":r["native_ff_drive_l1"],"intervention_native_ff_l1":s["native_ff_drive_l1"]})
        total.update(c);cases[key]={"counts":dict(c),"rows":rows}
    return {"counts":dict(total),"cases":cases}
