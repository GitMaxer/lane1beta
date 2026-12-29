"""Wave66 passive token evidence and same-prefix comparisons.

No expected targets enter the native run. Fault labels are observer-only,
computed afterwards from the pinned evaluation options. Hash inequality is
an observed signal change, not a proof of a causal downstream mechanism.
"""
from collections import Counter


def compact_readout(output):
    rows=[]
    for r in output.get("token_evidence_trace",[]):
        context=r.get("context",{}) or {}
        fp=r.get("wave50_discrimination",{}) or {}
        event=r.get("mesh_event_available")
        channels=r.get("channels",{}).get("mesh_decoder",{}) or {}
        rows.append({"position":r["position"],"prefix":list(r["prefix"]),"event":event,
            "decision_status":r.get("decision_status"),"decision":r.get("decision",{}),
            "argmax_id":r.get("argmax_token_id") if event is True else None,
            "input_sha256":fp.get("presented_mesh_input_sha256"),
            "score_sha256":fp.get("raw_mesh_scores_sha256") if event is True else None,
            "competition":r.get("wave49_competition"),
            "context":{**{k:r[k] for k in ("recall","memory_context_tokens","memory_context_norm") if k in r},
                **{k:context[k] for k in ("readout_norm","episodic_norm","tdr_norm","ca3_norm",
                    "episodic_status","ca3_trace_status","ca3_pole_idx","ca3_match_resonance",
                    "source_score_diagnostics") if k in context}},
            "physical":{"frames":r.get("wave49_physical"),"spike_count":r.get("spike_count"),
                "l5_norm":r.get("l5_norm")},
            "features":{k:channels[k] for k in ("zonal_spikes","mesh_winners","physical_ticks",
                "pattern_direction_norm","temporal_rate_profile_norm","temporal_rate_profile","coincidence") if k in channels},
        })
    return rows


def first_fault(row,eos):
    """Locate first missing/incorrect native decision along the reference prefix."""
    options=[tuple(x)+(eos,) for x in row["expected_ids"]]
    trace=row["wave66_trace"]
    if not trace:
        return {"stage":"missing_native_trace","position":None}
    prefix=()
    for r in trace:
        pos=len(prefix)
        if r["position"]!=pos or tuple(r["prefix"])!=prefix:
            return {"stage":"unmatched_selected_prefix","position":pos}
        expected=sorted({x[pos] for x in options if len(x)>pos and x[:pos]==prefix})
        if not expected:
            return {"stage":"reference_prefix_already_diverged","position":pos}
        decision=r["decision"]
        selected=decision.get("selected_token_id") if decision.get("committed") is True else None
        out={"position":pos,"expected":expected,"selected":selected,"argmax":r["argmax_id"]}
        if r["decision_status"] in ("invalid_logits_shape","non_finite_logits"):
            return {**out,"stage":"invalid_native_logits"}
        if r["event"] is not True:
            return {**out,"stage":"no_mesh_event" if r["event"] is False else "missing_event_evidence"}
        if r["score_sha256"] is None or r["argmax_id"] is None:
            return {**out,"stage":"missing_raw_score_evidence"}
        if selected is None:
            return {**out,"stage":"event_without_committed_decision"}
        if selected not in expected:
            return {**out,"stage":("search_diverged_from_correct_argmax" if r["argmax_id"] in expected else
                "premature_eos_argmax" if selected==eos and r["argmax_id"]==eos else
                "premature_eos_selection" if selected==eos else
                "raw_mesh_wrong_content_argmax" if selected==r["argmax_id"] else "wrong_content_selection")}
        if selected==eos:
            return {**out,"stage":"reference_closure_committed"}
        prefix=prefix+(selected,)
    return {"stage":"trace_ended_before_reference_closure","position":len(prefix)}


def _index(rows):
    result={}
    for r in rows:
        key=(r["position"],tuple(r["prefix"]))
        if key in result:
            raise ValueError("Ambiguous native selected-prefix trace")
        result[key]=r
    return result


def _selected(r):
    d=r["decision"]
    return (d.get("committed"),d.get("selected_token_id"))


def compare_readouts(intact,other,eos):
    """Align *actual* selected prefixes; never compare downstream mismatched prefixes."""
    if set(intact)!=set(other):
        raise ValueError("Unmatched Wave66 panel")
    all_counts=Counter(); cases={}
    for key,a in intact.items():
        b=other[key]
        if a["split"]!=b["split"] or a["expected_ids"]!=b["expected_ids"]:
            raise ValueError("Unmatched Wave66 case")
        x,y=_index(a["wave66_trace"]),_index(b["wave66_trace"])
        common=sorted(set(x)&set(y))
        counts=Counter(common_prefixes=len(common),intact_only_prefixes=len(set(x)-set(y)),
                       intervention_only_prefixes=len(set(y)-set(x)))
        first=None; aligned=[]
        for i in common:
            p,q=x[i],y[i]
            fields=[]
            def compare(name,u,v,available=True):
                counts[name+("_comparable" if available else "_unavailable")]+=1
                if available and u!=v:
                    counts[name+"_different"]+=1
                    fields.append(name)
            compare("context",p["context"],q["context"],bool(p["context"]) and bool(q["context"]))
            compare("mesh_input",p["input_sha256"],q["input_sha256"],p["input_sha256"] is not None and q["input_sha256"] is not None)
            compare("physical",p["physical"],q["physical"],p["physical"]["frames"] is not None and q["physical"]["frames"] is not None)
            compare("event",p["event"],q["event"],p["event"] is not None and q["event"] is not None)
            compare("readout_features",p["features"],q["features"],bool(p["features"]) and bool(q["features"]))
            scored=p["event"] is True and q["event"] is True
            compare("raw_score",p["score_sha256"],q["score_sha256"],scored and p["score_sha256"] is not None and q["score_sha256"] is not None)
            compare("argmax",p["argmax_id"],q["argmax_id"],scored and p["argmax_id"] is not None and q["argmax_id"] is not None)
            compare("committed_decision",_selected(p),_selected(q),bool(p["decision"]) and bool(q["decision"]))
            if fields and first is None:
                first={"position":i[0],"prefix":list(i[1]),"first_observed_boundary":fields[0],"changed_fields":fields}
            aligned.append({"position":i[0],"prefix":list(i[1]),"changed_fields":fields})
        ra,rb=a.get("role_preparation",{}),b.get("role_preparation",{})
        query_a=ra.get("query",{}).get("chosen_sha256"); query_b=rb.get("query",{}).get("chosen_sha256")
        query_match=query_a==query_b if query_a is not None and query_b is not None else None
        def direct_prep(r):
            end=r.get("query",{}).get("end_tick")
            return (None if end is None else [(x["tick"],x["direct_ids"]) for x in r.get("hippo_rows",[])
                    if x["tick"]<=end and x.get("direct_ids")])
        direct_a,direct_b=direct_prep(ra),direct_prep(rb)
        direct_match=direct_a==direct_b if direct_a is not None and direct_b is not None else None
        for field,value in (("query_hash",query_match),("prep_direct_ids",direct_match)):
            counts[field+("_comparable" if value is not None else "_unavailable")]+=1
            counts[field+"_different"]+=int(value is False)
        counts["cases"]+=1
        counts["response_different"]+=int(a["response"]!=b["response"])
        counts["status_different"]+=int(a["status"]!=b["status"])
        counts["newly_exact"]+=int(a["status"]!="correct" and b["status"]=="correct")
        counts["lost_exact"]+=int(a["status"]=="correct" and b["status"]!="correct")
        all_counts.update(counts)
        cases[key]={"split":a["split"],"intact_status":a["status"],"intervention_status":b["status"],
            "intact_response":a["response"],"intervention_response":b["response"],
            "intact_fault":first_fault(a,eos),"intervention_fault":first_fault(b,eos),
            "query_hash_match":query_match,"prep_direct_id_trace_match":direct_match,
            "first_observed_difference":first,"counts":dict(counts),"aligned":aligned}
    return {"counts":dict(all_counts),"cases":cases}
