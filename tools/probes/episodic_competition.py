"""Wave58 read-only localization AFTER independent native free recall."""
from collections import Counter
from tools.probes.causal_context_atlas import _require


def annotate_competition(panel,plan):
    for k,row in panel.items():
        if row["split"]!="train":
            continue
        key=k.removeprefix("train/")
        seq=plan.sequences[key]
        available=row["wave57_closure"]["available"]
        positions=[]
        for pos,target in enumerate(seq[:-1]):
            if not 0<pos<len(seq)-2 or plan.kind(key,seq[:pos],target,pos,plan.eos)!="distinct_transition":
                continue
            alternatives=sorted({s[pos] for e,s in plan.sequences.items()
                                if e!=key and 0<pos<len(s)-2 and s[pos]!=target})
            ids=row.get("surface_ids") or []
            actual=ids[pos] if available and len(ids)>pos else None
            status=("unavailable" if not available else
                    "premature_eos" if actual is None and row["wave57_closure"]["committed_eos"] else
                    "unavailable_token" if actual is None else "correct" if actual==target else
                    "competing_event_token" if actual in alternatives else
                    "shared_token" if actual in plan.shared_tokens else "other_wrong")
            positions.append({"position":pos,"target":target,"actual":actual,"alternatives":alternatives,
                              "prefix_correct":tuple(ids[:pos])==seq[:pos] if available else None,"status":status})
        row["wave58_interior"]={"available":available,"positions":positions}
    return panel


def competition_summary(lessons):
    counts=Counter()
    for l in lessons:
        for p in l["positions"]:
            c=p["transition_credit"]
            if c["kind"]!="distinct_transition" or c["boundary"]!="interior":
                _require(not c["competition_extra"],"Competitor credit outside distinct interior")
                continue
            counts["planned"]+=1
            counts["scored"]+=int(c["scored"])
            counts["correct"]+=int(c["scored"] and c["predicted_id"]==c["target"])
            counts["competing_winners"]+=int(c["competing_winner"] is not None and c["scored"])
            counts["additional_requested"]+=int(c["competition_extra"])
            if c["competition_extra"] and c["scored"]:
                _require(c["competing_winner"]==c["predicted_id"] and c["requested_fraction"]==.25
                         and c["native_contrast"]["applied_fraction"]==.25,
                         "Missing actual competition contrast")
                counts["additional_contrasts"]+=1
    return dict(counts)


def opportunity_summary(rows):
    counts=Counter(x["status"] for x in rows)
    return {"records":len(rows),"by_status":dict(counts),
            "positive_fresh_distinct_events":sorted({r["event_id"] for r in rows if r["cohort"]=="fresh"
                and r["lane"]=="distinct" and r["status"]=="positive"}),
            "record_summed_predicted_l1":sum(r["predicted_l1"] for r in rows)}
