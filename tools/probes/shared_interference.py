"""Wave59 posthoc diagnostics; references never enter read-only inference."""
from collections import Counter
from statistics import mean
from tools.probes.causal_context_atlas import _require
from ziwago.organism.closure_credit import MARGIN_FLOOR
from ziwago.scco.replay_mass import MASS_CAP, MASS_TOL


def compact_trace(output):
    return [{"position":r["position"],"prefix":r["prefix"],
             "decision":r.get("decision",{}),"event":r.get("mesh_event_available",False),
             "fingerprints":r.get("wave50_discrimination",{}),
             "reinstatement":r.get("context",{}).get("wave59_reinstatement")}
            for r in output.get("token_evidence_trace",[])]


def credit_summary(lessons):
    counts=Counter()
    margins=[]
    for lesson in lessons:
        for p in lesson["positions"]:
            c=p["transition_credit"]
            _require(.25<=c["gain_factor"]<=1 and c["requested_fraction"]==c["wave59_base_fraction"],
                     "Shared interference changed bounded contrast")
            counts["scored"]+=int(c["scored"])
            if c["scored"] and c["kind"]=="distinct_transition" and c["boundary"]=="interior":
                counts["distinct_scored"]+=1
                counts["distinct_correct"]+=int(c["predicted_id"]==c["target"])
                counts["shared_misses"]+=int(c["shared_miss"])
                margins.append(c["competition_margin"])
            if c["shared_damped"]:
                _require(c["kind"]=="shared_transition" and c["prior_token_interference"]>0
                    and c["prior_shared_success"]>0 and c["competition_margin"]>=MARGIN_FLOOR
                    and c["predicted_id"]==c["target"] and c["boundary"]!="eos",
                    "Suppressed weak or unsupported teacher signal")
                counts["shared_damped_scored"]+=int(c["scored"])
            if c["weak_distinct_restored"]:
                _require(c["wave59_mode"]=="shared_margin" and c["prior_total_interference"]>0
                   and c["boundary"]=="interior" and c["kind"]=="distinct_transition"
                   and c["predicted_id"]==c["target"] and 0<=c["competition_margin"]<MARGIN_FLOOR,
                   "Unqualified weak distinct restoration")
                counts["weak_distinct_restored_scored"]+=int(c["scored"])
            if not (c["shared_damped"] or c["weak_distinct_restored"]):
                _require(c["gain_factor"]==c["wave59_base_factor"],"Unexplained gain change")
    return {**counts,"distinct_mean_margin":mean(margins) if margins else None}


def reinstatement_comparison(panels):
    baseline=panels["prefix_observe"]
    result={}
    for arm,panel in panels.items():
        counts=Counter()
        cosines=[]
        same_prefix=Counter()
        for key,row in panel.items():
            ref=baseline[key]
            split=row["split"]
            counts[split+"_correct"]+=int(row["status"]=="correct")
            counts[split+"_cases"]+=1
            by_prefix={(r["position"],tuple(r["prefix"])):r for r in ref["wave59_trace"]}
            for r in row["wave59_trace"]:
                receipt=r["reinstatement"]
                if receipt is None:
                    counts["unavailable_ledger"]+=1
                    continue
                counts[receipt["status"]]+=1
                if receipt["query_pole_cosine"] is not None:
                    cosines.append(receipt["query_pole_cosine"])
                _require(abs(receipt["norm_before"]-receipt["norm_after"])<=1e-5,
                         "Reinstatement changed native cue norm")
                if receipt["status"]=="applied":
                    _require(r["position"]>0 and 0<receipt["alpha"]<=.35,
                             "Applied unqualified reinstatement")
                else:
                    _require(receipt["alpha"]==0,"Non-applied cue changed")
                other=by_prefix.get((r["position"],tuple(r["prefix"])))
                if other is None:
                    continue
                same_prefix["comparable"]+=1
                for field in ("presented_mesh_input_sha256","raw_mesh_scores_sha256"):
                    a,b=r["fingerprints"].get(field),other["fingerprints"].get(field)
                    if a is not None and b is not None:
                        same_prefix[field+"_comparable"]+=1
                        same_prefix[field+"_different"]+=int(a!=b)
                if r["position"]==0:
                    _require(r["fingerprints"]==other["fingerprints"],"Changed matched onset scores or inputs")
                    same_prefix["onset_equal"]+=1
        result[arm]={"counts":dict(counts),"same_prefix":dict(same_prefix),
                     "mean_query_pole_cosine":mean(cosines) if cosines else None,
                     "executed_ticks":sum(row["executed_ticks"] for row in panel.values())}
    return result


def mass_match(retention):
    a,b=(retention[k]["applied_transfer_l1"] for k in ("fresh_specific","fresh_persistent"))
    return {"predeclared_cap":MASS_CAP,"absolute_tolerance":MASS_TOL,
            "specific_l1":a,"persistent_l1":b,"absolute_difference":abs(a-b),
            "both_reached_cap":all(abs(x-MASS_CAP)<=MASS_TOL for x in (a,b)),
            "matched":all(abs(x-MASS_CAP)<=MASS_TOL for x in (a,b)) and abs(a-b)<=MASS_TOL}
