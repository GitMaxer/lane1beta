"""Generate publication-safe aggregate measurements from verified private receipts."""
from collections import Counter
import argparse,hashlib,json
from pathlib import Path
from agn10d_verify import verify
from agn10d_eligibility import MATCH_TOL,matched_receipt

def summarize(r):
    summary=verify(r);stages=[]
    for s in r["stages"]:
        o=dict(stage=s["stage"],proposal=bool(s["proposal_norm"]>1e-12),
            accepted=s["accepted"],reason=s["reason"],reach_fit=s["reach_fit"])
        if s["cal"]:
            c=s["cal"];o["cal"]=dict(passed=c["passed"],matched=c["actual_dose_match"],arms={})
            for a,g in c["gates"].items():
                d=c["dose"]["arms"][a];m=c["metrics"][a];ch=c["changes"][a]
                o["cal"]["arms"][a]=dict(gain=g["gain"],positive_phases=g["positive_phases"],
                    calibrated=g["calibrated"],context_available=g["context_sign_available"],
                    context_retained=g["context_sign_retained"],metabolic_ok=g["metabolic_ok"],
                    mean_load=m["mean_load"],mean_atp_drop=m["mean_atp_drop"],physical_ns=m["physical_ns"],
                    tangent_math_ns=m["math_ns"],spent=d["spent"],active=d["active"],
                    gain_per_dose=g["gain"]/d["spent"] if d["spent"] else None,
                    one_tick_reachable=d["one_tick_reachable"],temporal_reachable=d["temporal_reachable"],
                    pullback=d["pullback"],metric=d["metric"],reasons=d["reasons"],**ch)
        stages.append(o)
    event_stats={};schedule_match=dict(positive_pairs=0,exact_total_atom=0,exact_step_atom=0)
    def step_doses(path):
        return {(x["zone"],x["atom"],x["step"]):x["dose"] for x in path["actions"] if x["dose"]>0}

    for p in r["panels"]:
        if not (p["stage"].startswith("agn10-cal") or p["stage"].startswith("agn10c-confirm")):continue
        for session in p["sessions"]:
            if "no_trace" not in session["costs"]:continue
            for a,b in zip(session["costs"]["temporal"],session["costs"]["no_trace"],strict=True):
                m=matched_receipt(a,b)
                if not m["positive"]:continue
                schedule_match["positive_pairs"]+=1;schedule_match["exact_total_atom"]+=int(m["exact"])
                x,y=step_doses(a),step_doses(b)
                exact=m["exact"] and all(abs(x.get(k,0.)-y.get(k,0.))<=MATCH_TOL for k in set(x)|set(y))
                schedule_match["exact_step_atom"]+=int(exact)
        for arm in p["sessions"][0]["costs"]:
            x=event_stats.setdefault(arm,dict(records=0,active_actions=0,trace_eligible_cells=0,
                trace_on_active_actions=0,gap_trace_cells=0,action_window_trace_cells=0,release_trace_cells=0,
                role_cosine_abstentions=0,expired=0,risk_debit=0.,trace_reasons=Counter(),action_reasons=Counter()))
            for session in p["sessions"]:
                for path in session["costs"][arm]:
                    for a in path["actions"]:
                        x["records"]+=1;x["active_actions"]+=int(a["dose"]>0)
                        x["trace_eligible_cells"]+=a["trace_active"]
                        if a["dose"]>0:x["trace_on_active_actions"]+=a["trace_active"]
                        if a["elapsed_ticks"]>1:x["gap_trace_cells"]+=a["trace_active"]
                        x["action_window_trace_cells" if a["step"]<r["action_ticks"] else "release_trace_cells"]+=a["trace_active"]
                        x["role_cosine_abstentions"]+=int(a["trace_reason"]=="role_changed")
                        x["expired"]+=int(a["trace_reason"]=="expired")
                        x["risk_debit"]+=a["risk_debit"]
                        x["trace_reasons"][a["trace_reason"]]+=1;x["action_reasons"][a["reason"]]+=1
    return dict(**summary,columns=r["columns"],neurons=r["neurons"],device=r["device"],
        torch_version=r["torch_version"],numpy_version=r["numpy_version"],
        max_realized_margin_error=r["max_realized_margin_error"],realized_margin_slots=r["realized_margin_slots"],
        elapsed_seconds=r["elapsed_seconds"],native_weight_writes=r["native_weight_writes"],rollback=r["rollback"],
        event_stats=event_stats,no_trace_schedule_match=schedule_match,stages=stages)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("receipts",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();rows=[]
    for f in a.receipts:
        raw=f.read_bytes();s=summarize(json.loads(raw));s["receipt_sha256"]=hashlib.sha256(raw).hexdigest();rows.append(s)
    if len(set(r["seed"] for r in rows))!=len(rows):raise ValueError("duplicate seed")
    a.out.write_text(json.dumps(dict(schema="AGN10D-aggregates-v1",results=rows),indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
