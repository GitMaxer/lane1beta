"""Cross-arm exact receipt comparison and aggregate-only variant qualification."""
import argparse,json
from pathlib import Path
from audit import check_arm,initial_signature,req
def wave_records(path):
    return [json.loads(l)for l in path.with_suffix(".waves.jsonl").read_text().splitlines() if l.strip()]
def signature(w):
    rows=[]
    for r in w["records"]:
        k=r.get("stage")
        if k=="writer":
            c=r["receipt"];rows.append((k,c["lesson_id"],c["position"],c["scored"],c["ticks"],c["w_before"],c["w_after"],c["matrix_before"],c["matrix_after"]))
        elif k=="relation_token_result":
            rows.append((k,r["source"],r["pos"],r["clock_before"],r["clock_after"],r["score_f32_sha256"],r["eventful"],r["raw_winner"]))
        elif k=="relation_native_trace":
            rows.append((k,r["source"],r["row"],r["actual_training_target_ids"],r["event_id"],r["native_status"]if "native_status"in r else r["status"]))
    return rows
def check_pair(candidate,baseline,exact_waves):
    d=json.loads(candidate.read_text());p=json.loads(baseline.read_text())
    req(d["seed"]==p["seed"]and d["pristine"]==p["pristine"]and initial_signature(d)==initial_signature(p),"same actual initial native owner")
    dws=wave_records(candidate);pws=wave_records(baseline)
    matches=[signature(a)==signature(b)for a,b in zip(dws,pws)]
    req(len(matches)>=exact_waves and all(matches[:exact_waves]),"expected exact physical replay before intervention")
    z=check_arm(d);q=check_arm(p)
    final="A"+str(len(d["waves"]));same_panels={}
    for k in set(d["panels"])&set(p["panels"]):
        def f(xs):return [(z["key"],z["clock"],z["exact"],z["actual"]["decision_ids"],z["ranks"],z["scoped"])for z in xs]
        same_panels[k]=f(d["panels"][k])==f(p["panels"][k])
    return dict(candidate=z,reference=dict(seed=q["seed"],route=q["route"],credit=q["credit"],final=q["panels"][final]),actual_wave_receipts_equal=matches,actual_panel_receipts_equal=same_panels)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--candidate",type=Path,required=True);p.add_argument("--baseline",type=Path,required=True);p.add_argument("--exact-waves",type=int,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    o=check_pair(a.candidate,a.baseline,a.exact_waves);a.out.write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(o["actual_wave_receipts_equal"],o["actual_panel_receipts_equal"])
