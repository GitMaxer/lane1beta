"""Aggregate safe authority-gated attack receipts, verify prior native controls."""
import argparse,importlib.util,json
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("p43qual",ROOT/"purple_context_v43/qualification.py");p43=importlib.util.module_from_spec(spec);spec.loader.exec_module(p43)
require=p43.require
def gate_summary(rows,ledger,mode):
    require(len(rows)==len(ledger),"complete native gate call inventory")
    c=Counter();first=Counter()
    for z,rs in zip(rows,ledger):
        require(len(rs)==len(z["ranks"])and rs,"actual native decoder gate positions")
        for r in rs:
            require(r["cap"]in(4,20)and r["ticks"]==4,"actual bounded native dwell")
            good={"fast":"UNCONDITIONAL","row_gate":"CURRENT_ROW","fact_gate":"CURRENT_OBSERVED_QUALIFIED"}[mode]
            require((r["cap"]==4)==(r["status"]==good),"exact policy only authority-controlled speed")
            c[r["status"]]+=1
        first[rs[0]["status"]]+=1
    return dict(calls=len(rows),first_fast=sum(rs[0]["cap"]==4 for rs in ledger),all_fast=sum(all(r["cap"]==4 for r in rs)for rs in ledger),decoder_windows=sum(len(rs)for rs in ledger),fast_windows=sum(r["cap"]==4 for rs in ledger for r in rs),statuses=dict(c),first_statuses=dict(first))
def verify(f,prior):
    d=json.loads(f.read_text());p=json.loads(prior.read_text())
    require(d["variant"]=="native_authority_gated_attack"and d["route"]=="context"and d["credit"]=="dose"and d["release"]is False,"exact experimental arm")
    p43.matched(d,p)
    a=p43.wave_records(f);b=p43.wave_records(prior)
    require(len(a)==len(b)==6 and all(p43.signature(x)==p43.signature(y)for x,y in zip(a,b)),"exact six actual native teacher wave receipts")
    q=d["panels"];r=p["panels"]
    for k in ("initial","initial_stock","A6","negative"):require(p43.panel_sig(q[k])==p43.panel_sig(r[k]),"exact prior native panel "+k)
    require(p43.panel_sig(q["A6_fast"])==p43.panel_sig(r["rise4"]),"unconditional fast held exact P42 reference")
    gates={};out={};baseline_parity={}
    for name in ("A6","negative"):
        for mode in ("fast","row_gate","fact_gate"):
            k=name+"_"+mode;rows=q[k]
            require(len(rows)==(16 if name=="A6"else 6),"fixed held/negative panel")
            require(all(z["ranks"]and all(v["full_vocabulary_count"]==50257 for v in z["ranks"])for z in rows),"actual full vocab")
            require(all(not z["exact"]or z["actual"]["learned_eos"]and z["actual"]["eventless_decisions"]==0 for z in rows),"strict exact held answer")
            require(all(r["trace_status"]!="unique"for z in rows for r in z["scoped"]if r["stage"]=="relation_apical"),"fact content trace remains withheld")
            gates[k]=gate_summary(rows,d["gate_receipts"][k],mode)
            out[k]=p43.paired(q[name],rows,True)
            pairs=[(x,y)for x,y,rs in zip(q[name],rows,d["gate_receipts"][k])if all(v["cap"]==20 for v in rs)]
            baseline_parity[k]=dict(all20_calls=len(pairs),exact_full_native_receipt_equal=sum(p43.panel_sig([x])==p43.panel_sig([y])for x,y in pairs))
    return dict(seed=d["seed"],credit=d["credit"],physical_ticks=sum(w["actual"]["physical_ticks"]for w in d["waves"])+sum(z["clock"]for q1 in q.values()for z in q1),native_free_calls=sum(len(q1)for q1 in q.values()),sll_updates=sum(w["actual"]["scored"]for w in d["waves"]),panels={k:p43.aggregate(q[k])for k in ("A6","A6_fast","A6_row_gate","A6_fact_gate")},negative={k:p43.neg(q[k])for k in ("negative","negative_fast","negative_row_gate","negative_fact_gate")},gate=gates,paired=out,baseline_parity=baseline_parity,fast_vs_fact_gate={k:p43.paired(q[k+"_fast"],q[k+"_fact_gate"],True)for k in ("A6","negative")})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--out",type=Path,required=True);a=p.parse_args();arms=[]
    for f in a.files:
        d=json.loads(f.read_text());prior=ROOT/f"purple_context_v42/raw/{d['seed']}_dose.json"
        z=verify(f,prior);arms.append(z);print(z["seed"],[(k,q["exact"],q["first_eventful"])for k,q in z["panels"].items()],z["negative"],{k:x["first_fast"]for k,x in z["gate"].items()})
    require(len({z["seed"]for z in arms})==len(arms),"unique arms")
    a.out.write_text(json.dumps(dict(status="FIXED_NATIVE_AUTHORITY_GATED_ATTACK",release=False,arms=arms,**{k:sum(z[k]for z in arms)for k in ("physical_ticks","native_free_calls","sll_updates")}),sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")
