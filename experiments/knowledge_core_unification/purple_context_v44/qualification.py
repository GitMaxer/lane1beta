"""Verify fixed source-balanced timing diversity, compare pure cap controls."""
import argparse,importlib.util,json
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("p43qual",ROOT/"purple_context_v43/qualification.py");p43=importlib.util.module_from_spec(spec);spec.loader.exec_module(p43)
require=p43.require
def check_caps(d):
    require(d["variant"]=="native_mixed_basal_cap"and d["route"]=="context"and d["train_cap"]=="mixed_20_4"and d["credit"]=="stock"and d["release"]is False and len(d["waves"])==len(d["native_train_receipts"])==6,"fixed real native mixed run")
    counts=Counter()
    for i,(w,r) in enumerate(zip(d["waves"],d["native_train_receipts"]),1):
        a=w["actual"];f=w["fact_counts"]
        require(w["wave"]==r["wave"]==i and r["actual_windows"]==a["expected_positions"]==48 and r["actual_decoder_ticks"]==192 and r["total_training_ticks"]==a["physical_ticks"]==240,"native teacher budget")
        require(a["scored"]+a["eventless"]==48 and a["scored"]==len(w["credit"]) and len(w["traces"])==24 and w["source_rows"]==8 and f["events"]==24*i and f["facts"]==12 and not f["quarantined"],"actual native SLL and fact receipts")
        ids=sorted(a["lessons"]);caps=r["source_caps"]
        require(len(ids)==len(set(ids))==24 and caps==[[k,4 if (j+i)%2==0 else 20] for j,k in enumerate(ids)],"exact source-only timing schedule")
        require(sum(cap==4 for _,cap in caps)==12 and sum(cap==20 for _,cap in caps)==12,"equal half-exposure per wave")
        counts.update((k,cap)for k,cap in caps)
    require(len(counts)==48 and all(x==3 for x in counts.values()),"each source exact three exposures per cap")
def verify(f,prior4,prior20):
    d=json.loads(f.read_text());a=json.loads(prior4.read_text());b=json.loads(prior20.read_text());check_caps(d);p43.verify_panels(d)
    p43.matched(d,a);p43.matched(d,b)
    p43.verify_train(a);p43.verify_panels(a)
    if b["variant"]=="native_train_read_basal_cap":p43.verify_train(b);p43.verify_panels(b)
    require(len(p43.wave_records(f))==len(p43.wave_records(prior4))==len(p43.wave_records(prior20))==6,"complete true teaching ledger")
    q=d["panels"];r=a["panels"];s=b["panels"];s4=s["A6_rise4"]if "A6_rise4"in s else s["rise4"]
    return dict(seed=d["seed"],credit=d["credit"],physical_ticks=sum(w["actual"]["physical_ticks"]for w in d["waves"])+sum(z["clock"]for q1 in q.values()for z in q1),native_free_calls=sum(len(q1)for q1 in q.values()),sll_updates=sum(w["actual"]["scored"]for w in d["waves"]),wave_scored=[w["actual"]["scored"]for w in d["waves"]],balanced_source_caps=True,panels={k:p43.aggregate(q[k])for k in ("A3","A3_rise4","A6","A6_rise4")},negative={k:p43.neg(q[k])for k in ("negative","negative_rise4")},same_curriculum_A3_to_A6={k:p43.paired(q["A3"+k],q["A6"+k])for k in ("","_rise4")},pure4_A6={"read20":p43.aggregate(r["A6"]),"read4":p43.aggregate(r["A6_rise4"])},pure20_A6={"read20":p43.aggregate(s["A6"]),"read4":p43.aggregate(s4)},mixed_vs_pure4_read4=p43.paired(r["A6_rise4"],q["A6_rise4"]),mixed_vs_pure20_read4=p43.paired(s4,q["A6_rise4"]))
def main():
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--out",type=Path,required=True);a=p.parse_args();arms=[]
    for f in a.files:
        d=json.loads(f.read_text());s=d["seed"]
        prior4=ROOT/f"purple_context_v43/raw/{s}_stock_train4.json"
        prior20=ROOT/f"purple_context_v42/raw/{s}_stock.json" if s==2971 else ROOT/f"purple_context_v43/raw/{s}_stock_train20.json"
        z=verify(f,prior4,prior20);arms.append(z);print(z["seed"],z["wave_scored"],[(k,q["exact"],q["first_eventful"],q["context_pairs"]["both_exact"])for k,q in z["panels"].items()])
    require(len({z["seed"]for z in arms})==len(arms),"unique arms")
    a.out.write_text(json.dumps(dict(status="FIXED_NATIVE_MIXED_BASAL_TIMING",release=False,arms=arms,**{k:sum(z[k]for z in arms)for k in ("physical_ticks","native_free_calls","sll_updates")}),sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")
if __name__=="__main__":main()
