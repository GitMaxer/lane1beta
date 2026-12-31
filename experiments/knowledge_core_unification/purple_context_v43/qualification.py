"""Verify actual fixed native teacher budget, factorial matching and safe aggregates."""
import argparse,json,sys
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"purple_context_v19"))
from variant_audit import signature,wave_records
from audit import aggregate,initial_signature
def require(v,m):
    if not v:raise ValueError(m)
def panel_sig(q):
    return [(z["key"],z["clock"],z["exact"],z["actual"]["decision_ids"],z["ranks"],z["scoped"])for z in q]
def first(z):return bool(z["ranks"]and z["ranks"][0]["eventful"])
def paired(a,b,same_owner=False):
    require(len(a)==len(b) and len({z["key"]for z in a})==len(a),"fixed paired query inventory")
    c=Counter()
    for x,y in zip(a,b):
        require(x["key"]==y["key"] and (not same_owner or x["owner"]==y["owner"]),"matched query/owner")
        if x["exact"]is not None and y["exact"]is not None:
            c[f"exact_{int(bool(x['exact']))}_{int(bool(y['exact']))}"]+=1
        c[f"first_eventful_{int(first(x))}_{int(first(y))}"]+=1
        c["decision_sequence_equal"]+=int(x["actual"]["decision_ids"]==y["actual"]["decision_ids"])
        c["ticks_before"]+=x["clock"];c["ticks_after"]+=y["clock"]
    return dict(c)
def neg(q):
    return dict(n=len(q),nonempty=sum(bool(z["actual"]["observed_output"].strip())for z in q),learned_eos=sum(bool(z["actual"]["learned_eos"])for z in q),eventless_calls=sum(bool(z["actual"]["eventless_decisions"])for z in q),first_eventful=sum(first(z)for z in q))
def verify_train(d):
    require(d["variant"]=="native_train_read_basal_cap"and d["route"]=="context"and d["train_cap"]in(4,20)and d["release"]is False and len(d["waves"])==len(d["native_train_receipts"])==6,"fixed real native run")
    for i,(w,r) in enumerate(zip(d["waves"],d["native_train_receipts"]),1):
        a=w["actual"];f=w["fact_counts"]
        require(w["wave"]==r["wave"]==i and r["cap_ms"]==d["train_cap"]and r["actual_windows"]==a["expected_positions"]==48 and r["actual_decoder_ticks"]==192 and r["total_training_ticks"]==a["physical_ticks"]==240,"native teacher budget")
        require(a["scored"]+a["eventless"]==48 and a["scored"]==len(w["credit"]) and len(w["traces"])==24 and w["source_rows"]==8 and f["events"]==24*i and f["facts"]==12 and not f["quarantined"],"actual native SLL and fact receipts")
        require(set(a["lessons"])==set(d["waves"][0]["actual"]["lessons"]),"same teaching substrate")
def verify_panels(d):
    q=d["panels"];require(set(q)=={"initial_stock","initial","A3","A6","A3_rise4","A6_rise4","negative","negative_rise4"},"fixed native panel selection")
    for tag,rows in q.items():
        require(len(rows)==(2 if tag=="initial_stock"else 6 if tag.startswith("negative")else 16),"fixed panel size")
        require(all(z["ranks"] and all(r["full_vocabulary_count"]==50257 for r in z["ranks"])for z in rows),"actual full native score evidence")
        require(all(z["exact"]is not True or z["actual"]["learned_eos"] and z["actual"]["eventless_decisions"]==0 for z in rows),"strict exact completion")
        require(all(r["trace_status"]!="unique"for z in rows for r in z["scoped"]if r["stage"]=="relation_apical"),"fact traces withheld")
    for k in ("A3_rise4","A6_rise4","negative_rise4"):
        r=d["native_rise_receipts"][k];require(r["cap_ms"]==4 and r["called"]==sum(len(z["ranks"])for z in q[k]) and r["actual_decoder_ticks"]==4*r["called"]and r["max_window_ticks"]==4 and r["no_extra_dwell"],"actual matched fixed read budget")
def matched(d,p):
    require(d["seed"]==p["seed"]and d["credit"]==p["credit"]and d["pristine"]==p["pristine"]and initial_signature(d)==initial_signature(p),"same actual initialized owner")
    for k in ("initial","initial_stock"):require(panel_sig(d["panels"][k])==panel_sig(p["panels"][k]),"exact actual initial panel "+k)
    for a,b in zip(d["waves"],p["waves"]):
        require(a["actual"]["lessons"]==b["actual"]["lessons"] and [(z["source"],z["actual_training_target_ids"])for z in a["traces"]]==[(z["source"],z["actual_training_target_ids"])for z in b["traces"]],"same native teacher source/order/targets")
def verify(f,prior):
    d=json.loads(f.read_text());p=json.loads(prior.read_text());verify_train(d);verify_panels(d)
    if p["variant"]=="native_train_read_basal_cap":verify_train(p);verify_panels(p)
    matched(d,p)
    a=wave_records(f);b=wave_records(prior);require(len(a)==len(b)==6,"actual complete training ledger")
    q=d["panels"];r=p["panels"];prior4=r["A6_rise4"]if "A6_rise4"in r else r["rise4"]
    return dict(seed=d["seed"],credit=d["credit"],train_cap=d["train_cap"],physical_ticks=sum(w["actual"]["physical_ticks"]for w in d["waves"])+sum(z["clock"]for q1 in q.values()for z in q1),native_free_calls=sum(len(q1)for q1 in q.values()),sll_updates=sum(w["actual"]["scored"]for w in d["waves"]),wave_scored=[w["actual"]["scored"]for w in d["waves"]],prior_wave_scored=[w["actual"]["scored"]for w in p["waves"]],exact_prior_training_waves=sum(signature(x)==signature(y)for x,y in zip(a,b)),panels={k:aggregate(q[k])for k in ("A3","A3_rise4","A6","A6_rise4")},negative={k:neg(q[k])for k in ("negative","negative_rise4")},read4_vs_read20={k:paired(q[k],q[k+"_rise4"],True)for k in ("A3","A6")},same_curriculum_A3_to_A6={k:paired(q["A3"+k],q["A6"+k])for k in ("","_rise4")},prior_train20_A6={"read20":aggregate(r["A6"]),"read4":aggregate(prior4)},train4_vs_train20_read4=paired(prior4,q["A6_rise4"]),train4_vs_train20_read20=paired(r["A6"],q["A6"]))
def main():
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--out",type=Path,required=True);a=p.parse_args();arms=[]
    for f in a.files:
        d=json.loads(f.read_text());require(d["train_cap"]==4,"candidate arm input")
        prior=ROOT/f"purple_context_v42/raw/{d['seed']}_{d['credit']}.json" if d["seed"]in(2963,2971)else ROOT/f"purple_context_v43/raw/{d['seed']}_{d['credit']}_train20.json"
        z=verify(f,prior);arms.append(z);print(z["seed"],z["credit"],z["wave_scored"],[(k,q["exact"],q["first_eventful"],q["context_pairs"]["both_exact"])for k,q in z["panels"].items()])
    require(len({(z["seed"],z["credit"])for z in arms})==len(arms),"unique arms")
    d=dict(status="FIXED_NATIVE_TRAIN_READ_BASAL_CAP",release=False,arms=arms,**{k:sum(z[k]for z in arms)for k in ("physical_ticks","native_free_calls","sll_updates")})
    p43control=ROOT/"purple_context_v43/raw/3011_stock_train20.json"
    if p43control.exists():
        r=json.loads(p43control.read_text());verify_train(r);verify_panels(r);q=r["panels"]
        d["prospective_control"]=dict(seed=r["seed"],credit=r["credit"],train_cap=20,physical_ticks=sum(w["actual"]["physical_ticks"]for w in r["waves"])+sum(z["clock"]for q1 in q.values()for z in q1),native_free_calls=sum(len(q1)for q1 in q.values()),sll_updates=sum(w["actual"]["scored"]for w in r["waves"]),panels={k:aggregate(q[k])for k in ("A3","A3_rise4","A6","A6_rise4")},negative={k:neg(q[k])for k in ("negative","negative_rise4")},same_curriculum_A3_to_A6={k:paired(q["A3"+k],q["A6"+k])for k in ("","_rise4")})
        for k in ("physical_ticks","native_free_calls","sll_updates"):d[k]+=d["prospective_control"][k]
    a.out.write_text(json.dumps(d,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")
if __name__=="__main__":main()
