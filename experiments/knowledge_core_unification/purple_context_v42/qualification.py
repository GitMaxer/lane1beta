"""Actual fixed native rise-cap panel verification and safe scalar summary."""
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
def first(z):
    return bool(z["ranks"]and z["ranks"][0]["eventful"])
def paired(a,b):
    require(len(a)==len(b)==16,"full unchanged query panel")
    c=Counter()
    for x,y in zip(a,b):
        require(x["key"]==y["key"]and x["owner"]==y["owner"],"same held query and restored owner")
        c["exact_"+str(int(bool(x["exact"])))+"_"+str(int(bool(y["exact"])))]+=1
        c["first_eventful_"+str(int(first(x)))+"_"+str(int(first(y)))]+=1
        c["baseline_eventful_exact_lost"]+=int(first(x)and x["exact"]and not y["exact"])
        c["ticks_baseline"]+=x["clock"];c["ticks_candidate"]+=y["clock"]
    return dict(c)
def verify(f,prior):
    d=json.loads(f.read_text());p=json.loads(prior.read_text())
    require(d["variant"]=="native_basal_attack_cap"and d["seed"]==p["seed"] and d["credit"]==p["credit"] and d["pristine"]==p["pristine"] and d["release"]is False and initial_signature(d)==initial_signature(p),"same actual prior seed and pristine")
    a=wave_records(f);b=wave_records(prior)
    require(len(a)==len(b)==6 and all(signature(x)==signature(y)for x,y in zip(a,b)),"exact prior six wave receipts")
    for k in ("initial","initial_stock","A6","negative","recover"):
        require(panel_sig(d["panels"][k])==panel_sig(p["panels"][k]),"exact prior held panel "+k)
    q=d["panels"];require(panel_sig(q["A6"])==panel_sig(q["rise20"]),"explicit stock rise cap exact control")
    comparisons={}
    for name in ("rise20","rise8","rise4"):
        r=d["native_rise_receipts"][name];z=q[name]
        require(r["cap_ms"]==int(name[4:]) and r["no_extra_dwell"]and 0<r["max_window_ticks"]<=4 and r["called"]==sum(len(x["ranks"])for x in z)and r["actual_decoder_ticks"]<=sum(x["clock"]for x in z),"actual bounded native dwell trace")
        require(all(x["ranks"]and all(y["full_vocabulary_count"]==50257 for y in x["ranks"])for x in z),"actual full vocab")
        require(all(not x["exact"]or x["actual"]["learned_eos"]and x["actual"]["eventless_decisions"]==0 for x in z),"strict exact")
        comparisons[name]=dict(receipt=r,paired=paired(q["A6"],z),cap1_decision_sequence_equal=sum(x["actual"]["decision_ids"]==y["actual"]["decision_ids"]for x,y in zip(z,q["recover"])),cap1_exact_equal=sum(x["exact"]==y["exact"]for x,y in zip(z,q["recover"])),baseline_decision_sequence_equal=sum(x["actual"]["decision_ids"]==y["actual"]["decision_ids"]for x,y in zip(z,q["A6"])))
    return dict(seed=d["seed"],credit=d["credit"],physical_ticks=sum(w["actual"]["physical_ticks"]for w in d["waves"])+sum(z["clock"]for q1 in q.values()for z in q1),native_free_calls=sum(len(q1)for q1 in q.values()),sll_updates=sum(w["actual"]["scored"]for w in d["waves"]),panels={k:aggregate(q[k])for k in ("A6","recover","rise20","rise8","rise4")},comparisons=comparisons)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--out",type=Path,required=True);a=p.parse_args();arms=[]
    for f in a.files:
        d=json.loads(f.read_text());prior=ROOT/"purple_context_v37/raw/2963_A144_recovery.json" if d["seed"]==2963 and d["credit"]=="dose" else ROOT/f"purple_context_v38/raw/{d['seed']}_{d['credit']}.json"
        z=verify(f,prior);arms.append(z);print(z["seed"],z["credit"],[(k,q["exact"],q["first_eventful"],q["ticks"])for k,q in z["panels"].items()])
    require(len({(z["seed"],z["credit"])for z in arms})==len(arms),"unique arms")
    a.out.write_text(json.dumps(dict(status="FIXED_NATIVE_BASAL_ATTACK_LATENCY",release=False,arms=arms,**{k:sum(z[k]for z in arms)for k in ("physical_ticks","native_free_calls","sll_updates")}),sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")
