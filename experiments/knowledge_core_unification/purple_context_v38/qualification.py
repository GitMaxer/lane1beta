"""Aggregate-only independent A144 verification and paired cap1 accounting."""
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
    return bool(z["ranks"] and z["ranks"][0]["eventful"])
def paired(a,b):
    require(len(a)==len(b) and len({z["key"]for z in a})==len(a),"unique identical panel inventory")
    acc=Counter();rec=Counter()
    for x,y in zip(a,b):
        require(x["key"]==y["key"]and x["owner"]==y["owner"],"same held query and owner")
        r=y["actual"]["declared_recovery"];n=r["extra_windows_used"];t=r["extra_ticks_used"]
        require(r["enabled"]is True and r["extra_windows_per_silent_token_cap"]==1 and type(n)is int and 0<=n<=3 and type(t)is int and n<=t<=n*4 and bool(r["executed"])==(n>0),"bounded actual window accounting")
        require(x["clock"]==x["actual"]["physical_ticks"] and y["clock"]==y["actual"]["physical_ticks"],"actual complete-call clock")
        acc[f"exact_{int(bool(x['exact']))}_{int(bool(y['exact']))}"]+=1
        acc[f"first_eventful_{int(first(x))}_{int(first(y))}"]+=1
        rec["calls"]+=1;rec["executed"]+=int(n>0);rec["extra_windows"]+=n;rec["extra_ticks"]+=t
        rec["stock_ticks"]+=x["clock"];rec["recovery_ticks"]+=y["clock"]
        if not n:
            rec["no_window_calls"]+=1
            rec["no_window_full_parity"]+=int(panel_sig([x])==panel_sig([y]))
    return dict(transitions=dict(acc),recovery=dict(rec))
def verify(f,prior):
    d=json.loads(f.read_text());p=json.loads(prior.read_text())
    require(d["variant"]=="independent_A144_recovery" and d["release"]is False and d["route"]=="context" and d["seed"]==p["seed"] and d["credit"]==p["credit"],"qualified independent arm")
    require(d["pristine"]==p["pristine"] and initial_signature(d)==initial_signature(p),"exact matched pristine")
    a=wave_records(f);b=wave_records(prior)
    require(len(a)==len(d["waves"])==6 and len(b)in(3,6) and all(signature(x)==signature(y)for x,y in zip(a,b)),"exact prior chronology")
    for k in p["panels"]:
        if k.startswith("A")or k in ("initial","initial_stock"):
            require(panel_sig(d["panels"][k])==panel_sig(p["panels"][k]),"exact prior panel "+k)
    for i,w in enumerate(d["waves"],1):
        a=w["actual"];fcounts=w["fact_counts"]
        require(w["wave"]==i and a["physical_ticks"]==240 and a["expected_positions"]==48 and a["scored"]+a["eventless"]==48 and a["scored"]==len(w["credit"]),"actual fixed teacher budget")
        require(w["source_rows"]==8 and fcounts["events"]==24*i and fcounts["facts"]==12 and not fcounts["quarantined"] and len(w["traces"])==24,"true fact capture")
        require(set(a["lessons"])==set(d["waves"][0]["actual"]["lessons"]),"same teaching substrate")
    panels=d["panels"]
    require(set(panels)=={"initial_stock","initial","negative","recover",*(f"A{i}"for i in range(1,7))},"fixed panel schedule")
    for tag,q in panels.items():
        require(len(q)==(2 if tag=="initial_stock"else 6 if tag=="negative"else 16),"fixed panel size")
        require(all(z["ranks"]and all(r["full_vocabulary_count"]==50257 for r in z["ranks"]) for z in q),"native full-vocab evidence")
        require(all(z["exact"]is not True or z["actual"]["learned_eos"]and z["actual"]["eventless_decisions"]==0 for z in q),"exact content+learned EOS")
        require(all(r["trace_status"]!="unique"for z in q for r in z["scoped"]if r["stage"]=="relation_apical"),"fact withheld")
    return dict(seed=d["seed"],credit=d["credit"],prior_wave_count=len(b),physical_ticks=sum(w["actual"]["physical_ticks"]for w in d["waves"])+sum(z["clock"]for q in panels.values()for z in q),native_free_calls=sum(len(q)for q in panels.values()),sll_updates=sum(w["actual"]["scored"]for w in d["waves"]),panels={k:aggregate(q)for k,q in panels.items()},paired=paired(panels["A6"],panels["recover"]))
def main():
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    o=[]
    for f in a.files:
        d=json.loads(f.read_text())
        prior=ROOT/"purple_context_v32/raw/2963_context_stock_A144.json" if d["seed"]==2963 else ROOT/f"purple_context_v19/raw/{d['seed']}_context_{d['credit']}.json"
        z=verify(f,prior);o.append(z);print(z["seed"],z["credit"],[(k,x["exact"],x["first_eventful"])for k,x in z["panels"].items()if k.startswith("A") or k=="recover"],z["paired"])
    require(len({(z["seed"],z["credit"])for z in o})==len(o),"unique arms")
    a.out.write_text(json.dumps(dict(status="INDEPENDENT_NATIVE_A144_RECOVERY_CONTROL",release=False,arms=o,**{k:sum(z[k]for z in o)for k in ("physical_ticks","native_free_calls","sll_updates")}),sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")
if __name__=="__main__":main()
