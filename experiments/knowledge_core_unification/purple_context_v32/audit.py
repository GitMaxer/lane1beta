"""Verify extended A144 exact prior exposure at original A72."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"purple_context_v19"))
from variant_audit import signature,wave_records
from audit import aggregate,initial_signature
def verify(f,prior):
    d=json.loads(f.read_text());p=json.loads(prior.read_text());assert len(d["waves"])==6 and d["variant"]=="extended_A144" and d["pristine"]==p["pristine"]and initial_signature(d)==initial_signature(p)
    a=wave_records(f);b=wave_records(prior)
    assert len(a)==6 and len(b)==3 and all(signature(x)==signature(y)for x,y in zip(a,b))
    def sig(q):return [(z["key"],z["clock"],z["exact"],z["actual"]["decision_ids"],z["ranks"],z["scoped"])for z in q]
    assert sig(d["panels"]["A3"])==sig(p["panels"]["A3"])
    for i,w in enumerate(d["waves"],1):
        assert w["wave"]==i and w["actual"]["physical_ticks"]==240 and w["fact_counts"]["events"]==i*24 and w["fact_counts"]["facts"]==12 and w["source_rows"]==8 and w["actual"]["scored"]==len(w["credit"])
        assert set(w["actual"]["lessons"])==set(d["waves"][0]["actual"]["lessons"])
    o=dict(seed=d["seed"],route=d["route"],credit=d["credit"],prior_exact=True,strict_initial=d["strict_initial"],physical_ticks=sum(w["actual"]["physical_ticks"]for w in d["waves"])+sum(z["clock"]for q in d["panels"].values()for z in q),native_free_calls=sum(len(q)for q in d["panels"].values()),sll_updates=sum(w["actual"]["scored"]for w in d["waves"]),panels={k:aggregate(q)for k,q in d["panels"].items()},waves=[dict(wave=w["wave"],scored=w["actual"]["scored"],facts=w["fact_counts"]["facts"],trace_events=w["fact_counts"]["events"],anchors=w["bank"]["active"])for w in d["waves"]])
    return o
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--baseline-dir",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    o=[]
    for f in a.files:
        d=json.loads(f.read_text());z=verify(f,a.baseline_dir/f"{d['seed']}_{d['route']}_{d['credit']}.json");o.append(z)
        print(z["seed"],z["route"],z["credit"],[(k,q["exact"],q["context_pairs"]["both_exact"])for k,q in z["panels"].items()if k.startswith("A")])
    a.out.write_text(json.dumps(dict(status="FIXED_EXTENDED_EXPOSURE",release=False,physical_ticks=sum(z["physical_ticks"]for z in o),native_free_calls=sum(z["native_free_calls"]for z in o),sll_updates=sum(z["sll_updates"]for z in o),arms=o),indent=2,sort_keys=True,allow_nan=False)+"\n")
