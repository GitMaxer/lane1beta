"""Aggregate exact native comparator evidence, preserve three fixed arms."""
import argparse,importlib.util,json,math,sys
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("p40qual",ROOT/"purple_context_v40/qualification.py");p40=importlib.util.module_from_spec(spec);spec.loader.exec_module(p40)
p39=p40.p39
require=p39.require
COUNTS=("cells","raw_supra","refractory_blocked","equilibrium_supra","entry_supra","emitted","down_after","metabolic_blocked")
CHANNELS=("v_s","theta_eff","theta_base","theta_native","margin","entry_margin","voltage_delta","equilibrium_margin","basal_v","apical_v","basal_g","apical_g","soma_inh_g","metabolic_g","gpcr_g","g_total","soma_keep","plateau","noise")
def verify_tick(r):
    n=r["cells"];require(type(n)is int and n>0 and all(type(r[k])is int and 0<=r[k]<=n for k in COUNTS),"bounded actual comparator counts")
    require(r["raw_supra"]==r["refractory_blocked"]+r["metabolic_blocked"]+r["emitted"]and r["metabolic_blocked"]<=r["down_after"] and r["native_exact_step_maxerr"]==0,"actual comparator conservation and integration identity")
    require(set(r["channels"])==set(CHANNELS),"complete actual channels")
    for x in r["channels"].values():
        require(x["n"]==n and all(math.isfinite(x[k])for k in ("sum","lo","hi"))and x["lo"]<=x["hi"] and x["lo"]-1e-8<=x["sum"]/n<=x["hi"]+1e-8,"finite native scalar statistics")
def summarize(rows):
    if not rows:return {"active_pool_ticks":0}
    for r in rows:verify_tick(r)
    out={"active_pool_ticks":len(rows),**{k:sum(r[k]for r in rows)for k in COUNTS}}
    n=out["cells"]
    out["channels"]={k:dict(mean=sum(r["channels"][k]["sum"]for r in rows)/n,minimum=min(r["channels"][k]["lo"]for r in rows),maximum=max(r["channels"][k]["hi"]for r in rows))for k in CHANNELS}
    out["equilibrium_above_but_not_raw_supra_lower_bound"]=sum(max(0,r["equilibrium_supra"]-r["raw_supra"])for r in rows)
    return out
def strip(rows):
    return [dict(key=r["key"],windows=[[{k:v for k,v in w.items()if k!="comparator"}for w in g]for g in r["windows"]])for r in rows]
def cohort_summary(q,stock,prior_panel):
    require(len(q)==len(stock)==len(prior_panel)==16,"fixed held inventory")
    groups=defaultdict(list);counts=defaultdict(int)
    for r,b,z in zip(q,stock,prior_panel):
        require(r["key"]==b["key"]==z["key"],"same held query")
        cohort="initially_eventful" if z["ranks"][0]["eventful"]else "initially_silent"
        counts[cohort]+=1
        for ip,g in enumerate(r["windows"]):
            for iw,w in enumerate(g):
                ts=sorted({x["tick"]for x in w["comparator"]})
                require(len(ts)==w["clock"]and len({(x["tick"],x["cid"])for x in w["comparator"]})==len(w["comparator"]),"actual distinct pool-ticks")
                require(sum(x["emitted"]for x in w["comparator"])==w["summary"]["zone_positive_spikes"],"actual comparator emission equals raw cortical source")
                phase="first_window" if ip==0 and iw==0 else "first_continuation" if ip==0 else "later_position"
                for it,t in enumerate(ts,1):groups[(cohort,phase,it)].extend(x for x in w["comparator"]if x["tick"]==t)
    return {c:dict(queries=n,**{phase:{str(t):summarize(rows)for (cc,pp,t),rows in sorted(groups.items())if cc==c and pp==phase}for phase in ("first_window","first_continuation","later_position")})for c,n in counts.items()}
def verify(f,prior):
    d=json.loads(f.read_text());p=json.loads(prior.read_text())
    require(d["variant"]=="observed_A144_soma_comparator"and d["seed"]==p["seed"] and d["credit"]==p["credit"] and d["pristine"]==p["pristine"] and d["release"]is False,"same matched native arm")
    a=p39.wave_records(f);b=p39.wave_records(prior)
    require(len(a)==len(b)==6 and all(p39.signature(x)==p39.signature(y)for x,y in zip(a,b)),"exact prior six wave receipts")
    for k in ("initial","initial_stock","A6","negative","recover"):
        require(p39.panel_sig(d["panels"][k])==p39.panel_sig(p["panels"][k]),"exact prior held panel "+k)
    ph=d["physiology"];stock=ph["A6"];cap=ph["cap1"]
    if "physiology"in p:
        for k in ("A6","cap1"):require(strip(ph[k])==p["physiology"][k],"exact P40 scalar physiology")
    for k,q in (("A6",stock),("recover",cap)):p39.analyze_panel(d["panels"][k],strip(q),int(k=="recover"))
    x=cohort_summary(stock,stock,d["panels"]["A6"]);y=cohort_summary(cap,stock,d["panels"]["A6"])
    return dict(seed=d["seed"],credit=d["credit"],physical_ticks=sum(w["actual"]["physical_ticks"]for w in d["waves"])+sum(z["clock"]for q in d["panels"].values()for z in q),native_free_calls=sum(len(q)for q in d["panels"].values()),sll_updates=sum(w["actual"]["scored"]for w in d["waves"]),first_window_full_comparator_parity=sum(a["windows"][0][0]==b["windows"][0][0]for a,b in zip(stock,cap)),panels={k:p39.aggregate(d["panels"][k])for k in ("A6","recover")},cohorts={"stock":x,"cap1":y})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--out",type=Path,required=True);a=p.parse_args();arms=[]
    for f in a.files:
        d=json.loads(f.read_text());prior=ROOT/"purple_context_v40/raw/2963_dose_premesh.json" if d["seed"]==2963 else ROOT/f"purple_context_v38/raw/{d['seed']}_{d['credit']}.json"
        z=verify(f,prior);arms.append(z);print(z["seed"],z["credit"],z["first_window_full_comparator_parity"],{k:v["queries"]for k,v in z["cohorts"]["stock"].items()})
    require(len({(z["seed"],z["credit"])for z in arms})==len(arms),"unique arms")
    a.out.write_text(json.dumps(dict(status="ACTUAL_NATIVE_SOMA_COMPARATOR_LATENCY",release=False,arms=arms,**{k:sum(z[k]for z in arms)for k in ("physical_ticks","native_free_calls","sll_updates")}),sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")
