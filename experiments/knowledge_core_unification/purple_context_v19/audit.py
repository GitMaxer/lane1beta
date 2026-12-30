"""Aggregate verified local native crossover; no internal owner/read bytes exported."""
import argparse,json,math,statistics
from pathlib import Path
from collections import defaultdict
SEEDS=(2963,2971)
ROUTES=("off","sham","context","fact")
CREDITS=("stock","hard","dose")
def req(x,m):
    if not x:raise RuntimeError(m)
def aggregate(q):
    known=[z for z in q if z["exact"]is not None]
    def group(xs):
        pos=[r for z in xs for r in z["ranks"]]
        selected=[r for z in xs for r in z["scoped"]if r["stage"]=="relation_selected"and r["authority"]]
        apical=[r for z in xs for r in z["scoped"]if r["stage"]=="relation_apical"and r["trace_status"]=="unique"]
        first=[z["ranks"][0]for z in xs if z["ranks"]]
        return dict(n=len(xs),exact=sum(z["exact"]is True for z in xs),first_eventful=sum(r["eventful"]for r in first),
                    learned_eos=sum(bool(z["actual"]["learned_eos"])for z in xs),eventless_calls=sum(bool(z["actual"]["eventless_decisions"])for z in xs),
                    actual_positions=len(pos),eventful_positions=sum(r["eventful"]for r in pos),selected_rows=len(selected),
                    trace_calls=sum(any(r["stage"]=="relation_apical"and r["trace_status"]=="unique"for r in z["scoped"])for z in xs),
                    onset_trace=sum(r["pos"]==0 for r in apical),continuation_trace=sum(r["pos"]>0 for r in apical),
                    ticks=sum(z["clock"]for z in xs),
                    # Target ranking only after actual same-prefix native scoring.
                    first_rank_avg=statistics.mean(r["rank"]for r in first if r.get("rank")is not None)if any(r.get("rank")is not None for r in first)else None,
                    first_rank1=sum(r.get("rank")==1 and r["eventful"]for r in first))
    ans=group(q);ans["wrapper"]=group([z for z in q if z["split"]=="held_wrapper"]);ans["inverse"]=group([z for z in q if z["split"]=="held_inverse_combo"])
    # Both context answers for same forward cue must pass together.
    f=defaultdict(list)
    for z in known:
        if z["role"]=="giver":
            bits=z["key"].split("-")
            if len(bits)==4 and bits[0]=="held":f[bits[2]].append(z["exact"])
    ans["both_forward_contexts_exact"]=sum(len(v)==2 and all(v)for v in f.values())
    pairs=defaultdict(list)
    for z in known:
        bits=z["key"].split("-")
        if len(bits)==4 and bits[0]=="held":pairs[(bits[2],bits[3])].append(z)
    stats=dict(pairs=0,same_selected_row=0,distinct_first_input=0,distinct_first_read=0,distinct_first_scores=0,distinct_first_winner=0,both_exact=0)
    for zs in pairs.values():
        if len(zs)!=2:continue
        a,b=zs;stats["pairs"]+=1
        def first(x,stage):
            return next((r for r in x["scoped"]if r["stage"]==stage and r.get("pos",0)==0),{})
        sa,sb=first(a,"relation_selected"),first(b,"relation_selected")
        ta,tb=first(a,"relation_token_transport"),first(b,"relation_token_transport")
        ra,rb=a["ranks"][0],b["ranks"][0]
        stats["same_selected_row"]+=sa.get("authority",False)and sb.get("authority",False)and sa["row"]==sb["row"]
        stats["distinct_first_input"]+=bool(ta and tb and ta["actual_transmitted_sha"]!=tb["actual_transmitted_sha"])
        stats["distinct_first_read"]+=ra["feature_sha256"]!=rb["feature_sha256"]
        stats["distinct_first_scores"]+=ra["score_f32_sha256"]!=rb["score_f32_sha256"]
        stats["distinct_first_winner"]+=ra.get("winner")!=rb.get("winner")
        stats["both_exact"]+=a["exact"]and b["exact"]
    ans["context_pairs"]=stats
    return ans
def check_arm(d):
    req(d["seed"]in SEEDS and d["route"]in ROUTES and d["credit"]in CREDITS and d["release"]is False,"exact arm")
    waves=d["waves"];panels=d["panels"];req(len(waves)in(1,2,3)and d["full_schedule"]==(len(waves)==3),"complete fixed waves")
    req(len(panels["initial_stock"])==2 and len(panels["initial"])==16 and len(panels["negative"])==6,"panel inventory")
    for tag,q in panels.items():
        req(len({z["key"]for z in q})==len(q),"actual distinct sources")
        req(all(z["clock"]>0 and z["ranks"]and all(r["full_vocabulary_count"]==50257 for r in z["ranks"])for z in q),"actual full vocab receipt")
        req(all(z["exact"]is not True or z["actual"]["learned_eos"]and z["actual"]["eventless_decisions"]==0 for z in q),"strict native exact")
        for z in q:
            if tag=="negative":req(all(r["trace_status"]!="unique"for r in z["scoped"]if r["stage"]=="relation_apical"),"negative actual trace")
            if d["route"]!="fact":req(all(r["trace_status"]!="unique"for r in z["scoped"]if r["stage"]=="relation_apical"),"trace withheld")
    crows=[];wr=[]
    for i,w in enumerate(waves,1):
        a=w["actual"];tr=w["traces"];c=w["credit"];b=w["bank"];f=w["fact_counts"]
        req(w["wave"]==i and a["physical_ticks"]==240 and a["expected_positions"]==48 and a["scored"]+a["eventless"]==48 and a["scored"]==len(c),"native fixed actual teacher schedule")
        req(len(tr)==24 and len({z["source"]for z in tr})==24 and w["source_rows"]==8 and f["events"]==24*i and f["facts"]==12 and not f["quarantined"],"actual native trace/row capture")
        req(all(z["source"]in a["lessons"]and 0<=z["pos"]<2 and 0<=z["teacher"]<50257 and all(math.isfinite(z[k])for k in ("ratio","scale","norm_ratio","leverage","drift","applied")) and z["norm_ratio"]<=1.500003 for z in c),"actual local credit")
        req(b["active"]<=(48 if d.get("variant")=="dual_trajectory"else 32) and b["refused"]==0,"qualified bank commit or explicit failure")
        crows+=c;wr.append(dict(wave=i,scored=a["scored"],eventless=a["eventless"],native_trace_events=f["events"],native_fact_cells=f["facts"],rows=w["source_rows"],anchor_admitted=b["admitted"],anchor_active=b["active"],rank_max=max([z["rank"]for z in c],default=0),locally_qualified=sum(z["local_qualified"]for z in c),pending_stop=sum(z["pos"]==1 and z["admission"]=="pending"for z in c),pending_content=sum(z["pos"]==0 and z["admission"]=="pending"for z in c),variant_bank={k:v for k,v in b.items()if k in ("primary","alternate","joint_local_episodes","rejected_episodes","missing_eos_or_position","observed_positions")}))
    z=dict(seed=d["seed"],route=d["route"],credit=d["credit"],variant=d.get("variant"),strict_initial=d["strict_initial"],full_schedule=d["full_schedule"],
           physical_ticks=sum(w["actual"]["physical_ticks"]for w in waves)+sum(z["clock"]for q in panels.values()for z in q),native_free_calls=sum(len(q)for q in panels.values()),
           sll_updates=len(crows),waves=wr,panels={k:aggregate(q)for k,q in panels.items()})
    protected=[r for r in crows if r["protected"]]
    z["credit_stats"]=dict(protected_calls=len(protected),mean_leverage=statistics.mean(r["leverage"]for r in protected)if protected else None,
        max_protected_drift=max((r["drift"]for r in protected),default=0.),mean_protected_drift=statistics.mean(r["drift"]for r in protected)if protected else None,
        mean_norm_ratio=statistics.mean(r["norm_ratio"]for r in protected)if protected else None,max_rank=max((r["rank"]for r in crows),default=0))
    return z
def initial_signature(d):
    return [(z["key"],z["clock"],z["exact"],z["actual"]["decision_ids"],[(r["position"],r["feature_sha256"],r["score_f32_sha256"])for r in z["ranks"]])for z in d["panels"]["initial_stock"]]
def summarize(files):
    ds=[json.loads(Path(f).read_text())for f in files];req(ds,"at least one actual complete arm")
    req(len({(d["seed"],d["route"],d["credit"],d.get("variant"))for d in ds})==len(ds),"no duplicate arms")
    for seed in set(d["seed"]for d in ds):
        q=[d for d in ds if d["seed"]==seed]
        req(all(d["pristine"]==q[0]["pristine"]and initial_signature(d)==initial_signature(q[0])for d in q),"exact pristine stock same-seed anchor")
    arms=[check_arm(d)for d in ds]
    first={}
    for seed in set(d["seed"]for d in ds):
        group=[(d,Path(f))for d,f in zip(ds,files)if d["seed"]==seed and d.get("variant")is None and d["route"]in ("context","fact")]
        if not group:continue
        from variant_audit import signature,wave_records
        vals=[signature(wave_records(f)[0])for d,f in group]
        req(all(v==vals[0]for v in vals),"exact common first wave actual physical/credit receipt")
        first[str(seed)]={"arms":len(vals),"exact":len(vals),"receipt_rows":len(vals[0])}
    return dict(first_wave_exact=first,status="NATIVE_RELATION_CROSSOVER_DIAGNOSTIC",release=False,physical_ticks=sum(a["physical_ticks"]for a in arms),native_free_calls=sum(a["native_free_calls"]for a in arms),sll_updates=sum(a["sll_updates"]for a in arms),completed_arms=len(arms),arms=arms)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    o=summarize(a.files);a.out.write_text(json.dumps(o,separators=(",",":"),sort_keys=True,allow_nan=False)+"\n")
    for z in o["arms"]:
        p=z["panels"]["A"+str(len(z["waves"]))]
        print(z["seed"],z["route"],z["credit"],"exact",p["exact"],"/",p["n"],"wr",p["wrapper"]["exact"],"inv",p["inverse"]["exact"],"before",z["strict_initial"],"updates",z["sll_updates"],"anchor",z["waves"][-1]["anchor_active"],"rank",z["credit_stats"]["max_rank"])
