"""Frozen experimental design and independent arithmetic replay from raw arms."""
import numpy as np
from fiber import *

SCOPE="native integrated Flat / engineered CPU fixture / explicit role annotations / shadow only"
MODES=("local","pooled","fixed3")
SCENES={
 "dev0":("scene0 alpha gives beta",1), "dev1":("scene1 beta shows alpha",3),
 "hold0":("scene2 gamma gives delta",1), "hold1":("scene3 delta shows gamma",3)}
def scenes(seed):
    need(seed in DEV+HOLD,"declared owner")
    return ("dev0","dev1") if seed in DEV else ("hold0","hold1")

def pkey(p,i,s):return f"probe:{p}:{i}:{s}"
def cases(seed,source,run):
    """Fit only unlabeled interventions before seeing reference outputs."""
    phase=SCENES[source.source_id][1]
    d={}
    def run_arm(k,a):
        t=run(a)
        if k!="off":match(d["off"],t,a)
        d[k]=t
        return t
    z=run_arm("off",np.zeros((T,W)))
    run_arm("off_repeat",z.action)
    pp={(p,i,s):run_arm(pkey(p,i,s),axis_action(p,i,s)) for p in PHASES for i,s in KEYS}
    vv={p:run_arm(f"mix:{p}",schedule(p,MIX)) for p in PHASES}
    cc=atlas(z,pp,vv)
    target={r:effect(z,run_arm("reference:"+r,source.reference(r,phase))) for r in ROLES}
    plans={r:{m:plan(cc,target[r],m) for m in MODES} for r in ROLES}
    for r in ROLES:
        for m in MODES:run_arm(f"{r}:{m}",action_for(plans[r][m]))
        run_arm(r+":repeat",action_for(plans[r]["local"]))
    for r,other in (ROLES,ROLES[::-1]):
        sw=swap_action(plans[r]["local"],plans[other]["local"])
        if sw is not None:run_arm(r+":swap",sw)
    return {"seed":seed,"source":source.record(),"arms":{k:t.record() for k,t in d.items()}}

def assess(case):
    source=Source.decode(case["source"]); seed=case["seed"]; sid=source.source_id
    need(sid in scenes(seed) and SCENES[sid][0]==source.raw,"frozen source split")
    phase=SCENES[sid][1]
    d={k:Trace.decode(t) for k,t in case["arms"].items()}
    z=d["off"]
    need(z.owner==seed and z.witness==source.witness and z.phase is None,"owner & source receipt")
    seen=set()
    def get(k,a):
        seen.add(k);t=d[k];match(z,t,a);return t
    get("off",np.zeros((T,W)));get("off_repeat",z.action)
    probes={(p,i,s):get(pkey(p,i,s),axis_action(p,i,s)) for p in PHASES for i,s in KEYS}
    val={p:get(f"mix:{p}",schedule(p,MIX)) for p in PHASES}
    charts=atlas(z,probes,val)
    refs={r:get("reference:"+r,source.reference(r,phase)) for r in ROLES}
    targets={r:effect(z,refs[r]) for r in ROLES}
    plans={r:{m:plan(charts,targets[r],m) for m in MODES} for r in ROLES}
    roles={}
    for r,other in (ROLES,ROLES[::-1]):
        aa={m:get(f"{r}:{m}",action_for(plans[r][m])) for m in MODES}
        repeat=get(r+":repeat",aa["local"].action)
        equal=repeat.end==aa["local"].end and all(np.array_equal(repeat.layer(k),aa["local"].layer(k)) for k in SHAPES)
        sw=swap_action(plans[r]["local"],plans[other]["local"])
        wrong=metrics(z,get(r+":swap",sw),targets[r]) if sw is not None else None
        mm={m:metrics(z,t,targets[r]) for m,t in aa.items()}
        ref=rms(targets[r])
        roles[r]={"reference_effect":ref,"reference_full_effect":full_effect(z,refs[r]),
                  "plans":plans[r],"metrics":mm,"wrong":wrong,"repeat_equal":equal,
                  "gate":role_gate(plans[r]["local"],mm["local"],wrong,ref,equal)}
    need(seen==set(d),"no extra undeclared arm")
    separation=rms(targets[ROLES[0]]-targets[ROLES[1]])
    scale=max(rms(x) for x in targets.values())
    distinct=bool(scale>EPS and separation>=CONTRAST*scale and all(rms(x)>EPS for x in targets.values()))
    pair=distinct and all(r["gate"] for r in roles.values())
    row={"seed":seed,"source_id":sid,"witness":source.witness,"root":z.root,"anchor":z.anchor,
         "split":"dev" if seed in DEV else "hold","charts":{str(p):{k:v for k,v in c.items() if k!="C"} for p,c in charts.items()},
         "roles":roles,"reference_separation":separation,"distinct_reference":distinct,"pair_gate":bool(pair),
         "arms":len(d),"ticks":len(d)*T,"tape_sha":pin(case)}
    row["receipt"]=pin(row)
    return row

def verify(raw):
    need(raw["scope"]==SCOPE and raw["schema"]=="rfc25.v1","scope/schema")
    rows=[assess(c) for c in raw["cases"]]
    need([(r["seed"],r["source_id"]) for r in rows]==[(s,c) for s in DEV+HOLD for c in scenes(s)],"complete frozen matrix")
    roots={s:{r["root"] for r in rows if r["seed"]==s} for s in DEV+HOLD}
    need(all(len(v)==1 for v in roots.values()) and len(set.union(*roots.values()))==len(roots),"independent owners")
    ledger=ShadowLedger();ledger_checks={}
    for sid in ("hold0","hold1"):
        cc=[c for c in raw["cases"] if c["source"]["source_id"]==sid]
        source=Source.decode(cc[0]["source"]);rr=[r for r in rows if r["source_id"]==sid]
        pre=ledger.digest()
        try:ledger.admit(source,rr,fault=True)
        except RuntimeError:pass
        need(pre==ledger.digest(),"fault-atomic shadow ledger")
        entered=ledger.admit(source,rr)
        shadow=ledger.lookup(source.witness)
        need((shadow is not None)==entered,"admission")
        ledger_checks[sid]={"admitted":entered,"shadow":shadow}
    # Revocation must immediately remove authorization even after valid admission.
    for sid in ("hold0","hold1"):
        source=Source.decode(next(c["source"] for c in raw["cases"] if c["source"]["source_id"]==sid))
        ledger.revoke(source.witness);need(ledger.lookup(source.witness) is None,"revocation")
        try:ledger.admit(source,[r for r in rows if r["source_id"]==sid])
        except ValueError:pass
        else:raise ValueError("revocation not enforced")
    summary={}
    for split in ("dev","hold"):
        rr=[r for r in rows if r["split"]==split]
        roles=[r for c in rr for r in c["roles"].values()]
        ms=[r for r in roles if r["reference_effect"]>EPS]
        summary[split]={"contexts":len(rr),"arms":sum(r["arms"] for r in rr),"ticks":sum(r["ticks"] for r in rr),
            "rank_by_phase":{str(p):[r["charts"][str(p)]["rank"] for r in rr] for p in PHASES},
            "validated_by_phase":{str(p):sum(r["charts"][str(p)]["validated"] for r in rr) for p in PHASES},
            "reference_nonzero":len(ms),"full_reference_nonzero":sum(r["reference_full_effect"]>EPS for r in roles),
            "role_gates":sum(r["gate"] for r in roles),"pair_gates":sum(r["pair_gate"] for r in rr),
            "repeat_exact":sum(r["repeat_equal"] for r in roles),
            "mean_relative":{m:float(np.mean([r["metrics"][m]["relative"] for r in ms])) if ms else None for m in MODES},
            "mean_cost":{m:float(np.mean([r["metrics"][m]["cost"] for r in ms])) if ms else None for m in MODES}}
    return {"summary":summary,"rows":rows,"ledger":ledger_checks,"runtime_promotion":False}
