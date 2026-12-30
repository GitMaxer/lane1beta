"""Frozen prospective native matrix, held panel ranking, raw replay."""
from ranking import *
import json

SCHEMA="zano.rfc28.v1"
SCOPE="native integrated Flat / explicit role source / shell rank calibration / same-dose trust region / shadow only"

def evaluate(seed,src,prepare,run):
    need(seed in DEV+HOLD and src.source_id==SOURCE_ID and src.raw==SCENE,"declared source and fresh seed")
    addresses={r:Address.from_source(src,r).digest for r in ROLES}
    need(len(set(addresses.values()))==2,"distinct immutable role identities")
    X,A,V,Q=shell()
    arms={};conditions={};corners={};models={};nodes_by_state={};fit={};pred={};base=None
    def obtain(s,k,a):
        aa=arms[s];need(k not in aa,"unique arm")
        t=run(s,k,a);tr=t.trace;cond=conditions[s]
        need(tr.owner==seed and tr.root==cond["root"] and tr.anchor==cond["anchor"]
             and tr.witness==src.witness and tr.ticks[0]==cond["start"]+1,"owner source anchor clock")
        tape_match(t if k=="off" else aa["off"],t,a)
        aa[k]=t;return t
    actions=action_rows()
    # Entire fit before any panel or role reference. Shell coordinates fixed,
    # and disjoint from separate six target-state probes and other arms.
    for s in STATES:
        cond=prepare(s)
        if base is None:base=cond
        state_receipt(cond,base,s)
        need(cond["witness"]==src.witness and cond["anchor"] not in [r["anchor"] for r in conditions.values()],"distinct physical state")
        conditions[s]=cond;arms[s]={}
        z=obtain(s,"off",np.zeros((T,W)));zr=obtain(s,"off_repeat",z.trace.action)
        need(exact_repeat(z,zr),"exact OFF repeat")
        keys=tuple(actions) if s in CORNERS else SPARSE
        nodes={k:obtain(s,k,actions[k]) for k in keys};nodes_by_state[s]=nodes
        if s in CORNERS:corners[s]=Corner(z,nodes);continue
        U=np.stack([node_u(nodes[k],P) for k in SPARSE]);Y=np.stack([effect(z.trace,nodes[k].trace) for k in SPARSE])
        E=np.array([[event_distance(nodes[k],nodes_by_state[c][k],P) for c in CORNERS] for k in SPARSE])
        model=Transport(STATES[s],list(corners.values()),U,Y,E);models[s]=model
        need(all(np.array_equal(model.query(np.zeros((1,D)),m),np.zeros((1,Y.shape[1]))) for m in VARIANTS[1:]),"prior OFF")
        anchors=[obtain(s,f"shell_anchor:{i}",schedule(P,X[i])) for i in A]
        need(all(abs(t.trace.cost-DOSE)<=1e-14 for t in anchors),"anchor dose")
        ys=np.stack([effect(z.trace,t.trace) for t in anchors])
        fit[s]=RankShell(X,A,ys,{m:model.query(X,m) for m in VARIANTS[1:]})
        pred[s]={"candidates":fit[s].query(Q),"panel":fit[s].query(V),"fit_receipt":pin(fit[s].record())}
    # Independent panel, used for evaluation/certificate only. Its measured
    # effects never enter the cross-fit model, inverse ranking or trust scores.
    panels={};certs={}
    for s in INTERIOR:
        need(prepare(s)==conditions[s],"repeat exact chemical anchor")
        z=arms[s]["off"]
        vv=[obtain(s,f"panel:{i}",schedule(P,X[i])) for i in V]
        need(all(abs(t.trace.cost-DOSE)<=1e-14 for t in vv),"panel dose")
        panels[s]=np.stack([effect(z.trace,t.trace) for t in vv])
        certs[s]={m:[err_row(X[i],y,g) for i,y,g in zip(V,pred[s]["panel"]["pred"][m],panels[s],strict=True)] for m in MODES}
        need(pin(fit[s].record())==pred[s]["fit_receipt"],"fit unchanged")
    report={}
    for s in INTERIOR:
        need(prepare(s)==conditions[s],"repeat exact target anchor")
        z=arms[s]["off"];refs={r:obtain(s,"reference:"+r,reference_action(src,r)) for r in ROLES}
        targets={r:effect(z.trace,t.trace) for r,t in refs.items()}
        for rr in refs.values():
            need(abs(rr.trace.cost-DOSE)<=1e-14,"same reference dose")
            need(not any(np.array_equal(rr.trace.action,schedule(P,u)) for u in X),"reference distinct from entire shell")
        plans={r:{m:choose(pred[s]["candidates"],X,targets[r],m,certs[s][m]) for m in MODES} for r in ROLES}
        held_rank={r:{m:concordance(scores(pred[s]["panel"],targets[r],m),distances(panels[s],targets[r])) for m in MODES} for r in ROLES}
        measured={m:{} for m in MODES}
        for m in MODES:
            for r in ROLES:
                q=plans[r][m];a=schedule(P,q["u"])
                need(q["index"] in Q and not any(np.array_equal(a,v.trace.action) for v in refs.values()),"novel inverse program")
                t=obtain(s,f"{r}:{m}",a);rep=obtain(s,f"{r}:{m}:repeat",a)
                need(abs(t.trace.cost-DOSE)<=1e-14,"equal dose")
                measured[m][r]=(t,exact_repeat(t,rep))
        results={};sep=rms(targets[ROLES[0]]-targets[ROLES[1]])
        distinct=bool(min(rms(g) for g in targets.values())>=DETECT and sep>=CONTRAST*max(rms(g) for g in targets.values()))
        for r,other in (ROLES,ROLES[::-1]):
            g=targets[r];norm=rms(g);result={}
            for m in MODES:
                t,exact=measured[m][r];wrong,_=measured[m][other]
                own=metrics(z.trace,t.trace,g);own.update({"absolute":rms(effect(z.trace,t.trace)-g),"target_rms":norm})
                sw=metrics(z.trace,wrong.trace,g)
                gate=bool(norm>=DETECT and role_gate(plans[r][m],own,sw,norm,exact))
                result[m]={"plan":plans[r][m],"physical":own,"wrong":sw,"repeat_exact":exact,"role_gate":gate,
                           "panel_rank":held_rank[r][m]}
            results[r]={"address":addresses[r],"target_rms":norm,"modes":result}
        need(pin(fit[s].record())==pred[s]["fit_receipt"],"fit unchanged after role evaluation")
        report[s]={"anchor":conditions[s]["anchor"],"event_distances":models[s].event.tolist(),
                   "fit":fit[s].record(),"fit_receipt":pred[s]["fit_receipt"],
                   "trust_candidates":int(np.count_nonzero(pred[s]["candidates"]["trusted"])),
                   "trust_panel":int(np.count_nonzero(pred[s]["panel"]["trusted"])),
                   "validation":certs[s],"roles":results,"reference_distinct":distinct,"reference_separation":sep,
                   "pair_gate":{m:bool(distinct and all(results[r]["modes"][m]["role_gate"] for r in ROLES)) for m in MODES}}
    need(all(report[s]["roles"][r]["address"]==addresses[r] for s in INTERIOR for r in ROLES),"identity invariant")
    row={"seed":seed,"root":base["root"],"witness":src.witness,"addresses":addresses,"conditions":conditions,
         "report":report,"arms":sum(len(a) for a in arms.values()),"ticks":T*sum(len(a) for a in arms.values()),
         "shell":{"size":len(X),"anchor_indices":A.tolist(),"panel_indices":V.tolist(),"candidate_count":len(Q)},
         "runtime_promotion":False}
    return row,arms

def collect(seed,src,prepare,run):
    row,arms=evaluate(seed,src,prepare,lambda s,k,a:run(a))
    return {"seed":seed,"source":src.record(),"conditions":row["conditions"],
            "arms":{s:{k:t.record() for k,t in aa.items()} for s,aa in arms.items()}}

def assess(raw):
    src=Source.decode(raw["source"]);seed=raw["seed"];seen=set()
    rng=np.random.default_rng(seed*31+src.tokens[0]);base=rng.uniform(.44,.56,(T,W))
    base[:4]+=.04*src.q/np.max(np.abs(src.q));base[4:]=.50
    def load(s,k,a):
        need((s,k) not in seen and k in raw["arms"][s],"complete arms")
        seen.add((s,k));t=ThresholdTape.decode(raw["arms"][s][k])
        need(np.array_equal(t.trace.layer("input"),(base+t.trace.action).astype(np.float32).astype(float)),"exact source baseline")
        return t
    need(set(raw["conditions"])==set(STATES)==set(raw["arms"]),"complete declared states")
    row,_=evaluate(seed,src,lambda s:raw["conditions"][s],load)
    need(seen=={(s,k) for s,v in raw["arms"].items() for k in v},"no extra arm")
    row["raw_pin"]=pin(raw);row["receipt"]=pin(row)
    return row

def summarize(rows):
    summary={}
    for split,seeds in (("dev",DEV),("hold",HOLD)):
        rr=[r for r in rows if r["seed"] in seeds]
        states=[v for r in rr for v in r["report"].values()]
        roles=[v for st in states for v in st["roles"].values()]
        ms={}
        for m in MODES:
            va=[v for st in states for v in st["validation"][m]]
            ps=[v["modes"][m] for v in roles];physical=[p["physical"] for p in ps]
            strong=[p for p in physical if p["target_rms"]>=DETECT]
            ranks=[p["panel_rank"] for p in ps if p["panel_rank"]["score"] is not None and p["physical"]["target_rms"]>=DETECT]
            n=sum(r["pairs"] for r in ranks)
            ms[m]={"validation_weighted":weighted(va),"validation_pass":sum(v["qualified"] for v in va),"validation_total":len(va),
                   "panel_rank_concordance":sum(r["score"]*r["pairs"] for r in ranks)/n if n else None,
                   "panel_rank_targets":len(ranks),"panel_rank_pairs":n,
                   "physical_weighted_all":weighted(physical),"physical_weighted_detectable":weighted(strong),"physical_detectable_n":len(strong),
                   "physical_mean_relative_detectable":float(np.mean([p["relative"] for p in strong])) if strong else None,
                   "physical_mean_abs_all":float(np.mean([p["absolute"] for p in physical])),
                   "mean_cost":float(np.mean([p["cost"] for p in physical])),"max_cost_delta":max(abs(p["cost"]-DOSE) for p in physical),
                   "mean_atp_deficit":float(np.mean([p["atp_deficit"] for p in physical])),
                   "mean_protected":float(np.mean([p["protected"] for p in physical])),
                   "repeat_exact":sum(p["repeat_exact"] for p in ps),"permits":sum(p["plan"]["permit"] for p in ps),
                   "certificate":sum(p["plan"]["certificate"] for p in ps),"trusted":sum(p["plan"]["trusted"] for p in ps),
                   "role_gates":sum(p["role_gate"] for p in ps),"pair_gates":sum(st["pair_gate"][m] for st in states)}
        summary[split]={"owners":len(rr),"contexts":len(states),"roles":len(roles),
                        "weak_roles":sum(v["target_rms"]<DETECT for v in roles),"models":ms,
                        "forward_variants":{m:sum(st["fit"]["forward_variant"]==m for st in states) for m in VARIANTS},
                        "rank_variants":{m:sum(st["fit"]["rank_variant"]==m for st in states) for m in VARIANTS}}
    return summary

def research_decision(summary):
    h=summary["hold"];e=h["models"]["rank_trust"]
    def compare(other):
        g={k:gain(e[k],other[k]) for k in ("physical_weighted_all","physical_weighted_detectable")}
        a,b=e["panel_rank_concordance"],other["panel_rank_concordance"]
        g["panel_rank_delta"]=float(a-b) if a is not None and b is not None else None
        g["gate"]=bool(g["panel_rank_delta"] is not None and g["panel_rank_delta"]>=.10
            and all(g[k] is not None and g[k]>=.10 for k in ("physical_weighted_all","physical_weighted_detectable"))
            and e["physical_detectable_n"]>=h["roles"]//2 and e["panel_rank_targets"]>=h["roles"]//2
            and e["role_gates"]>=other["role_gates"] and e["repeat_exact"]==h["roles"]
            and e["trusted"]==h["roles"] and e["mean_atp_deficit"]<=other["mean_atp_deficit"]+.001
            and e["max_cost_delta"]<=1e-14 and other["max_cost_delta"]<=1e-14)
        return g
    return {"vs_equal_probe_forward":compare(h["models"]["shell_forward"]),
            "vs_equal_probe_rank":compare(h["models"]["shell_rank"]),
            "vs_bilinear":compare(h["models"]["bilinear"]),"runtime_promotion":False}

def shadow(rows):
    eligible=[r for r in rows if r["seed"] in HOLD and all(v["pair_gate"]["rank_trust"] for v in r["report"].values())]
    for r in rows:need(r["receipt"]==pin({k:v for k,v in r.items() if k!="receipt"}),"row receipt")
    if len(eligible)<2:return {}
    need(len({r["root"] for r in eligible})==len(eligible) and len({r["witness"] for r in eligible})==1,"independent source")
    return {"addresses":eligible[0]["addresses"],"evidence":[r["receipt"] for r in eligible],"runtime_authority":False}

def verify(raw):
    need(raw["schema"]==SCHEMA and raw["scope"]==SCOPE,"schema scope")
    rows=[assess(r) for r in raw["owners"]]
    need([r["seed"] for r in rows]==list(DEV+HOLD) and len({r["root"] for r in rows})==len(rows),"independent fresh owners")
    need(len({pin(r["addresses"]) for r in rows})==1,"identity across owners")
    summary=summarize(rows)
    return {"summary":summary,"decision":research_decision(summary),"rows":rows,"shadow":shadow(rows),
            "arms":sum(r["arms"] for r in rows),"ticks":sum(r["ticks"] for r in rows),"runtime_promotion":False}
