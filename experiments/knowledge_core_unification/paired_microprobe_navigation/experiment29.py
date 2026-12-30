"""RFC29 prospective paired / maximin ablation, blind panel, raw replay."""
from navigation import *
import json

SCHEMA="zano.rfc29.v1"
SCOPE="native integrated Flat / explicit role source / paired microprobe calibration / evidence-covered navigation / shadow only"

def evaluate(seed,src,prepare,run):
    need(seed in DEV+HOLD and src.source_id==SOURCE_ID and src.raw==SCENE,"declared source and fresh seed")
    addresses={r:Address.from_source(src,r).digest for r in ROLES}
    need(len(set(addresses.values()))==2,"distinct immutable role identities")
    X,A,C,V,Q,pairs=layout();union=sorted(set(A['maximin'])|set(A['paired']))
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
        anchors={i:obtain(s,f"shell_anchor:{i}",schedule(P,X[i])) for i in union}
        need(all(abs(t.trace.cost-DOSE)<=1e-14 for t in anchors.values()),"anchor dose")
        fit[s]={layout_name:RankShell(X,idx,np.stack([effect(z.trace,anchors[i].trace) for i in idx]),
                    {m:model.query(X,m) for m in VARIANTS[1:]}) for layout_name,idx in A.items()}
        pred[s]={k:{"candidates":f.query(Q),"certificate":f.query(C),
                    "panel":{st:f.query(v) for st,v in V.items()},"fit_receipt":pin(f.record())}
                 for k,f in fit[s].items()}
    # Certificate measurements may constrain selection, never fit or score.
    # Ranking panel effects remain blind until every inverse proposal is fixed.
    certs={}
    for s in INTERIOR:
        need(prepare(s)==conditions[s],"repeat exact chemical anchor")
        z=arms[s]["off"]
        tt=[obtain(s,f"certificate:{i}",schedule(P,X[i])) for i in C]
        need(all(abs(t.trace.cost-DOSE)<=1e-14 for t in tt),"certificate dose")
        yy=np.stack([effect(z.trace,t.trace) for t in tt])
        certs[s]={k:[err_row(X[i],y,g) for i,y,g in zip(C,p["certificate"]["pred"]["rank_trust"],yy,strict=True)]
                  for k,p in pred[s].items()}
        need(all(pin(f.record())==pred[s][k]["fit_receipt"] for k,f in fit[s].items()),"fit unchanged")
    report={}
    for s in INTERIOR:
        need(prepare(s)==conditions[s],"repeat exact target anchor")
        z=arms[s]["off"];refs={r:obtain(s,"reference:"+r,reference_action(src,r)) for r in ROLES}
        targets={r:effect(z.trace,t.trace) for r,t in refs.items()}
        for rr in refs.values():
            need(abs(rr.trace.cost-DOSE)<=1e-14,"same reference dose")
            need(not any(np.array_equal(rr.trace.action,schedule(P,u)) for u in X),"reference distinct from entire shell")
        plans={r:{m:choose(pred[s][MODE_LAYOUT[m]]["candidates"],X,targets[r],m,certs[s][MODE_LAYOUT[m]]) for m in MODES} for r in ROLES}
        plans_pin=pin(plans)
        measured={m:{} for m in MODES}
        for m in MODES:
            for r in ROLES:
                q=plans[r][m];a=schedule(P,q["u"])
                need(q["index"] in Q and not any(np.array_equal(a,v.trace.action) for v in refs.values()),"novel inverse program")
                t=obtain(s,f"{r}:{m}",a);rep=obtain(s,f"{r}:{m}:repeat",a)
                need(abs(t.trace.cost-DOSE)<=1e-14,"equal dose")
                measured[m][r]=(t,exact_repeat(t,rep))
        # Strictly after all plans and physical inverse trials in this state.
        panels={}
        for st,indices in V.items():
            tt=[obtain(s,f"blind:{st}:{i}",schedule(P,X[i])) for i in indices]
            need(all(abs(t.trace.cost-DOSE)<=1e-14 for t in tt),"blind panel dose")
            panels[st]=np.stack([effect(z.trace,t.trace) for t in tt])
        held_rank={r:{k:{st:concordance(old.scores(p["panel"][st],targets[r],"rank_trust"),distances(panels[st],targets[r]))
                          for st in V} for k,p in pred[s].items()} for r in ROLES}
        blind_validation={k:{st:[err_row(X[i],y,g) for i,y,g in zip(indices,p["panel"][st]["pred"]["rank_trust"],panels[st],strict=True)]
                             for st,indices in V.items()} for k,p in pred[s].items()}
        need(pin(plans)==plans_pin,"plans unchanged after blind panel")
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
                           "panel_rank":held_rank[r][MODE_LAYOUT[m]]}
            results[r]={"address":addresses[r],"target_rms":norm,"modes":result}
        need(all(pin(f.record())==pred[s][k]["fit_receipt"] for k,f in fit[s].items()),"fit unchanged after role evaluation")
        report[s]={"anchor":conditions[s]["anchor"],"event_distances":models[s].event.tolist(),
                   "fit":{k:f.record() for k,f in fit[s].items()},
                   "fit_receipt":{k:p["fit_receipt"] for k,p in pred[s].items()},
                   "trust_candidates":{k:int(np.count_nonzero(p["candidates"]["trusted"])) for k,p in pred[s].items()},
                   "certificate":certs[s],"blind_validation":blind_validation,
                   "coverage":{k:coverage(X,Q,C,v) for k,v in certs[s].items()},
                   "plans_pin":plans_pin,"roles":results,"reference_distinct":distinct,"reference_separation":sep,
                   "pair_gate":{m:bool(distinct and all(results[r]["modes"][m]["role_gate"] for r in ROLES)) for m in MODES}}
    need(all(report[s]["roles"][r]["address"]==addresses[r] for s in INTERIOR for r in ROLES),"identity invariant")
    row={"seed":seed,"root":base["root"],"witness":src.witness,"addresses":addresses,"conditions":conditions,
         "report":report,"arms":sum(len(a) for a in arms.values()),"ticks":T*sum(len(a) for a in arms.values()),
         "shell":{"size":len(X),"anchors":{k:v.tolist() for k,v in A.items()},"union":len(union),
                  "certificate":C.tolist(),"blind":{k:v.tolist() for k,v in V.items()},"pairs":[list(v) for v in pairs],
                  "candidate_count":len(Q),"support":{k:support(X,v,Q) for k,v in A.items()}},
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
            k=MODE_LAYOUT[m]
            va=[v for st in states for v in st["certificate"][k]]
            ps=[v["modes"][m] for v in roles];physical=[p["physical"] for p in ps]
            strong=[p for p in physical if p["target_rms"]>=DETECT]
            admitted=[p["physical"] for p in ps if p["plan"]["permit"]]
            ranks={}
            for st in ("near","far"):
                r=[p["panel_rank"][st] for p in ps if p["panel_rank"][st]["score"] is not None and p["physical"]["target_rms"]>=DETECT]
                n=sum(v["pairs"] for v in r)
                ranks[st]={"concordance":sum(v["score"]*v["pairs"] for v in r)/n if n else None,"pairs":n,"targets":len(r)}
            n=sum(v["pairs"] for v in ranks.values())
            rank=sum(v["concordance"]*v["pairs"] for v in ranks.values() if v["pairs"])/n if n else None
            cov=[st["coverage"][k] for st in states]
            counts={field:sum(v[field] for v in cov) for field in ("candidate_count","geometric_count","qualified_count")}
            ms[m]={"certificate_weighted":weighted(va),"certificate_pass":sum(v["qualified"] for v in va),"certificate_total":len(va),
                   "coverage":{**counts,"geometric_fraction":counts["geometric_count"]/counts["candidate_count"],
                               "qualified_fraction":counts["qualified_count"]/counts["candidate_count"],
                               "contexts_qualified_quota":sum(v["qualified_fraction"]>=MIN_QUALIFIED_COVERAGE for v in cov)},
                   "blind_weighted":{st:weighted([v for s in states for v in s["blind_validation"][k][st]]) for st in ("near","far")},
                   "blind_rank":ranks,"blind_rank_pooled":rank,
                   "physical_weighted_all_forced":weighted(physical),"physical_weighted_detectable_forced":weighted(strong),
                   "physical_detectable_n":len(strong),"physical_weighted_permitted":weighted(admitted),"permitted_n":len(admitted),
                   "mean_cost":float(np.mean([p["cost"] for p in physical])),"max_cost_delta":max(abs(p["cost"]-DOSE) for p in physical),
                   "mean_atp_deficit":float(np.mean([p["atp_deficit"] for p in physical])),"mean_protected":float(np.mean([p["protected"] for p in physical])),
                   "repeat_exact":sum(p["repeat_exact"] for p in ps),"permits":len(admitted),"abstentions":len(ps)-len(admitted),
                   "certified_proposals":sum(p["plan"]["certificate"] for p in ps),"trusted_proposals":sum(p["plan"]["trusted"] for p in ps),
                   "forced_fallbacks":sum(p["plan"]["forced_fallback"] for p in ps),
                   "role_gates":sum(p["role_gate"] for p in ps),"pair_gates":sum(st["pair_gate"][m] for st in states)}
        summary[split]={"owners":len(rr),"contexts":len(states),"roles":len(roles),"weak_roles":sum(v["target_rms"]<DETECT for v in roles),"models":ms}
    return summary

def research_decision(summary,geometry):
    h=summary["hold"];ms=h["models"]
    a,b,c,d=(ms[m] for m in MODES)
    def contrast(x,y):
        return {"physical_gain_all_forced":gain(x["physical_weighted_all_forced"],y["physical_weighted_all_forced"]),
                "physical_gain_detectable_forced":gain(x["physical_weighted_detectable_forced"],y["physical_weighted_detectable_forced"]),
                "blind_rank_delta":x["blind_rank_pooled"]-y["blind_rank_pooled"] if None not in (x["blind_rank_pooled"],y["blind_rank_pooled"]) else None,
                "permit_delta":x["permits"]-y["permits"],"role_gate_delta":x["role_gates"]-y["role_gates"],
                "pair_gate_delta":x["pair_gates"]-y["pair_gates"]}
    loc=contrast(c,a);nav=contrast(d,c);overall=contrast(d,a);paired_vs_max=contrast(d,b)
    def noninferior(z):
        return all(z[k] is not None and z[k]>=-.05 for k in ("physical_gain_all_forced","physical_gain_detectable_forced"))
    gap=1-geometry["paired"]["median_gap"]/geometry["maximin"]["median_gap"]
    loc["support_gap_reduction"]=gap
    loc["gate"]=bool(gap>=.50 and loc["blind_rank_delta"] is not None and loc["blind_rank_delta"]>=.05 and noninferior(loc)
                     and c["physical_detectable_n"]>=h["roles"]//2
                     and all(c["blind_rank"][st]["targets"]>=h["roles"]//2 for st in ("near","far")))
    nav["gate"]=bool(d["coverage"]["geometric_fraction"]>=MIN_GEOMETRY_COVERAGE and d["coverage"]["qualified_fraction"]>=MIN_QUALIFIED_COVERAGE
                     and d["coverage"]["contexts_qualified_quota"]>=h["contexts"]//2
                     and nav["permit_delta"]>0 and nav["role_gate_delta"]>0 and d["role_gates"]>=2 and d["pair_gates"]>=1 and noninferior(nav))
    integrity=all(m["repeat_exact"]==h["roles"] and m["max_cost_delta"]<=1e-14 for m in ms.values())
    overall["gate"]=bool(loc["gate"] and nav["gate"] and integrity and noninferior(overall) and overall["role_gate_delta"]>0
                         and d["mean_atp_deficit"]<=a["mean_atp_deficit"]+.001)
    return {"locality_paired_vs_maximin":loc,"navigation_paired_covered_vs_rank":nav,"paired_covered_vs_maximin_covered":paired_vs_max,
            "primary_overall":overall,"integrity":integrity,"runtime_promotion":False}

def shadow(rows):
    for r in rows:need(r["receipt"]==pin({k:v for k,v in r.items() if k!="receipt"}),"row receipt")
    eligible=[r for r in rows if r["seed"] in HOLD and all(v["pair_gate"]["paired_covered"] for v in r["report"].values())]
    if len(eligible)<2:return {}
    need(len({r["root"] for r in eligible})==len(eligible) and len({r["witness"] for r in eligible})==1,"independent source")
    return {"addresses":eligible[0]["addresses"],"evidence":[r["receipt"] for r in eligible],"runtime_authority":False}

def verify(raw):
    need(raw["schema"]==SCHEMA and raw["scope"]==SCOPE,"schema scope")
    rows=[assess(r) for r in raw["owners"]]
    need([r["seed"] for r in rows]==list(DEV+HOLD) and len({r["root"] for r in rows})==len(rows),"independent fresh owners")
    need(len({pin(r["addresses"]) for r in rows})==1,"identity across owners")
    need(len({pin(r["shell"]) for r in rows})==1,"identical frozen layout")
    summary=summarize(rows)
    return {"summary":summary,"decision":research_decision(summary,rows[0]["shell"]["support"]),"rows":rows,"shadow":shadow(rows),
            "arms":sum(r["arms"] for r in rows),"ticks":sum(r["ticks"] for r in rows),"runtime_promotion":False}
