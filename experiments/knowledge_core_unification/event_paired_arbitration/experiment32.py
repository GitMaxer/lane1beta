"""RFC32 paired event acquisition and counterfactual arbitration."""
from paired import *
import json

SCHEMA="zano.rfc32.v1"
SCOPE="native integrated Flat / explicit role source / event-matched paired residual transport / counterfactual arbitration / shadow only"

def evaluate(seed,src,prepare,run):
    need(seed in DEV+HOLD and src.source_id==SOURCE_ID and src.raw==SCENE,"declared source and fresh seed")
    addresses={r:Address.from_source(src,r).digest for r in ROLES}
    need(len(set(addresses.values()))==2,"distinct immutable role identities")
    X,A,R,F,V,Q=layout()
    arms={};conditions={};corners={};models={};nodes_by_state={};fit={};side={};event_maps={};pred={};base=None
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
        anchors={i:obtain(s,f"shell_anchor:{i}",schedule(P,X[i])) for i in A}
        need(all(abs(t.trace.cost-DOSE)<=1e-14 for t in anchors.values()),"anchor dose")
        ys=np.stack([effect(z.trace,anchors[i].trace) for i in A])
        fit[s]=RankShell(X,A,ys,{m:model.query(X,m) for m in VARIANTS[1:]})
        side[s]=ProtectedModel(fit[s],[metrics(z.trace,anchors[i].trace,ys[j])["protected"] for j,i in enumerate(A)])
        event_maps[s]=EventMap(fit[s],np.stack([event_vector(z,anchors[i]) for i in A]))
        pred[s]={"event_receipt":pin(event_maps[s].record()),"candidates":fit[s].query(Q),"reserve":fit[s].query(R),"side_candidates":side[s].query(Q),
                 "panel":{st:fit[s].query(v) for st,v in V.items()},"side_panel":{st:side[s].query(v) for st,v in V.items()},
                 "fit_receipt":pin(fit[s].record()),"side_receipt":pin(side[s].record())}
    report={}
    for s in INTERIOR:
        need(prepare(s)==conditions[s],"repeat exact chemical anchor")
        z=arms[s]["off"];refs={r:obtain(s,"reference:"+r,reference_action(src,r)) for r in ROLES}
        targets={r:effect(z.trace,t.trace) for r,t in refs.items()}
        for rr in refs.values():
            need(abs(rr.trace.cost-DOSE)<=1e-14,"same reference dose")
            need(not any(np.array_equal(rr.trace.action,schedule(P,u)) for u in X),"reference distinct from entire shell")
        p=pred[s];allocation=allocate(X,R,Q,p["candidates"],p["reserve"],targets,event_maps[s]);allocation_pin=pin(allocation)
        ai=np.array(allocation["adaptation"],dtype=int);ci=np.array(allocation["certificate"],dtype=int)
        aa=[obtain(s,f"adaptation:{i}",schedule(P,X[i])) for i in ai]
        need(all(abs(t.trace.cost-DOSE)<=1e-14 for t in aa),"adaptation dose")
        ay=np.stack([effect(z.trace,t.trace) for t in aa])
        am=[metrics(z.trace,t.trace,y) for t,y in zip(aa,ay,strict=True)]
        residual=PairedResidual(fit[s],event_maps[s],allocation,ay,np.stack([event_vector(z,t) for t in aa]));res_pin=pin(residual.record())
        queries={k:residual.query(Q,k) for k in PREDICTORS}
        cert_queries={k:residual.query(ci,k) for k in PREDICTORS}
        cert_predictions={k:v["pred"]["rank_trust"] for k,v in cert_queries.items()}
        blind_predictions={k:{st:residual.query(v,k) for st,v in V.items()} for k in PREDICTORS}
        # Disjoint cert outcomes strictly after correction/forecast freeze.
        tt=[obtain(s,f"certificate:{i}",schedule(P,X[i])) for i in ci]
        need(all(abs(t.trace.cost-DOSE)<=1e-14 for t in tt),"certificate dose")
        yy=np.stack([effect(z.trace,t.trace) for t in tt])
        met=[metrics(z.trace,t.trace,y) for t,y in zip(tt,yy,strict=True)]
        certs={k:evidence_rows(X,ci,cert_predictions[k],yy,[v["protected"] for v in met],[v["atp_deficit"] for v in met])
               for k in PREDICTORS}
        # Full evidence baseline has NOT fitted any of the eight observations,
        # so all eight are independent from its original model.
        certs["frozen_full"]=certs["frozen"]+evidence_rows(X,ai,fit[s].query(ai)["pred"]["rank_trust"],ay,
                    [v["protected"] for v in am],[v["atp_deficit"] for v in am])
        need(pin(allocation)==allocation_pin and pin(residual.record())==res_pin,"correction frozen before certificates")
        cert_event_actual=np.stack([event_vector(z,t) for t in tt]);cert_event_match=residual.cert_event_match(cert_event_actual)
        plans={r:{m:choice(queries[PREDICTOR[m]],X,targets[r],m,certs["frozen_full" if m=="frozen_full" else PREDICTOR[m]],p["side_candidates"])
                  for m in MODES if m!="arbitrated"} for r in ROLES}
        for r in ROLES:
            plans[r]["arbitrated"]=arbitrate(queries["frozen"],queries["paired"],cert_queries["frozen"],cert_queries["paired"],
                    X,targets[r],certs["frozen"],certs["paired"],cert_event_match,p["side_candidates"])
            need(not plans[r]["frozen_target"]["permit"] or plans[r]["arbitrated"]["permit"],"baseline preserving permits")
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
        panels={};side_blind={};event_blind={}
        for st,indices in V.items():
            tt=[obtain(s,f"blind:{st}:{i}",schedule(P,X[i])) for i in indices]
            need(all(abs(t.trace.cost-DOSE)<=1e-14 for t in tt),"blind panel dose")
            yy=np.stack([effect(z.trace,t.trace) for t in tt]);panels[st]=yy
            ev=np.stack([event_vector(z,t) for t in tt]);ep=event_maps[s].all[indices]
            event_blind[st]=[{"index":int(i),"error":float(np.linalg.norm(e-f)),"within_radius":bool(np.linalg.norm(e-f)<=event_maps[s].radius)}
                             for i,e,f in zip(indices,ev,ep,strict=True)]
            sp=p["side_panel"][st]
            side_blind[st]=[{"index":int(i),"actual":metrics(z.trace,t.trace,y)["protected"],"pred":float(h),"upper":float(b)}
                           for i,t,y,h,b in zip(indices,tt,yy,sp["pred"],sp["upper"],strict=True)]
        held_rank={r:{k:{st:concordance(old.scores(blind_predictions[k][st],targets[r],"rank_trust"),distances(panels[st],targets[r]))
                        for st in V} for k in PREDICTORS} for r in ROLES}
        blind_validation={k:{st:[err_row(X[i],y,g) for i,y,g in zip(indices,blind_predictions[k][st]["pred"]["rank_trust"],panels[st],strict=True)]
                             for st,indices in V.items()} for k in PREDICTORS}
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
                ii=int(np.where(Q==plans[r][m]["index"])[0][0]);y=effect(z.trace,t.trace)
                forecasts={k:{"forward_absolute":rms(q["pred"]["rank_trust"][ii]-y),
                              "goal_absolute":rms(q["pred"]["rank_trust"][ii]-g),
                              "goal_relative":rms(q["pred"]["rank_trust"][ii]-g)/norm if norm>EPS else None}
                           for k,q in queries.items()}
                result[m]={"forecast_same_action":forecasts,"plan":plans[r][m],"physical":own,"wrong":sw,"repeat_exact":exact,"role_gate":gate,
                           "panel_rank":held_rank[r][plans[r][m]["predictor"]]}
            results[r]={"address":addresses[r],"target_rms":norm,"modes":result}
        need(pin(fit[s].record())==p["fit_receipt"] and pin(side[s].record())==p["side_receipt"] and pin(residual.record())==res_pin and pin(event_maps[s].record())==p["event_receipt"],"fit unchanged after outcomes")
        report[s]={"anchor":conditions[s]["anchor"],"event_distances":models[s].event.tolist(),
                   "fit":fit[s].record(),"fit_receipt":p["fit_receipt"],"protected_fit":side[s].record(),"protected_receipt":p["side_receipt"],
                   "trust_candidates":int(np.count_nonzero(p["candidates"]["trusted"])),
                   "allocation":allocation,"allocation_pin":allocation_pin,"residual_fit":residual.record(),"residual_receipt":res_pin,"certificate":certs,
                   "event_fit":event_maps[s].record(),"event_receipt":p["event_receipt"],
                   "cert_event_match":cert_event_match.tolist(),"cert_event_actual_pin":pin(cert_event_actual.tolist()),
                   "cert_event_errors":np.linalg.norm(cert_event_actual-event_maps[s].all[ci],axis=1).tolist(),"event_blind":event_blind,
                   "target_certificate":{r:{k:[{key:x[key] for key in ("index","qualified","target_residual","target_relevance","target_qualified","protected_qualified")}
                       for x in target_evidence(v,targets[r])] for k,v in certs.items()} for r in ROLES},
                   "blind_validation":blind_validation,"protected_blind":side_blind,
                   "plans_pin":plans_pin,"roles":results,"reference_distinct":distinct,"reference_separation":sep,
                   "pair_gate":{m:bool(distinct and all(results[r]["modes"][m]["role_gate"] for r in ROLES)) for m in MODES}}
    need(all(report[s]["roles"][r]["address"]==addresses[r] for s in INTERIOR for r in ROLES),"identity invariant")
    row={"seed":seed,"root":base["root"],"witness":src.witness,"addresses":addresses,"conditions":conditions,
         "report":report,"arms":sum(len(a) for a in arms.values()),"ticks":T*sum(len(a) for a in arms.values()),
         "shell":{"size":len(X),"anchors":A.tolist(),"reserve":R.tolist(),"fixed_validators":F.tolist(),
                  "blind":{k:v.tolist() for k,v in V.items()},"candidate_count":len(Q),
                  "fixed_geometry_count":int(incidence(X,F,Q).any(axis=0).sum()),"reserve_geometry_count":int(incidence(X,R,Q).any(axis=0).sum())},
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
            ps=[v["modes"][m] for v in roles];physical=[p["physical"] for p in ps]
            strong=[p for p in physical if p["target_rms"]>=DETECT]
            admitted=[p["physical"] for p in ps if p["plan"]["permit"]];plans=[p["plan"] for p in ps]
            # False rejection of actual role-compatible proposal: all nonpermit
            # inherited physical constraints, incl opposite-role response.
            physical_pass=[]
            for p in ps:
                own=p["physical"]
                physical_pass.append(bool(own["target_rms"]>=DETECT and role_gate({"permit":True},own,p["wrong"],own["target_rms"],p["repeat_exact"])))
            rank={}
            for st in ("near","far"):
                rs=[p["panel_rank"][st] for p in ps if p["physical"]["target_rms"]>=DETECT and p["panel_rank"][st]["score"] is not None]
                n=sum(r["pairs"] for r in rs);rank[st]={"pairs":n,"concordance":sum(r["score"]*r["pairs"] for r in rs)/n if n else None}
            total=sum(x["pairs"] for x in rank.values())
            ms[m]={"physical_weighted_all_forced":weighted(physical),"physical_weighted_detectable_forced":weighted(strong),
                   "physical_detectable_n":len(strong),"physical_weighted_permitted":weighted(admitted),"permitted_n":len(admitted),
                   "mean_cost":float(np.mean([p["cost"] for p in physical])),"max_cost_delta":max(abs(p["cost"]-DOSE) for p in physical),
                   "mean_atp_deficit":float(np.mean([p["atp_deficit"] for p in physical])),"mean_protected":float(np.mean([p["protected"] for p in physical])),
                   "repeat_exact":sum(p["repeat_exact"] for p in ps),"permits":len(admitted),"abstentions":len(ps)-len(admitted),
                   "certified_proposals":sum(p["certificate"] for p in plans),"target_certified":sum(p["target_certificate"] for p in plans),
                   "trusted":sum(p["trusted"] for p in plans),"fallbacks":sum(p["forced_fallback"] for p in plans),
                   "pred_pass_nonempty":sum(p["pred_pass_count"]>0 for p in plans),"eligible_nonempty":sum(p["eligible_count"]>0 for p in plans),
                   "pred_pass_selected":sum(p["pred_relative"] is not None and p["pred_relative"]<=PRED_MAX for p in plans),
                   "correction_nonzero":sum(p["correction_rms"]>EPS for p in plans),
                   "switches":sum(p["switched"] for p in plans),"corrected_selected":sum(p["predictor"]=="paired" for p in plans),
                   "arbitration_cert_sites":sum(p.get("arbitration_qualified_sites",0) for p in plans),
                   "arbitration_supported_goals":sum(p.get("arbitration_supported_candidates",0)>0 for p in plans),
                   "physical_pass_nonpermit_constraints":sum(physical_pass),
                   "false_rejection":sum(ok and not p["permit"] for ok,p in zip(physical_pass,plans,strict=True)),
                   "false_acceptance":sum(not ok and p["permit"] for ok,p in zip(physical_pass,plans,strict=True)),
                   "permitted_protected_failures":sum(p["protected"]>PROTECTED_MAX for p in admitted),
                   "role_gates":sum(p["role_gate"] for p in ps),"pair_gates":sum(st["pair_gate"][m] for st in states),
                   "blind_rank":rank,"blind_rank_pooled":sum(v["concordance"]*v["pairs"] for v in rank.values() if v["pairs"])/total if total else None,
                   "same_action_forward_weighted":{k:weighted([{"target_rms":p["physical"]["grounded_effect"],"absolute":p["forecast_same_action"][k]["forward_absolute"]} for p in ps]) for k in PREDICTORS}}
        validation={}
        for k in PREDICTORS:
            cert=[v for st in states for v in st["certificate"][k]]
            blind=[v for st in states for group in st["blind_validation"][k].values() for v in group]
            target=[v for st in states for r in ROLES for v in st["target_certificate"][r][k]]
            validation[k]={"certificate_weighted":weighted(cert),"certificate_pass":sum(v["qualified"] for v in cert),"certificate_total":len(cert),
                           "target_qualified_pairs":sum(v["target_qualified"] for v in target),"role_validator_pairs":len(target),
                           "blind_weighted":weighted(blind),"blind_pass":sum(v["qualified"] for v in blind),"blind_total":len(blind)}
        blind=[v for st in states for group in st["protected_blind"].values() for v in group]
        side={"rmse":rms([v["pred"]-v["actual"] for v in blind]),"upper_underestimates":sum(v["upper"]<v["actual"] for v in blind),
              "proxy_safe":sum(v["upper"]<=PROTECTED_MAX for v in blind),"actual_safe":sum(v["actual"]<=PROTECTED_MAX for v in blind),
              "false_safe":sum(v["upper"]<=PROTECTED_MAX<v["actual"] for v in blind),"false_unsafe":sum(v["actual"]<=PROTECTED_MAX<v["upper"] for v in blind),"total":len(blind)}
        acq={"adaptation_arms":sum(len(st["allocation"]["adaptation"]) for st in states),
             "certificate_arms":sum(len(st["allocation"]["certificate"]) for st in states),
             "shortlist_total":len(roles)*SHORTLIST,"cert_shortlist_covered":sum(sum(st["allocation"]["cert_shortlist_covered"].values()) for st in states),
             "joint_shortlist_covered":sum(sum(st["allocation"]["joint_shortlist_covered"].values()) for st in states),
             "certificate_supported":sum(st["allocation"]["certificate_supported"] for st in states),
             "pairs":sum(len(st["residual_fit"]["pairs"]) for st in states),
             "event_matched_pairs":sum(p["event_match"] for st in states for p in st["residual_fit"]["pairs"]),
             "reciprocal_verified_pairs":sum(p["accepted"] for st in states for p in st["residual_fit"]["pairs"]),
             "cert_event_matched_pairs":sum(sum(sum(v) for v in st["cert_event_match"]) for st in states),
             "event_oof_rms":rms([v for st in states for v in st["event_fit"]["oof_errors"]]),
             "event_blind_rms":rms([v["error"] for st in states for group in st["event_blind"].values() for v in group]),
             "event_blind_within_radius":sum(v["within_radius"] for st in states for group in st["event_blind"].values() for v in group),
             "event_blind_total":sum(len(group) for st in states for group in st["event_blind"].values())}
        summary[split]={"owners":len(rr),"contexts":len(states),"roles":len(roles),"weak_roles":sum(v["target_rms"]<DETECT for v in roles),
                        "models":ms,"validation":validation,"protected_blind":side,"acquisition":acq}
    return summary

def research_decision(summary):
    h=summary["hold"];ms=h["models"];a,b,c,k,p,e=(ms[m] for m in MODES)
    def contrast(x,y):
        return {"physical_gain_all_forced":gain(x["physical_weighted_all_forced"],y["physical_weighted_all_forced"]),
                "physical_gain_detectable_forced":gain(x["physical_weighted_detectable_forced"],y["physical_weighted_detectable_forced"]),
                "permit_delta":x["permits"]-y["permits"],"role_gate_delta":x["role_gates"]-y["role_gates"],
                "pair_gate_delta":x["pair_gates"]-y["pair_gates"],"false_acceptance_delta":x["false_acceptance"]-y["false_acceptance"]}
    def noninferior(z):
        return all(z[k] is not None and z[k]>=-.05 for k in ("physical_gain_all_forced","physical_gain_detectable_forced"))
    vs={m:contrast(e,ms[m]) for m in MODES if m!="arbitrated"}
    val=h["validation"]
    diag={"independent_certificate_gain":gain(val["paired"]["certificate_weighted"],val["frozen"]["certificate_weighted"]),
          "blind_forward_gain":gain(val["paired"]["blind_weighted"],val["frozen"]["blind_weighted"]),
          "same_frozen_action_forward_gain":gain(b["same_action_forward_weighted"]["paired"],b["same_action_forward_weighted"]["frozen"]),
          "reciprocal_verified_pairs":h["acquisition"]["reciprocal_verified_pairs"],"switches":e["switches"]}
    diag["forecast_gate"]=bool(diag["reciprocal_verified_pairs"]>0 and diag["independent_certificate_gain"] is not None and diag["independent_certificate_gain"]>=.05
                               and diag["blind_forward_gain"] is not None and diag["blind_forward_gain"]>=-.05
                               and diag["same_frozen_action_forward_gain"] is not None and diag["same_frozen_action_forward_gain"]>=-.05)
    integrity=all(m["repeat_exact"]==h["roles"] and m["max_cost_delta"]<=1e-14 for m in ms.values())
    gate=bool(integrity and diag["forecast_gate"] and e["switches"]>0 and all(noninferior(vs[m]) for m in ("frozen_rank","frozen_target","frozen_full"))
              and all(vs[m]["role_gate_delta"]>0 for m in ("frozen_rank","frozen_target","frozen_full"))
              and e["role_gates"]>=2 and e["pair_gates"]>=1 and e["false_acceptance"]==0 and e["permitted_protected_failures"]==0
              and e["physical_detectable_n"]>=h["roles"]//2 and e["mean_atp_deficit"]<=a["mean_atp_deficit"]+.001)
    return {"arbitration_vs":vs,"paired_forecast":diag,"primary_gate":gate,"integrity":integrity,"runtime_promotion":False}

def shadow(rows):
    for r in rows:need(r["receipt"]==pin({k:v for k,v in r.items() if k!="receipt"}),"row receipt")
    eligible=[r for r in rows if r["seed"] in HOLD and all(v["pair_gate"]["arbitrated"] for v in r["report"].values())]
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
    return {"summary":summary,"decision":research_decision(summary),"rows":rows,"shadow":shadow(rows),
            "arms":sum(r["arms"] for r in rows),"ticks":sum(r["ticks"] for r in rows),"runtime_promotion":False}
