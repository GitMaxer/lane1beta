"""Frozen RFC26 prospective physical experiment, raw receipt replay."""
from morphogenesis import *

SCOPE="native integrated Flat / engineered CPU fixture / explicit role annotations / threshold comparator / shadow only"
SCHEMA="rfc26.v1"
GATED=("adaptive","fixed")
SWAP_REPRESENTATION_DIFFERENCES=[]

def evaluate(seed,source,run):
    sid=source.source_id
    need(sid in contexts(seed) and SCENES26[sid][0]==source.raw,"frozen source split")
    root=None;arms={}
    def obtain(k,a):
        nonlocal root
        need(k not in arms,"unique arm")
        t=run(k,a)
        if root is None:
            need(k=="off" and t.trace.owner==seed and t.trace.witness==source.witness and t.trace.phase is None,"exact owner & source")
            root=t
        if not np.array_equal(a,t.trace.action):
            # Diagnostic only, explicit cross-environment normalized-swap
            # rounding check. Historical original strict verify unchanged.
            need(k.endswith(":swap") and a.shape==t.trace.action.shape,"non-swap program mismatch")
            delta=float(np.max(np.abs(a-t.trace.action)))
            need(delta<=1e-14 and np.array_equal(a!=0,t.trace.action!=0),"swap direction or dose changed")
            rng=np.random.default_rng(seed*31+source.tokens[0]);base=rng.uniform(.44,.56,(T,W))
            base[:GOAL_T]+=.04*source.q/np.max(np.abs(source.q));base[GOAL_T:]=.50
            candidate=(base+a).astype(np.float32).astype(np.float64)
            observed=t.trace.layer("input")
            need(np.array_equal(candidate,observed),"actual represented FP32 sensory input differs")
            SWAP_REPRESENTATION_DIFFERENCES.append({"seed":seed,"sid":sid,"arm":k,"max_action_delta":delta,
                "same_physical_input":True})
            a=t.trace.action
        tape_match(root,t,a)
        arms[k]=t
        return t
    z=obtain("off",np.zeros((T,W)));obtain("off_repeat",z.trace.action)
    all_catalogues={}; all_models={};phase_rows={}
    # Build every phase BEFORE reading any role references.
    for p in PHASES:
        shared=[z]
        for k,a in shared_actions(p)[1:]:shared.append(obtain(k,a))
        # Fixed comparator independent of observed physiology.
        fixed=[obtain(f"p{p}:fixed:{j}",a) for j,a in enumerate(fixed_actions(p))]
        adaptive=[];splits=[]
        for j in range(EXTRA):
            a,row=choose_refinement(shared+adaptive,p)
            t=obtain(f"p{p}:adaptive:{j}",a)
            # Measured child may deviate from both parents. Record empirical
            # curvature rather than treating a midpoint as linearly known.
            i,k=row["parents"];nn=shared+adaptive
            y0=effect(z.trace,nn[i].trace);y1=effect(z.trace,nn[k].trace)
            yc=effect(z.trace,t.trace)
            row.update({"child_effect":rms(yc),"midpoint_residual":rms(yc-(y0+y1)*.5),
                        "child_event_left":event_distance(nn[i],t,p),
                        "child_event_right":event_distance(nn[k],t,p)})
            adaptive.append(t);splits.append(row)
        models=build_models(z,shared,fixed,adaptive,p)
        # Frozen validation arms are withheld from graph, sampling & fit.
        val=[obtain(f"p{p}:validation:{j}",a) for j,a in enumerate(validation_actions(p))]
        checks={m:validations(model,val,z,p) for m,model in models.items()}
        cat=catalogue(p,shared+fixed+adaptive)
        all_catalogues[p]=predict_catalogue(models,checks,cat,p);all_models[p]=models
        # These pins bind the measured local charts and their exact conditions,
        # not raw role output labels or inferred language memory.
        phase_rows[str(p)]={"shared":len(shared),"extra_per_model":EXTRA,"catalogue":len(cat),
            "refinements":splits,"components":{m:model.components for m,model in models.items()},
            "validation":checks,
            "adaptive_cell_sha":pin({"root":z.trace.root,"anchor":z.trace.anchor,"source":z.trace.witness,
                                    "phase":p,"samples":[t.record() for t in shared+adaptive]})}
    phase=SCENES26[sid][1]
    refs={r:obtain("reference:"+r,source.reference(r,phase)) for r in ROLES}
    targets={r:effect(z.trace,t.trace) for r,t in refs.items()}
    plans={r:{m:inverse(all_catalogues,targets[r],m) for m in MODES} for r in ROLES}
    results={}
    for role,other in (ROLES,ROLES[::-1]):
        target=targets[role];n=rms(target)
        physical={};gates={};forward={}
        for m in MODES:
            plan=plans[role][m];a=action_for_plan(plan)
            # No planned action may equal the held reference arm.
            if plan["phase"] is not None:
                need(not any(np.array_equal(a,v.trace.action) for v in refs.values()),"off-grid reference leak")
            t=obtain(role+":"+m,a);own=metrics(z.trace,t.trace,target)
            physical[m]=own
            y,meta=all_models[phase][m].query(node_u(refs[role],phase))
            forward[m]={"relative":rms(y-target)/n if n>EPS else None,"absolute":rms(y-target),
                        "supported":meta["supported"]}
            if m not in GATED:continue
            repeat=obtain(role+":"+m+":repeat",a)
            exact=repeat.trace.end==t.trace.end and all(np.array_equal(repeat.trace.layer(k),t.trace.layer(k)) for k in SHAPES) and np.array_equal(repeat.physical,t.physical)
            sw=swap_action(plan,plans[other][m])
            wrong=metrics(z.trace,obtain(role+":"+m+":swap",sw).trace,target) if sw is not None else None
            gates[m]={"gate":role_gate(plan,own,wrong,n,exact),"repeat_exact":exact,"wrong":wrong}
        results[role]={"reference_effect":n,"plans":plans[role],"physical":physical,
                       "forward_known_action":forward,"gates":gates}
    sep=rms(targets[ROLES[0]]-targets[ROLES[1]])
    scale=max(rms(x) for x in targets.values())
    distinct=bool(scale>EPS and all(rms(x)>EPS for x in targets.values()) and sep>=CONTRAST*scale)
    row={"seed":seed,"source_id":sid,"split":"dev" if seed in DEV26 else "hold",
         "root":z.trace.root,"anchor":z.trace.anchor,"witness":source.witness,"phases":phase_rows,
         "roles":results,"pair_gate":{m:bool(distinct and all(v["gates"][m]["gate"] for v in results.values())) for m in GATED},
         "reference_distinct":distinct,"reference_separation":sep,"arms":len(arms),"ticks":len(arms)*T,
         "adaptive_cell_sha":pin([r["adaptive_cell_sha"] for r in phase_rows.values()])}
    return row,arms

def collect_case(seed,src,run):
    row,arms=evaluate(seed,src,lambda k,a:run(a))
    raw={"seed":seed,"source":src.record(),"arms":{k:v.record() for k,v in arms.items()}}
    return raw

def assess(case):
    src=Source.decode(case["source"]);seed=case["seed"];seen=set()
    # Independent exact source-conditioned baseline, same fixture law as RFC25.
    rng=np.random.default_rng(seed*31+src.tokens[0]);base=rng.uniform(.44,.56,(T,W))
    base[:GOAL_T]+=.04*src.q/np.max(np.abs(src.q));base[GOAL_T:]=.50
    def load(k,a):
        need(k not in seen and k in case["arms"],"complete arm manifest")
        seen.add(k);t=ThresholdTape.decode(case["arms"][k])
        expected=(base+t.trace.action).astype(np.float32).astype(np.float64)
        need(np.array_equal(t.trace.layer("input"),expected),"exact source-conditioned sensory input")
        return t
    row,arms=evaluate(seed,src,load)
    need(seen==set(case["arms"]),"no extra undeclared arms")
    row["tape_sha"]=pin(case);row["receipt"]=pin(row)
    return row

def verify(raw):
    need(raw["scope"]==SCOPE and raw["schema"]==SCHEMA,"scope and schema")
    rows=[assess(c) for c in raw["cases"]]
    need([(r["seed"],r["source_id"]) for r in rows]==[(s,c) for s in DEV26+HOLD26 for c in contexts(s)],"frozen independent matrix")
    roots={s:{r["root"] for r in rows if r["seed"]==s} for s in DEV26+HOLD26}
    need(all(len(v)==1 for v in roots.values()) and len(set.union(*roots.values()))==len(roots),"independent owner roots")
    before=pin(rows)
    try:shadow_consolidate(rows,fault=True)
    except RuntimeError:pass
    else:raise ValueError("fault injection")
    need(pin(rows)==before,"no mutation on shadow fault")
    shadow=shadow_consolidate(rows)
    summary={}
    for split in ("dev","hold"):
        rr=[r for r in rows if r["split"]==split]
        roles=[r for c in rr for r in c["roles"].values()]
        ms=[r for r in roles if r["reference_effect"]>EPS]
        stats={}
        for m in MODES:
            va=[v for c in rr for p in c["phases"].values() for v in p["validation"][m]]
            vv=[v for v in va if v["relative"] is not None]
            norm=np.array([v["target_rms"] for v in vv]);err=np.array([v["absolute"] for v in vv])
            stats[m]={"validation_total":len(va),"validation_nonnull":len(vv),
                      "validation_pass":sum(v["qualified"] for v in va),
                      "validation_mean_relative":float(np.mean([v["relative"] for v in vv])) if vv else None,
                      "validation_weighted_residual":float(np.linalg.norm(err)/np.linalg.norm(norm)) if vv else None,
                      "physical_mean_relative":float(np.mean([v["physical"][m]["relative"] for v in ms])) if ms else None,
                      "physical_within_.5":sum(v["physical"][m]["relative"]<=REAL_MAX for v in ms),
                      "physical_mean_cost":float(np.mean([v["physical"][m]["cost"] for v in ms])) if ms else None,
                      "physical_mean_protected":float(np.mean([v["physical"][m]["protected"] for v in ms])) if ms else None,
                      "known_reference_mean_forward":float(np.mean([v["forward_known_action"][m]["relative"] for v in ms])) if ms else None,
                      "plan_permits":sum(v["plans"][m]["permit"] for v in roles)}
            if m in GATED:
                stats[m].update({"role_gates":sum(v["gates"][m]["gate"] for v in roles),
                     "pair_gates":sum(c["pair_gate"][m] for c in rr),
                     "exact_repeats":sum(v["gates"][m]["repeat_exact"] for v in roles)})
        summary[split]={"contexts":len(rr),"arms":sum(c["arms"] for c in rr),"ticks":sum(c["ticks"] for c in rr),
                        "reference_nonnull":len(ms),"distinct_references":sum(c["reference_distinct"] for c in rr),
                        "adaptive_extra":len(rr)*len(PHASES)*EXTRA,"fixed_extra":len(rr)*len(PHASES)*EXTRA,
                        "models":stats}
    a=summary["hold"]["models"]["adaptive"];f=summary["hold"]["models"]["fixed"]
    def benefit(k):
        return None if a[k] is None or f[k] is None or f[k]<=EPS else 1-a[k]/f[k]
    val_gain=benefit("validation_weighted_residual");act_gain=benefit("physical_mean_relative")
    qualified=bool(val_gain is not None and act_gain is not None and val_gain>=.10 and act_gain>=.10 and
                   a["physical_mean_cost"]<=1.05*f["physical_mean_cost"] and a["role_gates"]>=f["role_gates"])
    out={"summary":summary,"research_advantage":{"validation_gain":val_gain,"physical_gain":act_gain,
          "predeclared_gate":qualified},"rows":rows,"shadow":shadow,"runtime_promotion":False}
    return out
