"""RFC26-S1: factorial native ATP/Ado state transfer, no semantic authority."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"nonlinear_fiber_morphogenesis"))
from morphogenesis import *

SEEDS=(2693,2699,2707)
STATES=("base","atp","ado","both")
P=2
SCOPE="native integrated Flat / same owner-source-cortex anchor / factorial chemistry only / shadow diagnostic"
SCHEMA="rfc26.s1.v1"

def factors(state):
    need(state in STATES,"chemical condition")
    return (.85 if state in ("atp","both") else 1.,.12 if state in ("ado","both") else 0.)

def verify_condition_receipt(r,base,state):
    need(r["state"]==state and r["root"]==base["root"] and r["witness"]==base["witness"] and
         r["start"]==base["start"] and r["masked_sha"]==base["masked_sha"],"same state except declared chemistry")
    need(all(ispin(r[k]) for k in ("root","witness","anchor","masked_sha")),"state receipt pins")
    f,g=factors(state);aa=arr(r["atp"],(Z,));dd=arr(r["ado"],(Z,))
    need(np.allclose(aa,np.asarray(base["atp"])*f,atol=1e-12,rtol=0) and
         np.allclose(dd,np.asarray(base["ado"])+g,atol=1e-12,rtol=0),"exact chemistry counterfactual")
    if state=="base":need(r==base,"base state receipt")
    else:need(r["anchor"]!=base["anchor"],"different chemical anchor")

def evaluate_owner(seed,src,prepare,run):
    need(seed in SEEDS and src.raw==SCENES26["hold6"][0] and src.source_id=="hold6","fresh source/owner")
    arms={};conditions={};models={};vals={};references={};nodes={}
    base=None
    def obtain(state,key,a):
        aa=arms[state];need(key not in aa,"unique arm")
        t=run(state,key,a);tr=t.trace;cond=conditions[state]
        need(tr.owner==seed and tr.root==cond["root"] and tr.anchor==cond["anchor"] and
             tr.witness==src.witness and tr.ticks[0]==cond["start"]+1,"same source/chemical anchor")
        if key=="off":tape_match(t,t,a)
        else:tape_match(aa["off"],t,a)
        aa[key]=t
        return t
    # Fit all per-state charts on exactly the same input positions; no
    # condition-specific sampling confound. Reference targets measured later.
    for state in STATES:
        cond=prepare(state)
        if base is None:base=cond
        verify_condition_receipt(cond,base,state);conditions[state]=cond;arms[state]={}
        z=obtain(state,"off",np.zeros((T,W)));obtain(state,"off_repeat",z.trace.action)
        nn=[z]+[obtain(state,key,a) for key,a in shared_actions(P)[1:]]
        nn+=[obtain(state,f"fixed:{j}",a) for j,a in enumerate(fixed_actions(P))]
        nodes[state]=nn;models[state]=CellAtlas(z,nn,P,True)
        vv=[obtain(state,f"validation:{j}",a) for j,a in enumerate(validation_actions(P))]
        vals[state]=validations(models[state],vv,z,P)
        references[state]={r:obtain(state,"reference:"+r,src.reference(r,P)) for r in ROLES}
    cat=catalogue(P,nodes["base"])
    precomputed={s:predict_catalogue({"chart":models[s]},{"chart":vals[s]},cat,P)["chart"] for s in STATES}
    # Stale and matched inverse plans see the shifted reference effect only;
    # neither plan gets the true reference action. Record stale as diagnostic.
    report={}
    for state in STATES:
        need(prepare(state)==conditions[state],"exact repeated chemical anchor")
        z=arms[state]["off"]
        comparisons={}
        for role in ROLES:
            target=effect(z.trace,references[state][role].trace)
            n=rms(target)
            pp={}
            for mode,model_state in (("matched",state),("stale","base")):
                if mode=="stale" and state=="base":continue
                choices={P:{"chart":precomputed[model_state]}}
                plan=inverse(choices,target,"chart");a=action_for_plan(plan)
                need(not any(np.array_equal(a,t.trace.action) for t in references[state].values()),"novel plan")
                t=obtain(state,role+":"+mode,a)
                pp[mode]={"plan":plan,"physical":metrics(z.trace,t.trace,target),"runtime_authority":False}
            comparisons[role]=pp
        # Out-of-sample same-action forward transfer into this condition,
        # subtract OFF in each condition separately.
        forward={}
        for mode,model_state in (("matched",state),("stale","base")):
            rr=[]
            for j in range(2):
                t=arms[state][f"validation:{j}"];y=effect(z.trace,t.trace)
                pred,_=models[model_state].query(node_u(t,P))
                rr.append({"target_rms":rms(y),"absolute":rms(pred-y),
                           "relative":rms(pred-y)/rms(y) if rms(y)>EPS else None})
            forward[mode]=rr
        report[state]={"components":models[state].components,"validation":vals[state],"forward":forward,"roles":comparisons}
    # Factorial contrast on equal inputs, exact owner/clock, OFF-subtracted.
    keylist=[k for k in arms["base"] if k.startswith(f"p{P}:") or k.startswith("fixed:") or k.startswith("validation:")]
    shifts=[]
    for key in keylist:
        t={s:arms[s][key] for s in STATES}
        need(all(np.array_equal(t[s].trace.action,t["base"].trace.action) and t[s].trace.ticks==t["base"].trace.ticks for s in STATES),"identical factorial input and clock")
        y={s:effect(arms[s]["off"].trace,t[s].trace) for s in STATES}
        shifts.append({"key":key,"base_effect":rms(y["base"]),
                       "atp":rms(y["atp"]-y["base"]),"ado":rms(y["ado"]-y["base"]),
                       "both":rms(y["both"]-y["base"]),
                       "interaction":rms(y["both"]-y["atp"]-y["ado"]+y["base"]),
                       "event":{s:event_parts(t["base"],t[s],P) for s in STATES[1:]}})
    row={"seed":seed,"root":base["root"],"source":src.witness,"conditions":conditions,
         "report":report,"factorial":shifts,"arms":sum(len(x) for x in arms.values()),
         "ticks":T*sum(len(x) for x in arms.values())}
    return row,arms

def collect(seed,src,prepare,run):
    row,arms=evaluate_owner(seed,src,prepare,lambda s,k,a:run(a))
    return {"seed":seed,"source":src.record(),"conditions":row["conditions"],
            "arms":{s:{k:t.record() for k,t in aa.items()} for s,aa in arms.items()}}

def assess(raw):
    src=Source.decode(raw["source"]);seed=raw["seed"];seen=set()
    rng=np.random.default_rng(seed*31+src.tokens[0]);base=rng.uniform(.44,.56,(T,W))
    base[:GOAL_T]+=.04*src.q/np.max(np.abs(src.q));base[GOAL_T:]=.50
    def load(s,k,a):
        need((s,k) not in seen and k in raw["arms"][s],"complete arms")
        seen.add((s,k));t=ThresholdTape.decode(raw["arms"][s][k])
        need(np.array_equal(t.trace.layer("input"),(base+t.trace.action).astype(np.float32).astype(float)),"exact source baseline")
        return t
    row,_=evaluate_owner(seed,src,lambda s:raw["conditions"][s],load)
    need(seen=={(s,k) for s,v in raw["arms"].items() for k in v},"no extra arm")
    row["raw_pin"]=pin(raw);return row

def verify(raw):
    need(raw["scope"]==SCOPE and raw["schema"]==SCHEMA,"scope")
    rows=[assess(c) for c in raw["owners"]]
    need([r["seed"] for r in rows]==list(SEEDS) and len({r["root"] for r in rows})==len(rows),"independent fresh owners")
    summary={}
    for s in STATES[1:]:
        rr=[v for r in rows for v in r["factorial"]]
        st={"same_input_arms":len(rr),"changed_effects":sum(v[s]>EPS for v in rr),
            "mean_effect_change":float(np.mean([v[s] for v in rr])),
            "spike_or_source_change":sum(v["event"][s][0]>0 or v["event"][s][1]>0 for v in rr),
            "threshold_change":sum(v["event"][s][2]>EPS for v in rr)}
        for m in ("matched","stale"):
            vv=[v for r in rows for v in r["report"][s]["forward"][m] if v["relative"] is not None]
            refs=[v[m]["physical"] for r in rows for v in r["report"][s]["roles"].values() if v[m]["physical"]["relative"] is not None]
            n=np.array([v["target_rms"] for v in vv]);e=np.array([v["absolute"] for v in vv])
            st[m]={"forward_weighted_residual":float(np.linalg.norm(e)/np.linalg.norm(n)) if vv else None,
                   "physical_mean_relative":float(np.mean([v["relative"] for v in refs])) if refs else None,
                   "physical_mean_cost":float(np.mean([v["cost"] for v in refs])) if refs else None}
        a,b=st["matched"],st["stale"]
        st["predeclared_transfer_gain"]=bool(all(x is not None for x in (*a.values(),*b.values())) and
            a["forward_weighted_residual"]<=.9*b["forward_weighted_residual"] and
            a["physical_mean_relative"]<=.9*b["physical_mean_relative"] and
            a["physical_mean_cost"]<=1.05*b["physical_mean_cost"])
        summary[s]=st
    return {"summary":summary,"rows":rows,"arms":sum(r["arms"] for r in rows),"ticks":sum(r["ticks"] for r in rows),
            "interaction_nonzero":sum(v["interaction"]>EPS for r in rows for v in r["factorial"]),
            "interaction_mean_rms":float(np.mean([v["interaction"] for r in rows for v in r["factorial"]])),
            "runtime_promotion":False}
