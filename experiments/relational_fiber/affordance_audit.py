"""RFC-06 synthetic audit: held-out contextual worlds, null/shift controls,
traversal-only planning, exact sparse retrieval and observed portal hierarchy.
Hidden graphs are used only by simulator/evaluator; no hidden adjacency in
prediction features or the planner. Training traversals explicitly counted.
"""
import argparse
from collections import defaultdict
import json
import numpy as np

from connectome import RelationalFiberConnectome
from noncommutative_geometry import MetricFrame,TransportBank,Transitions
from transport_audit import DIM,A3,B3,group,orbit
from planning_audit import learn,episode,tasks,distances
from recurrent_planning import GeometricCatalog,GeometricPlanner,EvidenceLedger,EdgeReceipt,SearchBudget
from predictive_affordance import AffordanceBank,AffordanceSample,AffordancePlanner,HEADS
from hierarchical_geometry import sparse_catalog,Regions,PortalOverlay,confirmed_dijkstra,CertifiedBallTree,adaptive_neighbors,HierarchicalConfirmedPlanner

SEEDS=(17,41,97,121,171)


def make_world(seed,number,part,matrices,u,frame,bank,*,null=False):
    rng=np.random.default_rng(seed*100003+number+1709)
    tag=f"rfc06:{seed}:{part}:{number}"
    index,points=orbit(seed*100000+number,u,group(),tag)
    c=GeometricCatalog.build(index,bank,frame,world=tag,epoch="fixed")
    vec=rng.normal(size=3);cue=(vec/np.linalg.norm(vec))@u.T
    clean={(node,r):c.ids[int(np.argmin(np.linalg.norm(points-points[i]@matrices[r],axis=1)))]
           for i,node in enumerate(c.ids) for r in c.costs}
    hidden={}
    for (node,r),target in clean.items():
        s=float(c.anchor(node)@cue);t=float(c.anchor(target)@cue)
        # Shared contextual field. Below threshold BOTH outgoing actions
        # are blocked: entering a low-resource zone is an irreversible trap.
        # Remaining actions have local noise and a cue-related redirect rate.
        if null:
            blocked=rng.random()<.30
            redirect=rng.random()<.09
        else:
            blocked=s<-.29 or rng.random()<(.045+.10/(1+np.exp(12*(s-.04))))
            redirect=rng.random()<(.035+.08/(1+np.exp(10*(t+.1))))
        if blocked:hidden[node,r]=None
        elif redirect:
            hidden[node,r]=str(rng.choice([x for x in c.ids if x not in (node,target)]))
        else:hidden[node,r]=target
    return c,hidden,cue,rng


def observations(c,hidden,cue,tag):
    """External simulator attempts each labeled action and repeats it 3 times
    after a successful initial traversal, unless an observed return occurs.
    Training worlds allow independent initial placement; test planning does not.
    """
    ledger=EvidenceLedger(c);samples=[];seq=0
    def step(node,r):
        nonlocal seq
        dest=hidden[node,r];seq+=1
        e=EdgeReceipt(c.scope,f"{tag}:traverse:{seq}","independent_traversal_simulator",
                      node,r,node if dest is None else dest,"blocked" if dest is None else "traversed")
        ledger.record(e);return e
    for node in c.ids:
        for r in c.costs:
            initial=step(node,r);trace=[]
            if initial.outcome=="traversed":
                current=initial.destination
                for _ in range(3):
                    if current==node:break
                    q=step(current,r);trace.append(q);current=q.destination
            samples.append(AffordanceSample.from_evidence(c,ledger,cue,initial,trace))
    assert seq==len(ledger.receipts)
    return samples,seq


def dataset(seed,offset,n,part,m,u,f,b,*,null=False):
    out=[];calls=0
    for k in range(n):
        c,h,cue,_=make_world(seed,offset+k,part,m,u,f,b,null=null)
        samples,count=observations(c,h,cue,f"{c.world}:label")
        out.extend(samples);calls+=count
    return out,calls


def evaluate(model,bank,samples):
    rows=defaultdict(list)
    for s in samples:
        assert s.world not in model.worlds and not set(s.events)&model.event_ids
        est=model.predict(bank,s.relation,s.source,s.cue)
        for t in HEADS:
            y=getattr(s,t)
            if y is None:continue
            q=est[t];p=q.prior if q.probability is None else q.probability
            rows[t].append((float(y),float(p),q.prior,q.probability is not None))
    result={}
    for t,values in rows.items():
        a=np.array(values);y,p,prior=a[:,:3].T;present=a[:,3].astype(bool)
        bins=[]
        for lo,hi in zip((0,.2,.4,.6,.8),(.2,.4,.6,.8,1.000001)):
            mask=(p>=lo)&(p<hi)
            if mask.any():bins.append({"n":int(mask.sum()),"p":float(p[mask].mean()),"y":float(y[mask].mean())})
        result[t]={"n":len(y),"accepted":int(present.sum()),"brier":float(np.mean((p-y)**2)),
                   "prior_brier":float(np.mean((prior-y)**2)),
                   "correct":int(np.sum((p>=.5)==y)),"prior_correct":int(np.sum((prior>=.5)==y)),
                   "ece":sum(b["n"]*abs(b["p"]-b["y"]) for b in bins)/len(y),"bins":bins}
    return result


def monitor_trial(c,hidden,cue,model,tag,rng):
    planner=AffordancePlanner(c,model,cue)
    gate=planner.monitor;ledger=EvidenceLedger(c)
    gate.update(ledger)
    keys=sorted(hidden);order=rng.permutation(len(keys));suspend_at=None
    for i,j in enumerate(order):
        node,r=keys[int(j)];target=hidden[node,r]
        ledger.record(EdgeReceipt(c.scope,f"{tag}:monitor:{i}","independently_observed_attempt",
                                  node,r,node if target is None else target,
                                  "blocked" if target is None else "traversed"))
        if gate.update(ledger) and suspend_at is None:suspend_at=i+1
    return {"suspended":gate.suspended,"at":suspend_at,"support":gate.support,
            "excess":gate.mean_excess,"reason":gate.reason,"observations":len(keys)}


def structured_trial(seed,worlds=20):
    m,u,f,b=learn(seed)
    train,n1=dataset(seed,100,32,"fit",m,u,f,b)
    val,n2=dataset(seed,200,16,"validate",m,u,f,b)
    cal,n3=dataset(seed,300,16,"calibrate",m,u,f,b)
    model=AffordanceBank.fit(b,train,val,cal)
    # Independent equally-sized null datasets (random edge blockage/redirect).
    nt,k1=dataset(seed,500,32,"null_fit",m,u,f,b,null=True)
    nv,k2=dataset(seed,600,16,"null_validate",m,u,f,b,null=True)
    nc,k3=dataset(seed,700,16,"null_calibrate",m,u,f,b,null=True)
    null_model=AffordanceBank.fit(b,nt,nv,nc)
    test=[];null_test=[];test_calls=0;null_test_calls=0;records=[];skipped=0;monitors=[];shift_monitors=[]
    for i in range(worlds):
        c,h,cue,rng=make_world(seed,1000+i,"test",m,u,f,b)
        labels,n=observations(c,h,cue,c.world+":eval");test.extend(labels);test_calls+=n
        cx,hx,cxcue,_=make_world(seed,2000+i,"shift",m,u,f,b,null=True)
        labs,nx=observations(cx,hx,cxcue,cx.world+":eval");null_test.extend(labs);null_test_calls+=nx
        monitors.append(monitor_trial(c,h,cue,model,c.world,np.random.default_rng(seed+3000+i)))
        shift_monitors.append(monitor_trial(cx,hx,cxcue,model,cx.world,np.random.default_rng(seed+3000+i)))
        # Evaluator picks initially reachable tasks; actual hidden topology not
        # given to the planners. Each policy starts with an EMPTY ledger.
        candidates=[(a,z,d) for a in c.ids for z,d in distances(h,a).items() if d>=3]
        if len(candidates)<3:
            skipped+=1;continue
        for j,k in enumerate(rng.choice(len(candidates),3,replace=False)):
            start,goal,optimal=candidates[k]
            tag=f"{c.world}:task:{j}";noise=int(rng.integers(0,2**31))
            base,_,_=episode(c,h,start,goal,np.random.default_rng(noise),tag+":base")
            nominal_planner=AffordancePlanner(c,model,cue,return_weight=0.)
            full_planner=AffordancePlanner(c,model,cue,return_weight=2.)
            available,_,_=episode(c,h,start,goal,np.random.default_rng(noise),tag+":availability",
                                  planner=nominal_planner)
            risk,_,_=episode(c,h,start,goal,np.random.default_rng(noise),tag+":risk",planner=full_planner)
            for run,p in ((available,nominal_planner),(risk,full_planner)):
                run["score_evaluations"]=p.score_evaluations
                run["score_operator_macs"]=p.score_operator_macs
                run["monitor_suspended"]=p.monitor.suspended
            for run in (base,available,risk):
                assert run["repeated_probe"]==0 and run["invalid_known_actions"]==0
                if run["success"]:assert run["attempts"]>=optimal
            records.append({"start":start,"goal":goal,"oracle_steps":optimal,"world":c.world,
                            "rfc05":base,"nominal_only":available,"risk":risk})
    hstats=lambda a:{f"{r}/{t}":{"active":v.active,"validation_gain":v.validation_gain,
                               "calibration_gain":v.calibration_gain,"prior":v.prior}
                    for (r,t),v in a.heads.items()}
    return {"seed":seed,"structured_worlds":worlds,"skipped_worlds":skipped,
            "fit_worlds":32,"selection_worlds":16,"calibration_worlds":16,
            "training_traversals":n1,"selection_traversals":n2,"calibration_traversals":n3,
            "null_traversals":k1+k2+k3,"test_label_traversals":test_calls,"shift_label_traversals":null_test_calls,
            "heads":hstats(model),"null_heads":hstats(null_model),
            "heldout":evaluate(model,b,test),"null_fit_heldout":evaluate(null_model,b,null_test),
            "structured_to_random_shift":evaluate(model,b,null_test),"monitors":monitors,"shift_monitors":shift_monitors,"records":records}


def hierarchy_world(seed):
    """16 well-separated geometric regions of 24 local nonabelian states.

    Only particular local gateway states permit inter-region C/D transitions.
    All overlay edges come from explicit simulated traversal receipts.
    """
    rng=np.random.default_rng(seed+80600);dim=32;nregions=16;local=group()
    u,_=np.linalg.qr(rng.normal(size=(dim,19)))
    raxis=u[:,:16];laxis=u[:,16:19]
    def lift(x,axes):return np.eye(dim)+axes@(x-np.eye(x.shape[0]))@axes.T
    ro=np.roll(np.eye(nregions),1,axis=1);ro4=np.roll(np.eye(nregions),4,axis=1)
    true={"A":lift(A3,laxis),"B":lift(B3,laxis),"C":lift(ro,raxis),"D":lift(ro4,raxis)}
    f=MetricFrame.identity(dim,"rfc06:hierarchy")
    def pairs(r,n,p,offset):
        gen=np.random.default_rng(seed+offset);x=gen.normal(size=(n,dim));x/=np.linalg.norm(x,axis=1,keepdims=True)
        y=x@true[r];x=x+gen.normal(0,.001,x.shape);y=y+gen.normal(0,.001,y.shape)
        return Transitions(r,x,y,tuple(f"rfc06:h:{seed}:{p}:{r}:{i}" for i in range(n)),f,f)
    b=TransportBank.learn([pairs(r,1200,"train",20+i) for i,r in enumerate(true)],
                          [pairs(r,400,"cal",30+i) for i,r in enumerate(true)],
                          max_rank=20,max_relations=4)
    assert set(b.relations)==set(true)
    v=np.array([1.,2.,4.]);v/=np.linalg.norm(v)
    nuisance=rng.normal(size=dim);nuisance-=u@(u.T@nuisance)
    nuisance=nuisance/np.linalg.norm(nuisance)*np.sqrt(1-.90**2-.30**2)
    raw=[.90*raxis[:,i]+.30*(v@g)@laxis.T+nuisance for i in range(nregions) for g in local]
    # Shuffle opaque IDs so lexicographic identity does not encode regions.
    names=[f"h:{seed}:{j:04d}" for j in rng.permutation(len(raw))]
    index=RelationalFiberConnectome(dict(zip(names,raw)),("entity",))
    dense=GeometricCatalog.build(index,b,f,world=f"h:{seed}",epoch="0",costs={"A":1.,"B":1.2,"C":1.5,"D":2.5})
    sparse=sparse_catalog(index,b,f,world=f"h:{seed}",epoch="0",costs=dense.costs)
    c=sparse.catalog
    matches=sum(dense.proposals[k].target==p.target for k,p in c.proposals.items())
    assert matches==len(c.proposals) and sparse.uncertified_queries==0
    # True graph generated only for external receipt simulation and audit.
    points=np.asarray([index.anchor(i) for i in c.ids],float)
    clean={(node,r):c.ids[int(np.argmin(np.linalg.norm(points-points[i]@true[r],axis=1)))]
           for i,node in enumerate(c.ids) for r in c.costs}
    position={node:i for i,node in enumerate(names)}
    hidden={}
    for k,target in clean.items():
        region,local_id=divmod(position[k[0]],24)
        if k[1]=="C" and local_id!=0 or k[1]=="D" and local_id!=5:hidden[k]=None
        else:hidden[k]=target
    ledger=EvidenceLedger(c,max_receipts=8192)
    for i,((node,r),target) in enumerate(hidden.items()):
        ledger.record(EdgeReceipt(c.scope,f"h:{seed}:obs:{i}","independent_traversal_simulator",
                                  node,r,node if target is None else target,"blocked" if target is None else "traversed"))
    regions=Regions.discover(c,radius=.65,max_regions=32)
    overlay=PortalOverlay.build(ledger,regions)
    query_rows=[]
    for j in range(32):
        i=int(rng.integers(len(c.ids)));a=c.ids[i]
        # Independent held-out query, floor on region difference except 1/4 local queries.
        candidates=[z for z in c.ids if z!=a and ((position[z]//24==position[a]//24)==(j%4==0))]
        z=str(rng.choice(candidates))
        plain=confirmed_dijkstra(ledger,a,z)
        hierarchical=overlay.query(ledger,a,z)
        assert plain.status==hierarchical.status=="evidence_path"
        assert abs(plain.energy-hierarchical.energy)<1e-8
        node=a
        for e in hierarchical.edges:
            assert e.source==node and e.evidence=="observed" and hidden[node,e.relation]==e.destination
            assert set(e.event_ids).issubset(ledger.edge(node,e.relation).event_ids)
            node=e.destination
        assert node==z
        query_rows.append({"steps":len(hierarchical.edges),"cost":hierarchical.energy,"plain_expansions":plain.expansions,
                           "hierarchy_expansions":hierarchical.expansions,"plain_scans":plain.scans,
                           "hierarchy_scans":hierarchical.scans,"macros":hierarchical.macros,
                           "same_region":position[a]//24==position[z]//24,"start":a,"goal":z})
    # Exercise the actual RFC-05 recurrent controller with primitive feedback.
    adapter=HierarchicalConfirmedPlanner(c,overlay);execution=[]
    budget=SearchBudget(max_steps=48,max_unknown=0,max_expansions=4096,max_generated=20000,
                        max_integration_macs=500000,max_energy=48.)
    for i,q in enumerate(query_rows[:2]):
        rec,_,_=episode(c,hidden,q["start"],q["goal"],np.random.default_rng(seed+i),f"h:{seed}:execution:{i}",
                        planner=adapter,ledger=ledger,allow_probe=False,budget=budget,max_total_integration_macs=12_000_000)
        assert rec["success"] and rec["unknown_probes"]==rec["blocked"]==0 and overlay.valid(ledger)
        execution.append(rec)
    assert adapter.overlay_queries>0
    # Any later conflicting receipt makes the pinned overlay stale.
    first=next(e for e in ledger.edges() if e.status=="observed")
    ledger.record(EdgeReceipt(c.scope,f"h:{seed}:conflict","independent_new_evidence",first.source,
                              first.relation,first.source,"blocked"))
    assert overlay.query(ledger,c.ids[0],c.ids[-1]).status=="stale"
    return {"seed":seed,"states":len(c.ids),"dimension":dim,"actions":len(c.costs),
            "dense_pairs":dense.pair_scans,"dense_macs":dense.build_macs,
            "sparse_evaluations":sparse.total_evaluations,"tree_build_evaluations":sparse.tree.build_evaluations,
            "sparse_query_evaluations":sparse.query_evaluations,"sparse_macs":c.build_macs,
            "sparse_mode":sparse.mode,"pilot_evaluations":sparse.pilot_evaluations,
            "proposal_matches":matches,"proposal_total":len(c.proposals),
            "regions":len(regions.centers),"cover_radius":regions.max_cover,"region_evaluations":regions.point_evaluations,
            "portals":len(overlay.portals),"primitive_edges":overlay.base_edges,"overlay_arcs":len(overlay.arcs),
            "macro_primitive_refs":overlay.macro_primitive_refs,"overlay_build_expansions":overlay.build_expansions,
            "overlay_build_scans":overlay.build_scans,"queries":query_rows,"stale_rejected":True,
            "execution":execution,"adapter_overlay_queries":adapter.overlay_queries,"adapter_fallbacks":adapter.fallbacks,
            "validation_receipt_scans":overlay.lease.scans}


def incomplete_overlay_control(seed):
    m,u,f,b=learn(seed);c,h,cue,rng=make_world(seed,8000,"overlay-negative",m,u,f,b,null=True)
    l=EvidenceLedger(c)
    for i,((node,r),target) in enumerate(h.items()):
        if rng.random()<.48:
            l.record(EdgeReceipt(c.scope,f"negative:{seed}:{i}","independent_traversal_simulator",
                                  node,r,node if target is None else target,"blocked" if target is None else "traversed"))
    r=Regions.discover(c,radius=.35,max_regions=8);o=PortalOverlay.build(l,r)
    known=unknown=plain_work=hierarchy_work=0
    for _ in range(32):
        a,z=map(str,rng.choice(c.ids,2,replace=False))
        p=confirmed_dijkstra(l,a,z);q=o.query(l,a,z)
        assert p.status==q.status
        if p.energy is not None:
            assert abs(p.energy-q.energy)<1e-8
            known+=1;node=a
            for edge in q.edges:
                assert edge.source==node and l.edge(node,edge.relation).destination==edge.destination
                node=edge.destination
            assert node==z
        else:
            assert not q.edges;unknown+=1
        plain_work+=p.expansions;hierarchy_work+=q.expansions
    return {"seed":seed,"queries":32,"matched_evidence_paths":known,"matched_unknown":unknown,
            "known_edges":o.base_edges,"portals":len(o.portals),"plain_expansions":plain_work,
            "hierarchy_expansions":hierarchy_work}


def random_index_control(seed=37):
    rng=np.random.default_rng(seed);a=rng.normal(size=(512,64));a/=np.linalg.norm(a,axis=1,keepdims=True)
    tree=CertifiedBallTree.build(a,leaf_size=12)
    total=0;matches=0
    states=rng.normal(size=(32,64));states/=np.linalg.norm(states,axis=1,keepdims=True)
    adaptive=adaptive_neighbors(tree,states,max_evaluations=100_000)
    for x,hybrid in zip(states,adaptive.results):
        q=tree.query(x)
        assert q.certified and hybrid.certified
        brute=tuple(np.argsort(np.linalg.norm(a-x,axis=1))[:2])
        matches+=int(q.indices==hybrid.indices==brute);total+=q.evaluations
    assert matches==32 and adaptive.mode=="dense_fallback"
    return {"points":512,"dimension":64,"queries":32,"matched":matches,"adaptive_mode":adaptive.mode,
            "dense_evaluations":512*32,"tree_evaluations":total,"tree_build_evaluations":tree.build_evaluations,
            "adaptive_query_evaluations":adaptive.evaluations,"adaptive_total_evaluations":adaptive.evaluations+tree.build_evaluations,
            "pilot_evaluations":adaptive.pilot_evaluations}


def summarize(trials,hierarchy):
    rows=[r for t in trials for r in t["records"]]
    result={"tasks":len(rows),"skipped_worlds":sum(t["skipped_worlds"] for t in trials)}
    for algo in ("rfc05","nominal_only","risk"):
        rr=[r[algo] for r in rows]
        result[algo]={k:sum(r[k] for r in rr) for k in ("success","attempts","blocked","redirected","expansions","unknown_probes","invalid_known_actions","repeated_probe")}
        result[algo]["unreachable_at_stop"]=sum(not r["goal_reachable_at_stop"] for r in rr)
        if algo!="rfc05":
            for k in ("score_evaluations","score_operator_macs","monitor_suspended"):result[algo][k]=sum(r[k] for r in rr)
    for partition in ("heldout","null_fit_heldout","structured_to_random_shift"):
        result[partition]={}
        for target in HEADS:
            ss=[t[partition][target] for t in trials]
            n=sum(s["n"] for s in ss)
            result[partition][target]={"n":n,"accepted":sum(s["accepted"] for s in ss),
                                       "brier":sum(s["n"]*s["brier"] for s in ss)/n,
                                       "prior_brier":sum(s["n"]*s["prior_brier"] for s in ss)/n,
                                       "correct":sum(s["correct"] for s in ss),
                                       "prior_correct":sum(s["prior_correct"] for s in ss)}
    for k in ("monitors","shift_monitors"):
        mm=[m for t in trials for m in t[k]]
        result[k]={"worlds":len(mm),"suspended":sum(m["suspended"] for m in mm),
                   "mean_detect_at":float(np.mean([m["at"] for m in mm if m["at"] is not None])) if any(m["suspended"] for m in mm) else None,
                   "observations":sum(m["observations"] for m in mm)}
    result["active_heads"]=sum(h["active"] for t in trials for h in t["heads"].values())
    result["active_null_heads"]=sum(h["active"] for t in trials for h in t["null_heads"].values())
    result["training_traversals"]=sum(t["training_traversals"] for t in trials)
    result["model_selection_traversals"]=sum(t["selection_traversals"] for t in trials)
    result["calibration_traversals"]=sum(t["calibration_traversals"] for t in trials)
    keys=("states","dense_pairs","dense_macs","sparse_evaluations","tree_build_evaluations",
          "sparse_query_evaluations","sparse_macs","proposal_matches","proposal_total","regions",
          "region_evaluations","portals","primitive_edges","overlay_arcs","macro_primitive_refs",
          "overlay_build_expansions","overlay_build_scans","adapter_overlay_queries","adapter_fallbacks","validation_receipt_scans")
    result["hierarchy"]={k:sum(t[k] for t in hierarchy) for k in keys}
    qq=[q for t in hierarchy for q in t["queries"]]
    result["hierarchy"].update({k:sum(q[k] for q in qq) for k in ("plain_expansions","hierarchy_expansions","plain_scans","hierarchy_scans")})
    result["hierarchy"]["queries"]=len(qq)
    return result


def run(worlds):
    trials=[structured_trial(seed,worlds) for seed in SEEDS]
    hierarchy=[hierarchy_world(seed) for seed in (17,41,97)]
    s=summarize(trials,hierarchy)
    for t in HEADS:
        assert s["heldout"][t]["brier"]<s["heldout"][t]["prior_brier"],(t,s["heldout"][t])
    assert s["active_null_heads"]<=2, s["active_null_heads"]
    assert s["risk"]["invalid_known_actions"]==s["risk"]["repeated_probe"]==0
    # No claim of guaranteed viability: report traversal-only failures.
    assert s["risk"]["success"]>=s["rfc05"]["success"],s
    assert s["hierarchy"]["proposal_matches"]==s["hierarchy"]["proposal_total"]
    assert s["hierarchy"]["hierarchy_expansions"]<s["hierarchy"]["plain_expansions"]
    return {"scope":"synthetic contextual field and stationary finite graph worlds; independent traversals provide outcomes; return3 is a bounded policy outcome, not true reachability; no native wiring or speech claims",
            "numpy":np.__version__,"summary":s,"trials":trials,"hierarchy_worlds":hierarchy,"random_index_control":random_index_control(),
            "incomplete_overlay_control":[incomplete_overlay_control(seed) for seed in (17,41,97)]}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out");p.add_argument("--worlds",type=int,default=20);a=p.parse_args()
    if not 1<=a.worlds<=32:raise ValueError("bounded world count")
    result=json.dumps(run(a.worlds),indent=2,sort_keys=True)
    if a.out:
        with open(a.out,"w",encoding="utf-8") as f:f.write(result+"\n")
    else:print(result)
