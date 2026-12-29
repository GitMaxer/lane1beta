"""RFC-07 controlled continual learning and adaptive hierarchy audit.

No phase labels enter learner. All trials are external witnessed attempts;
prequential evaluation precedes fitting. Topology tests compare only the
same current observed graph, not simulator truth. CPU work counts, not GPU.
"""
import argparse
from collections import defaultdict, Counter
from dataclasses import asdict
import json
import numpy as np

from affordance_audit import make_world, dataset
from planning_audit import learn, episode, tasks, measured
from predictive_affordance import AffordanceBank, AffordancePlanner
from continual_affordance import ContinualAffordance
from adaptive_hierarchy import AdaptiveHierarchy, AdaptiveConfirmedPlanner
from hierarchical_geometry import Regions, PortalOverlay, confirmed_dijkstra
from recurrent_planning import EvidenceLedger, EdgeReceipt, GeometricCatalog, GeometricPlanner, SearchBudget, RecurrentSession, Feedback
from transport_audit import A3,B3,group
from connectome import RelationalFiberConnectome
from noncommutative_geometry import MetricFrame, TransportBank, Transitions

SEEDS=(17,41,97,121,171)
PHASES=("original","reversed","null","original_return")


def observed_trial(c,hidden,ledger,tag):
    seq=0
    def step(node,r):
        nonlocal seq
        dest=hidden[node,r];seq+=1
        e=EdgeReceipt(c.scope,f"{tag}:{seq}","independent_traversal",node,r,
                      node if dest is None else dest,"blocked" if dest is None else "traversed")
        ledger.record(e);return e
    trials=[]
    for node in c.ids:
        for r in c.costs:
            a=step(node,r);trace=[]
            if a.outcome=="traversed":
                current=a.destination
                for _ in range(3):
                    if current==node:break
                    e=step(current,r);trace.append(e);current=e.destination
            trials.append((a,tuple(trace)))
    return trials,seq


def shifted_world(seed,number,m,u,f,b,phase):
    c,h,cue,rng=make_world(seed,number,"rfc07-stream",m,u,f,b,null=phase=="null")
    if phase=="reversed":
        # Hidden law flips, observed cue retains its original sign.
        x=c.anchors;h={}
        rng=np.random.default_rng(seed*71003+number)
        for i,node in enumerate(c.ids):
            for r in c.costs:
                target=c.ids[int(np.argmin(np.linalg.norm(x-x[i]@m[r],axis=1)))]
                s=float(-x[i]@cue);t=float(-c.anchor(target)@cue)
                blocked=s<-.29 or rng.random()<(.045+.10/(1+np.exp(12*(s-.04))))
                redirect=rng.random()<(.035+.08/(1+np.exp(10*(t+.1))))
                if blocked:h[node,r]=None
                elif redirect:h[node,r]=str(rng.choice([z for z in c.ids if z not in (node,target)]))
                else:h[node,r]=target
    return c,h,cue,rng


def on_policy_trial(seed,m,u,f,b,frozen,phase_worlds):
    learner=ContinualAffordance(b,frozen);rows=[]
    for pi,phase in enumerate(PHASES):
        for j in range(phase_worlds):
            c,h,cue,rng=shifted_world(seed,30000+pi*phase_worlds+j,m,u,f,b,phase)
            a,z,opt=tasks(h,c.ids,None,rng,1)[0]
            ledger=EvidenceLedger(c);snap=learner.begin(c,ledger,cue)
            noise=int(rng.integers(0,2**31));tag=c.world+":policy"
            rec,_,_=episode(c,h,a,z,np.random.default_rng(noise),tag,planner=AffordancePlanner(c,snap,cue),ledger=ledger)
            fixed,_,_=episode(c,h,a,z,np.random.default_rng(noise),tag+":fixed",planner=AffordancePlanner(c,frozen,cue))
            flat,_,_=episode(c,h,a,z,np.random.default_rng(noise),tag+":flat")
            first={}
            for e in ledger.receipts:
                if ledger.edge(e.source,e.relation).status!="conflict":
                    first.setdefault((e.source,e.relation),e)
            if first:
                update=learner.finish(ledger,[(e,()) for e in first.values()])
                count=update.rows;reason=update.reason
            else:
                learner.cancel();count=0;reason="no_receipts"
            assert rec["invalid_known_actions"]==rec["repeated_probe"]==0
            rows.append({"phase":phase,"j":j,"expert":snap.expert,"next":learner.active,"labels":count,
                         "observed_edges":len(first),"reason":reason,
                         **{name:{k:r[k] for k in ("success","attempts","blocked")} for name,r in
                            (("plastic",rec),("frozen",fixed),("fallback",flat))}})
    return {"rows":rows,"fit_calls":learner.fit_calls,"fit_rows":learner.fit_rows}

def plastic_trial(seed,phase_worlds):
    m,u,f,b=learn(seed)
    train,n1=dataset(seed,8100,32,"rfc07-seed-fit",m,u,f,b)
    val,n2=dataset(seed,8200,16,"rfc07-seed-select",m,u,f,b)
    cal,n3=dataset(seed,8300,16,"rfc07-seed-cal",m,u,f,b)
    frozen=AffordanceBank.fit(b,train,val,cal)
    learner=ContinualAffordance(b,frozen)
    periodic=ContinualAffordance(b,frozen,train_when_stable=True)
    rows=[];episodes=[];sticky=True
    for pi,phase in enumerate(PHASES):
        for j in range(phase_worlds):
            number=10000+pi*phase_worlds+j
            c,h,cue,rng=shifted_world(seed,number,m,u,f,b,phase)
            ledger=EvidenceLedger(c);snapshot=learner.begin(c,ledger,cue);periodic.begin(c,ledger,cue)
            # Paired traversal tasks before the independent placement-based
            # training observations. Task feedback is not reused as labels.
            if j%4==3:
                for k,(a,z,opt) in enumerate(tasks(h,c.ids,None,rng,2)):
                    noise=int(rng.integers(0,2**31));tag=c.world+f":task:{k}"
                    policies={"frozen":AffordancePlanner(c,frozen,cue),
                              "plastic":AffordancePlanner(c,snapshot,cue),
                              "fallback":GeometricPlanner(c)}
                    results={}
                    for name,planner in policies.items():
                        rec,_,_=episode(c,h,a,z,np.random.default_rng(noise),tag+":"+name,planner=planner)
                        assert rec["invalid_known_actions"]==rec["repeated_probe"]==0
                        results[name]={key:rec[key] for key in ("success","attempts","blocked","expansions","unknown_probes","unreachable_at_stop") if key in rec}
                    episodes.append({"phase":phase,"j":j,"start":a,"goal":z,"oracle_steps":opt,
                                     "expert":snapshot.expert,**results})
            trials,count=observed_trial(c,h,ledger,c.world+":learning")
            update=learner.finish(ledger,trials);control=periodic.finish(ledger,trials)
            active=update.losses[update.used];prior=update.losses[None][0];fixed=update.losses[frozen.snapshot][0]
            rows.append({"phase":phase,"j":j,"rows":update.rows,"receipts":count,
                         "expert":update.used,"next":update.next_expert,"reason":update.reason,
                         "plastic":active[0],"coverage":active[1],"frozen":fixed,"prior":prior,
                         "sticky":fixed if sticky else prior,"periodic":control.losses[control.used][0],"fit_rows":update.training_rows,
                         "expert_count":len(learner.experts),"evicted":update.evicted})
            # Sticky baseline is irreversible after two fresh poor paired worlds.
            if len(rows)>=2 and all(r["frozen"]-r["prior"]>.035 for r in rows[-2:]):sticky=False
    return {"seed":seed,"seed_id":frozen.snapshot,"seed_observations":n1+n2+n3,
            "fit_calls":learner.fit_calls,"fit_rows":learner.fit_rows,"score_calls":learner.prediction_calls,
            "operator_macs":learner.operator_macs,"feature_calls":learner.feature_calls,"fit_operator_macs":learner.fit_operator_macs,
            "periodic_fit_calls":periodic.fit_calls,"periodic_fit_rows":periodic.fit_rows,"periodic_score_calls":periodic.prediction_calls,
            "replay_ids":len(learner.seen),
            "worlds":len(learner.worlds),"records":rows,"episodes":episodes,
            "on_policy":on_policy_trial(seed,m,u,f,b,frozen,phase_worlds) if seed in SEEDS[:3] else None}


def topology_world(seed):
    rng=np.random.default_rng(seed+9700);dim=32;nregions=16;local=group()
    u,_=np.linalg.qr(rng.normal(size=(dim,19)));raxis=u[:,:16];laxis=u[:,16:19]
    def lift(x,axes):return np.eye(dim)+axes@(x-np.eye(x.shape[0]))@axes.T
    truth={"A":lift(A3,laxis),"B":lift(B3,laxis),"C":lift(np.roll(np.eye(nregions),1,axis=1),raxis),
           "D":lift(np.roll(np.eye(nregions),4,axis=1),raxis)}
    f=MetricFrame.identity(dim,"rfc07:topology")
    def pairs(r,n,p,offset):
        gen=np.random.default_rng(seed+offset);x=gen.normal(size=(n,dim));x/=np.linalg.norm(x,axis=1,keepdims=True)
        y=x@truth[r]
        return Transitions(r,x+gen.normal(0,.001,x.shape),y+gen.normal(0,.001,y.shape),
                           tuple(f"rfc07:top:{seed}:{p}:{r}:{i}" for i in range(n)),f,f)
    b=TransportBank.learn([pairs(r,1200,"train",20+i) for i,r in enumerate(truth)],
                          [pairs(r,400,"cal",30+i) for i,r in enumerate(truth)],max_rank=20,max_relations=4)
    v=np.array([1.,2.,4.]);v/=np.linalg.norm(v)
    nuisance=rng.normal(size=dim);nuisance-=u@(u.T@nuisance)
    nuisance=nuisance/np.linalg.norm(nuisance)*np.sqrt(1-.90**2-.30**2)
    raw=[.90*raxis[:,i]+.30*(v@g)@laxis.T+nuisance for i in range(nregions) for g in local]
    names=[f"p7:{seed}:{j:04d}" for j in rng.permutation(len(raw))]
    idx=RelationalFiberConnectome(dict(zip(names,raw)),("entity",))
    c=GeometricCatalog.build(idx,b,f,world=f"rfc07:top:{seed}",epoch="0",
                             costs={"A":1.,"B":1.2,"C":1.5,"D":2.5})
    x=c.anchors;position={node:i for i,node in enumerate(names)}
    hidden={}
    for i,node in enumerate(c.ids):
        for r in c.costs:
            target=c.ids[int(np.argmin(np.linalg.norm(x-x[i]@truth[r],axis=1)))]
            local_id=position[node]%24
            hidden[node,r]=None if (r=="C" and local_id not in (0,7) or r=="D" and local_id not in (5,11)) else target
    return c,hidden,position,rng


def verify_query(l,overlay,a,z,flat=None):
    flat=confirmed_dijkstra(l,a,z) if flat is None else flat
    q=overlay.query(l,a,z)
    assert q.status==flat.status,(a,z,q,flat)
    if q.status=="evidence_path":
        assert abs(q.energy-flat.energy)<1e-8
        node=a
        for e in q.edges:
            edge=l.edge(node,e.relation)
            assert e.source==node and e.evidence=="observed" and edge.status=="observed" and edge.destination==e.destination
            assert set(e.event_ids)<=set(edge.event_ids)
            node=e.destination
        assert node==z
    return flat,q


def topology_trial(seed):
    c,h,pos,rng=topology_world(seed);l=EvidenceLedger(c,max_receipts=8192);seq=0
    def observe(k,conflict=False):
        nonlocal seq
        d=h[k];seq+=1
        if conflict:d=None if d is not None else c.proposals[k].target
        e=EdgeReceipt(c.scope,f"{c.world}:edge:{seq}","independent_simulator",k[0],k[1],k[0] if d is None else d,
                      "blocked" if d is None else "traversed")
        l.record(e)
    # Initially all local arcs and one portal of each type per region.
    for k,d in h.items():
        if k[1] in ("A","B") or k[1]=="C" and pos[k[0]]%24==0 or k[1]=="D" and pos[k[0]]%24==5:
            observe(k)
    regions=Regions.discover(c,radius=.65,max_regions=32)
    adaptive=AdaptiveHierarchy(l,regions);full=PortalOverlay.build(l,regions)
    initial={"regions":len(adaptive.pieces),"incremental":asdict(adaptive.last),"full_expansions":full.build_expansions,
             "full_scans":full.build_scans}
    updates=[]
    for j in range(24):
        region=int(rng.integers(16));nodes=[n for n in c.ids if pos[n]//24==region]
        if j%4==0:
            # Newly witnessed extra gateway. Its creation changes portals in
            # both source and target regions.
            candidates=[(n,r) for n in nodes for r in ("C","D") if h[n,r] is not None and l.edge(n,r) is None]
            if candidates:observe(candidates[0])
            else:observe((nodes[0],"A"))
        elif j%4==1:
            # Sticky disagreement removes a prior arc from observed graph.
            cand=[(n,r) for n in nodes for r in c.costs if l.edge(n,r) is not None and l.edge(n,r).status=="observed"]
            if cand:
                boundary=[k for k in cand if pos[k[0]]//24!=pos[l.edge(*k).destination]//24]
                observe((boundary or cand)[int(rng.integers(len(boundary or cand)))],True)
        elif j%4==2:
            # Local contradiction + repeated agreeing edges in same batch.
            cand=[(n,"B") for n in nodes if l.edge(n,"B").status=="observed"]
            if cand:observe(cand[0],True)
            for n in nodes[1:4]:
                if l.edge(n,"A").status=="observed":observe((n,"A"))
        else:
            for n in nodes[:4]:
                if l.edge(n,"A").status=="observed":observe((n,"A"))
        if l.version!=adaptive.snapshot.revision:
            assert adaptive.query(l,c.ids[0],c.ids[-1]).status=="stale"
        r=adaptive.repair();assert r.status in ("published","unchanged")
        rebuild=not full.valid(l)
        if rebuild:full=PortalOverlay.build(l,regions)
        qrows=[]
        for k in range(8):
            a,z=rng.choice(c.ids,2,replace=False);a=str(a);z=str(z)
            flat,q=verify_query(l,adaptive,a,z)
            _,ref=verify_query(l,full,a,z,flat)
            assert q.status==ref.status
            qrows.append({"status":q.status,"cost":q.energy,"flat":flat.expansions,"incremental":q.expansions,
                          "full":ref.expansions,"scans":q.scans})
        updates.append({"j":j,"repair":asdict(r),"rebuild":rebuild,
                        "full_expansions":full.build_expansions if rebuild else 0,
                        "full_scans":full.build_scans if rebuild else 0,"queries":qrows})
    # Coarse partition, organically subdivided using activity and geometry.
    coarse=AdaptiveHierarchy(l,Regions.discover(c,radius=2.,max_regions=1))
    qs=[tuple(map(str,rng.choice(c.ids,2,replace=False))) for _ in range(32)]
    base=[verify_query(l,coarse,a,z)[1] for a,z in qs];adapt=[]
    for _ in range(20):
        r=coarse.adapt(split_size=32,min_active=16,merge_size=12,max_regions=32,max_edits=2)
        adapt.append(asdict(r))
        if not r.splits and not r.merges:break
        assert r.status=="published"
    final=[verify_query(l,coarse,a,z)[1] for a,z in qs]
    assert len(base)==len(final) and all(a.status==b.status and (a.energy is None or abs(a.energy-b.energy)<1e-8) for a,b in zip(base,final))
    # Repair one later structural change against the newly discovered partition.
    latest=next((k for k in h if k[1]=="B" and l.edge(*k).status=="observed"))
    observe(latest,True);post=coarse.repair()
    assert post.status=="published"
    for a0,z0 in qs[:8]:verify_query(l,coarse,a0,z0)
    # Confirm controller consumes only primitive receipts after repair.
    a,z=next((a,z) for a,z in qs if coarse.query(l,a,z).status=="evidence_path")
    # Simulator truth after contradictory observations may be ambiguous; route
    # only along still-observed arcs, which agree with original truth.
    adapter=AdaptiveConfirmedPlanner(c,coarse)
    budget=SearchBudget(max_steps=64,max_unknown=0,max_expansions=4096,max_generated=20000,
                        max_integration_macs=500000,max_energy=96.)
    gen=np.random.default_rng(seed);tag=c.world+":controller"
    session=RecurrentSession(adapter,l,measured(c,a,gen,tag+":start"),z,allow_probe=False,
                             budget=budget,max_attempts=96,max_energy=96.,max_total_integration_macs=24_000_000)
    for j in range(97):
        d=session.decide()
        if d.request is None:break
        q=d.request;edge=l.edge(q.source,q.relation)
        assert q.kind=="observed_step" and edge.status=="observed" and h[q.source,q.relation]==edge.destination
        session.accept(Feedback(q.request_id,q.relation,q.source,"traversed",
                                measured(c,edge.destination,gen,tag+f":{j}")))
    assert session.node==z and d.status=="goal_observed"
    # The next agreeing traversal receipts can be repaired with zero macro work.
    r=coarse.repair();assert r.expansions==0 and coarse.valid(l)
    return {"seed":seed,"states":len(c.ids),"initial":initial,"updates":updates,
            "adapt":{"initial_regions":1,"final_regions":len(coarse.pieces),"edits":adapt,"queries":len(qs),
                     "post_split_repair":asdict(post),"post_split_queries":8,
                     "initial_expansions":sum(q.expansions for q in base),"final_expansions":sum(q.expansions for q in final),
                     "initial_scans":sum(q.scans for q in base),"final_scans":sum(q.scans for q in final),
                     "controller_attempts":len(session.history),"controller_overlay_queries":adapter.overlay_queries,
                     "controller_flat_fallbacks":adapter.fallbacks,"controller_repair_receipts":adapter.repair_receipts}}


def summarize(plastic,topology):
    result={"phases":{},"topology":{}}
    for phase in PHASES:
        rows=[r for t in plastic for r in t["records"] if r["phase"]==phase]
        tasks=[r for t in plastic for r in t["episodes"] if r["phase"]==phase]
        last=[r for r in rows if r["j"]>=max(x["j"] for x in rows)-7]
        agg=lambda a:{k:float(np.mean([r[k] for r in a])) for k in ("plastic","frozen","prior","sticky","periodic","coverage")}
        result["phases"][phase]={"worlds":len(rows),"receipts":sum(r["receipts"] for r in rows),
            "all":agg(rows),"last8":agg(last),"abstained_worlds":sum(r["expert"] is None for r in rows),
            "seed_selected":sum(r["expert"]==t["seed_id"] for t in plastic for r in t["records"] if r["phase"]==phase),
            "tasks":len(tasks),"policies":{k:{m:int(sum(r[k][m] for r in tasks)) for m in ("success","attempts","blocked","expansions")}
                                         for k in ("frozen","plastic","fallback")}}
    op=[t["on_policy"] for t in plastic if t["on_policy"] is not None]
    result["on_policy"]={}
    for phase in PHASES:
        rr=[r for t in op for r in t["rows"] if r["phase"]==phase]
        if rr:
            result["on_policy"][phase]={"worlds":len(rr),"labels":sum(r["labels"] for r in rr),
                "observed_edges":sum(r["observed_edges"] for r in rr),
                "sufficient_worlds":sum(r["labels"]>=24 for r in rr),"active_worlds":sum(r["expert"] is not None for r in rr),
                "policies":{k:{m:int(sum(r[k][m] for r in rr)) for m in ("success","attempts","blocked")} for k in ("plastic","frozen","fallback")}}
    updates=[r for t in topology for r in t["updates"]]
    result["topology"]={"updates":len(updates),"rebuilds":sum(r["rebuild"] for r in updates),
        "incremental_expansions":sum(r["repair"]["expansions"] for r in updates),
        "full_expansions":sum(r["full_expansions"] for r in updates),
        "incremental_scans":sum(r["repair"]["scans"] for r in updates),"full_scans":sum(r["full_scans"] for r in updates),
        "receipt_scans":sum(r["repair"]["receipt_scans"] for r in updates),"dirty_regions":sum(r["repair"]["dirty_regions"] for r in updates),
        "reused_regions":sum(r["repair"]["reused_regions"] for r in updates),"assembly_items":sum(r["repair"]["assembly_items"] for r in updates),
        "edge_checks":sum(r["repair"]["edge_checks"] for r in updates),
        "matched_queries":sum(len(r["queries"]) for r in updates),
        "adapt_queries":sum(t["adapt"]["queries"] for t in topology),
        "post_split_queries":sum(t["adapt"]["post_split_queries"] for t in topology),
        "adapt_initial_expansions":sum(t["adapt"]["initial_expansions"] for t in topology),
        "adapt_final_expansions":sum(t["adapt"]["final_expansions"] for t in topology),
        "adapt_initial_scans":sum(t["adapt"]["initial_scans"] for t in topology),
        "adapt_final_scans":sum(t["adapt"]["final_scans"] for t in topology),
        "adapt_build_expansions":sum(r["expansions"] for t in topology for r in t["adapt"]["edits"]),
        "adapt_build_scans":sum(r["scans"] for t in topology for r in t["adapt"]["edits"]),
        "adapt_geometry":sum(r["geometry_evaluations"] for t in topology for r in t["adapt"]["edits"])}
    result["training"]={k:sum(t[k] for t in plastic) for k in ("seed_observations","fit_calls","fit_rows","score_calls","operator_macs","feature_calls","fit_operator_macs","periodic_fit_calls","periodic_fit_rows","periodic_score_calls")}
    return result


def validate_release(summary):
    """Regression gates for the default structured experiment, not universal claims."""
    p=summary["phases"];t=summary["topology"];train=summary["training"]
    assert p["reversed"]["last8"]["plastic"]<p["reversed"]["last8"]["prior"]
    assert p["reversed"]["last8"]["plastic"]<p["reversed"]["last8"]["frozen"]
    assert p["null"]["last8"]["coverage"]==0
    assert t["matched_queries"]==576 and t["adapt_queries"]==96 and t["post_split_queries"]==24
    assert t["incremental_expansions"]<t["full_expansions"]
    assert t["incremental_scans"]<t["full_scans"]
    assert train["fit_calls"]<train["periodic_fit_calls"]

def run(phase_worlds,seeds):
    plastic=[plastic_trial(s,phase_worlds) for s in seeds]
    topology=[topology_trial(s) for s in seeds[:3]]
    summary=summarize(plastic,topology)
    if phase_worlds==32 and tuple(seeds)==SEEDS:validate_release(summary)
    return {"scope":"synthetic sequential worlds, supplied canonical context field, independent observed trials; exact observed-only overlay; no native/GPU/speech claim",
            "numpy":np.__version__,"summary":summary,"plasticity":plastic,"topology":topology}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out");p.add_argument("--phase-worlds",type=int,default=32)
    p.add_argument("--seeds",type=int,default=5);a=p.parse_args()
    if not 8<=a.phase_worlds<=64 or not 1<=a.seeds<=len(SEEDS):raise ValueError("invalid bounded audit")
    data=run(a.phase_worlds,SEEDS[:a.seeds]);s=json.dumps(data,indent=2,sort_keys=True)
    if a.out:
        with open(a.out,"w") as f:f.write(s+"\n")
    else:print(s)
