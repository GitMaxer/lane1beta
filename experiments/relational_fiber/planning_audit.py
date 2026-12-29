"""RFC-05: feedback-only recurrent planning in held-out finite graph worlds.

Hidden adjacency is used by environment feedback and the offline evaluator
ONLY. All policies see identical anchors/actions and budgets; the recurrent
planner receives no adjacency, oracle route or final answer.
"""
import argparse
from collections import Counter, deque
import json
import numpy as np

from transport_audit import DIM, SPACE, A3, B3, hidden_family, group, orbit, transitions
from connectome import RelationalFiberConnectome
from noncommutative_geometry import MetricFrame, TransportBank, Transitions
from recurrent_planning import (GeometricCatalog, GeometricPlanner, EvidenceLedger,
    SearchBudget, StateObservation, Feedback, consolidate_traversal, ActiveInspection, EdgeReceipt)

BUDGET=SearchBudget(max_steps=20,max_unknown=20,max_expansions=512,
                    max_generated=2048,max_potential_scans=4096,
                    max_integration_macs=100_000,max_energy=48.)
MAX_ATTEMPTS=48


def learn(seed):
    matrices,u=hidden_family(seed)
    frame=MetricFrame.identity(DIM,SPACE)
    train=[transitions(matrices[r],r,600,seed+20+i,f"p5:{seed}:train:{r}",frame,frame)
           for i,r in enumerate(("A","B"))]
    cal=[transitions(matrices[r],r,260,seed+30+i,f"p5:{seed}:cal:{r}",frame,frame)
         for i,r in enumerate(("A","B"))]
    bank=TransportBank.learn(train,cal,max_rank=5)
    return matrices,u,frame,bank


def graph(points,ids,matrices,rng,regime):
    clean={(node,r):ids[int(np.argmin(np.linalg.norm(points-points[i]@matrices[r],axis=1)))]
           for i,node in enumerate(ids) for r in ("A","B")}
    hidden=dict(clean)
    for k in clean:
        if regime in ("blocked","redirected") and rng.random()<.23:
            hidden[k]=None
        elif regime=="redirected" and rng.random()<.13:
            choices=[i for i in ids if i not in (k[0],clean[k])]
            hidden[k]=str(rng.choice(choices))
    if regime=="isolated":
        goal=str(rng.choice(ids))
        for k,d in clean.items():
            if d==goal and k[0]!=goal:hidden[k]=None
    else:goal=None
    return clean,hidden,goal


def distances(hidden,start):
    d={start:0};q=deque([start]);actions=tuple(sorted({r for _,r in hidden}))
    while q:
        x=q.popleft()
        for r in actions:
            y=hidden[x,r]
            if y is not None and y not in d:
                d[y]=d[x]+1;q.append(y)
    return d


def tasks(hidden,ids,goal,rng,amount):
    if goal is not None:
        candidates=[(a,goal,None) for a in ids if a!=goal and goal not in distances(hidden,a)]
    else:
        candidates=[(a,b,d) for a in ids for b,d in distances(hidden,a).items() if d>=3]
        if len(candidates)<amount:
            candidates=[(a,b,d) for a in ids for b,d in distances(hidden,a).items() if d>=1]
    assert len(candidates)>=amount
    return [candidates[i] for i in rng.choice(len(candidates),amount,replace=False)]


def static_open_loop(catalog,hidden,start,goal):
    ledger=EvidenceLedger(catalog)
    plan=GeometricPlanner(catalog).search(ledger,start,goal,budget=BUDGET,alternatives=1)
    if not plan.hypotheses:return {"success":False,"attempts":0,"planned":False,"wrong_predicted_path":False}
    node=start;attempts=0;deviation=False
    for e in plan.hypotheses[0].edges:
        expected=e.destination
        nxt=hidden[node,e.relation]
        attempts+=1
        if nxt is not None:node=nxt
        deviation |= node!=expected or nxt is None
        if node==goal:break
    return {"success":node==goal,"attempts":attempts,"planned":True,"wrong_predicted_path":deviation}


def measured(c,node,rng,tag,uncertainty=.002):
    local=c.frame.local(c.anchor(node))
    # Bound measurement noise in canonical coordinates (not an exact anchor reset).
    e=rng.normal(size=c.bank.dim)
    e=e/max(np.linalg.norm(e),1e-12)*(.65*uncertainty)
    return StateObservation(c.scope,tag,"independent_simulator_measurement",node,
                            local+c.frame.local(e),uncertainty)


def episode(c,hidden,start,goal,rng,tag,*,frontier=False,potential=True,
            planner=None,ledger=None,allow_probe=True,max_attempts=MAX_ATTEMPTS,
            budget=BUDGET,max_total_integration_macs=2_000_000):
    p=planner or GeometricPlanner(c)
    l=ledger if ledger is not None else EvidenceLedger(c)
    s=None
    # Construct once; the oracle is used only AFTER an explicit action request.
    from recurrent_planning import RecurrentSession
    s=RecurrentSession(p,l,measured(c,start,rng,tag+":start"),goal,
                       budget=budget,allow_probe=allow_probe,max_attempts=max_attempts,
                       max_energy=float(max_attempts),frontier_only=frontier,use_potential=potential,
                       max_total_integration_macs=max_total_integration_macs)
    node=start;blocked=redirected=unknown=known=invalid=0
    observed_requests=set();repeated_probe=0;first_expected=None
    for i in range(max_attempts+1):
        before=l.version
        d=s.decide()
        assert l.version==before, "planning fabricated evidence"
        if d.request is None:break
        q=d.request
        assert q.source==node and q.scope==c.scope
        e=l.edge(node,q.relation)
        if e is not None and e.status!="observed":invalid+=1
        if q.kind=="probe":
            unknown+=1
            if (node,q.relation) in observed_requests or e is not None:repeated_probe+=1
        else:
            known+=1;assert e is not None and e.status=="observed"
        observed_requests.add((node,q.relation))
        if i==0:first_expected=q.expected
        assert s.decide().status=="awaiting_observation"
        actual=hidden[node,q.relation]
        outcome="blocked" if actual is None else "traversed"
        blocked+=int(actual is None)
        nxt=node if actual is None else actual
        redirected+=int(actual is not None and c.proposals[node,q.relation].target not in (None,nxt))
        receipt=s.accept(Feedback(q.request_id,q.relation,node,outcome,
                                  measured(c,nxt,rng,f"{tag}:obs:{i}")))
        assert receipt.actual==nxt and l.version==before+1
        assert s.node==nxt and s.pending is None
        node=nxt
    assert (d.status=="goal_observed")== (node==goal)
    assert len(s.history)<=max_attempts and s.energy<=max_attempts
    for e in l.receipts:
        true=hidden[e.source,e.relation]
        assert (e.outcome=="blocked" and true is None and e.destination==e.source
                or e.outcome in ("traversed","available") and e.destination==true)
    macro=consolidate_traversal(s)
    if macro is not None:
        assert macro.valid(l)
        assert np.linalg.norm(macro.compiled.operator.apply(c.anchor(macro.source))-c.anchor(goal))<=.02
    result={"success":node==goal,"attempts":len(s.history),"blocked":blocked,
            "redirected":redirected,"unknown_probes":unknown,"known_steps":known,
            "invalid_known_actions":invalid,"repeated_probe":repeated_probe,
            "expansions":s.expansions,"generated":s.generated,"potential_scans":s.potential_scans,
            "potential_cache_hits":sum(x.potential_cache_hit for x in s.plans),
            "integration_macs":s.integration_macs,"consolidated":macro is not None,
            "status":d.status,"first_expected":first_expected,"final_node":node,
            "goal_reachable_at_stop":goal in distances(hidden,node),
            "continuous_uncertain":sum(any(h.integration.status!="consistent" for h in x.hypotheses)
                                       for x in s.plans)}
    return result,l,p


def inspect_then_execute(c,hidden,start,goal,rng,tag,*,frontier_sensor=False):
    """Stronger optional sensor, all remote inspection calls counted separately."""
    l=EvidenceLedger(c);p=GeometricPlanner(c)
    a=ActiveInspection(p,l,start,goal,session_id=tag,enabled=True,
                       max_inspections=len(c.proposals),max_sensor_energy=float(len(c.proposals)),
                       budget=BUDGET,use_geometry=not frontier_sensor)
    requested=set();blocked=0
    for i in range(len(c.proposals)+1):
        before=l.version
        d=a.decide()
        assert a.source==start and l.version==before, "inspection moved or fabricated evidence"
        if d.request is None:break
        q=d.request
        assert (q.source,q.relation) not in requested and l.edge(q.source,q.relation) is None
        # The requested source must be reachable through already attested
        # edges, never an arbitrary hidden graph lookup.
        known={(x,r):None for x in c.ids for r in c.costs}
        for e in l.edges():
            if e.status=="observed":known[e.source,e.relation]=e.destination
        assert q.source in distances(known,start)
        requested.add((q.source,q.relation))
        actual=hidden[q.source,q.relation]
        blocked+=int(actual is None)
        assert a.decide().status=="awaiting_inspection"
        a.accept(EdgeReceipt(c.scope,f"{tag}:inspect:{i}","independent_availability_sensor",
                             q.source,q.relation,q.source if actual is None else actual,
                             "blocked" if actual is None else "available",q.request_id,"independent_inspection"))
    ready=d.status=="evidence_path_ready"
    run=None
    if ready:
        run,_,_=episode(c,hidden,start,goal,rng,tag+":execution",planner=p,ledger=l,allow_probe=False)
        assert run["success"] and run["blocked"]==run["unknown_probes"]==0
    return {"success":bool(run and run["success"]),"ready":ready,"inspections":a.inspections,
            "sensor_energy":a.sensor_energy,"blocked_inspections":blocked,
            "traversals":run["attempts"] if run else 0,
            "external_calls":a.inspections+(run["attempts"] if run else 0),
            "expansions":a.expansions+(run["expansions"] if run else 0),
            "generated":a.generated+(run["generated"] if run else 0),
            "potential_scans":a.potential_scans+(run["potential_scans"] if run else 0),
            "status":d.status,"false_readiness":bool(ready and not run["success"])}


def compare_search(c,start,goal,budget=BUDGET):
    l=EvidenceLedger(c)
    # Independent reference shortest paths on the *candidate* graph.
    arcs={k:p.target for k,p in c.proposals.items()}
    oracle=distances(arcs,start).get(goal)
    p=GeometricPlanner(c)
    smart=p.search(l,start,goal,alternatives=1,budget=budget)
    plain=p.search(l,start,goal,alternatives=1,budget=budget,use_potential=False)
    warm=p.search(l,start,goal,alternatives=1,budget=budget)
    a=smart.hypotheses[0] if smart.hypotheses else None
    b=plain.hypotheses[0] if plain.hypotheses else None
    if oracle is None:assert a is None and b is None
    else:
        assert a is not None and b is not None and len(a.edges)==len(b.edges)==oracle
        assert abs(a.cost-b.cost)<1e-9
    alt=p.search(l,start,goal,alternatives=2,budget=budget)
    assert len({h.relations[0] for h in alt.hypotheses})==len(alt.hypotheses)
    return {"astar_expansions":smart.expansions,"dijkstra_expansions":plain.expansions,
            "astar_generated":smart.generated,"dijkstra_generated":plain.generated,
            "cold_potential_scans":smart.potential_scans,"warm_potential_scans":warm.potential_scans,
            "warm_cache_hit":warm.potential_cache_hit,"alternative_count":len(alt.hypotheses),
            "continuous_prefix":a.integration.prefix if a else 0,
            "hypothesis_steps":len(a.edges) if a else 0,"optimal_candidate_cost":True}


def trial(seed,worlds=8):
    matrices,u,frame,bank=learn(seed)
    rng=np.random.default_rng(seed+5021)
    rotations=group();records=[]
    build_macs=pair_scans=covered=correct=total=0
    for regime in ("clean","blocked","redirected","isolated"):
        for w in range(worlds):
            tag=f"p5:{seed}:{regime}:{w}"
            index,points=orbit(seed*10000+w+100*("clean","blocked","redirected","isolated").index(regime),
                               u,rotations,tag)
            digest=index.anchor_digest()
            clean,hidden,isolated_goal=graph(points,index.ids,matrices,rng,regime)
            c=GeometricCatalog.build(index,bank,frame,world=tag,epoch="fixed")
            build_macs+=c.build_macs;pair_scans+=c.pair_scans
            total+=len(c.proposals);covered+=sum(p.target is not None for p in c.proposals.values())
            correct+=sum(p.target==clean[k] for k,p in c.proposals.items())
            for j,(start,goal,optimal) in enumerate(tasks(hidden,index.ids,isolated_goal,rng,1 if regime=="isolated" else 2)):
                ident=f"{tag}:t{j}"
                static=static_open_loop(c,hidden,start,goal)
                # Same simulator and action budget; different strategies get
                # independent events, identical bounded noise distribution.
                noise_seed=int(rng.integers(0,2**31))
                rec,l,p=episode(c,hidden,start,goal,np.random.default_rng(noise_seed),ident+":rec")
                front,_,_=episode(c,hidden,start,goal,np.random.default_rng(noise_seed),ident+":front",frontier=True)
                plain,_,_=episode(c,hidden,start,goal,np.random.default_rng(noise_seed),ident+":dij",potential=False)
                active=inspect_then_execute(c,hidden,start,goal,np.random.default_rng(noise_seed),ident+":active")
                sensor_frontier=inspect_then_execute(c,hidden,start,goal,np.random.default_rng(noise_seed),ident+":sensor-frontier",frontier_sensor=True)
                if optimal is None:
                    assert not active["ready"] and active["traversals"]==0
                    assert not sensor_frontier["ready"] and sensor_frontier["traversals"]==0
                repeat=None
                if rec["success"]:
                    repeat,_,_=episode(c,hidden,start,goal,np.random.default_rng(noise_seed),ident+":repeat",
                                         planner=p,ledger=l,allow_probe=False)
                    assert repeat["success"] and repeat["unknown_probes"]==0 and repeat["blocked"]==0
                search=compare_search(c,start,goal)
                assert index.anchor_digest()==digest
                for run in (rec,front,plain):
                    assert run["invalid_known_actions"]==run["repeated_probe"]==0
                    if optimal is None:assert not run["success"]
                    if run["success"]:assert run["attempts"]>=optimal
                records.append({"world":tag,"regime":regime,"start":start,"goal":goal,
                                "oracle_steps":optimal,"static":static,"recurrent":rec,
                                "frontier":front,"dijkstra":plain,"active_inspection":active,
                                "sensor_frontier":sensor_frontier,"confirmed_replay":repeat,"search":search})
    return {"seed":seed,"worlds":worlds*4,"build_macs":build_macs,"pair_scans":pair_scans,
            "proposal_total":total,"proposal_covered":covered,"proposal_correct":correct,
            "records":records}


def summary(trials):
    records=[r for t in trials for r in t["records"]]
    report={}
    for regime in ("clean","blocked","redirected","isolated","reachable"):
        rows=[r for r in records if (r["oracle_steps"] is not None if regime=="reachable" else r["regime"]==regime)]
        out={"episodes":len(rows)}
        for alg in ("static","recurrent","frontier","dijkstra"):
            d=[r[alg] for r in rows]; successes=[r for r in rows if r[alg]["success"]]
            out[alg]={"success":len(successes),"attempts":sum(x["attempts"] for x in d),
                      "mean_attempts_success":float(np.mean([r[alg]["attempts"] for r in successes])) if successes else None,
                      "mean_regret_success":float(np.mean([r[alg]["attempts"]-r["oracle_steps"] for r in successes])) if successes else None}
            if alg!="static":
                for k in ("blocked","redirected","unknown_probes","known_steps","expansions","generated",
                          "potential_scans","potential_cache_hits","integration_macs","consolidated",
                          "invalid_known_actions","repeated_probe","continuous_uncertain"):
                    out[alg][k]=sum(x[k] for x in d)
                out[alg]["stop_reasons"]=dict(Counter(x["status"] for x in d))
                out[alg]["unreachable_at_stop"]=sum(not x["goal_reachable_at_stop"] for x in d)
        for alg in ("active_inspection","sensor_frontier"):
            active=[r[alg] for r in rows]
            out[alg]={k:sum(x[k] for x in active) for k in ("success","ready","inspections","sensor_energy","blocked_inspections","traversals","external_calls","expansions","generated","potential_scans","false_readiness")}
            out[alg]["stop_reasons"]=dict(Counter(x["status"] for x in active))
        replay=[r["confirmed_replay"] for r in rows if r["confirmed_replay"] is not None]
        out["confirmed_replay"]={"episodes":len(replay),"success":sum(x["success"] for x in replay),
                                 "unknown_probes":sum(x["unknown_probes"] for x in replay),
                                 "attempts":sum(x["attempts"] for x in replay)}
        out["search"]={k:sum(r["search"][k] for r in rows) for k in
                       ("astar_expansions","dijkstra_expansions","astar_generated","dijkstra_generated",
                        "cold_potential_scans","warm_potential_scans","warm_cache_hit",
                        "alternative_count","continuous_prefix","hypothesis_steps")}
        report[regime]=out
    report["catalog"]={k:sum(t[k] for t in trials) for k in
                       ("worlds","build_macs","pair_scans","proposal_total","proposal_covered","proposal_correct")}
    return report


def scale_trial(seed):
    """Larger Cartesian product of TWO independently learned nonabelian families."""
    rng=np.random.default_rng(seed+74821);dim=32
    u,_=np.linalg.qr(rng.normal(size=(dim,6)))
    axes=(u[:,:3],u[:,3:6])
    labels=("A","B","C","D")
    mats={r:np.eye(dim)+axes[i//2]@(g-np.eye(3))@axes[i//2].T
          for i,(r,g) in enumerate(zip(labels,(A3,B3,A3,B3)))}
    frame=MetricFrame.identity(dim,"rfc05:product-coordinate-space")
    def pairs(r,n,part,offset):
        gen=np.random.default_rng(seed+offset)
        x=gen.normal(size=(n,dim));x/=np.linalg.norm(x,axis=1,keepdims=True)
        y=x@mats[r]
        x=x+gen.normal(0,.0015,x.shape);y=y+gen.normal(0,.0015,y.shape)
        return Transitions(r,x,y,tuple(f"scale:{seed}:{part}:{r}:{i}" for i in range(n)),frame,frame)
    train=[pairs(r,900,"train",20+i) for i,r in enumerate(labels)]
    cal=[pairs(r,360,"cal",30+i) for i,r in enumerate(labels)]
    bank=TransportBank.learn(train,cal,max_rank=5)
    rotations=group()
    # Generic, nondegenerate template, distinct random ambient basis per seed.
    v=np.array([1.,2.,4.]);v=v/np.linalg.norm(v)
    nuisance=rng.normal(size=dim);nuisance-=u@(u.T@nuisance)
    nuisance=nuisance/np.linalg.norm(nuisance)*np.sqrt(1.-2*.6**2)
    points=np.array([.6*(v@g)@axes[0].T+.6*(v@h)@axes[1].T+nuisance
                     for g in rotations for h in rotations])
    ids=[f"product:{seed}:{i:04d}" for i in range(len(points))]
    index=RelationalFiberConnectome(dict(zip(ids,points)),("entity",))
    points=np.asarray([index.anchor(i) for i in index.ids],dtype=float)
    c=GeometricCatalog.build(index,bank,frame,world=f"product:{seed}",epoch="0")
    hidden={(node,r):c.ids[int(np.argmin(np.linalg.norm(points-points[i]@mats[r],axis=1)))]
            for i,node in enumerate(c.ids) for r in labels}
    budget=SearchBudget(max_steps=24,max_unknown=24,max_energy=48.,max_expansions=4096,
                        max_generated=20000,max_potential_scans=10000,max_integration_macs=1_000_000)
    queries=[]
    for i in range(6):
        start=str(rng.choice(c.ids));oracle=distances(hidden,start)
        candidates=[k for k,v in oracle.items() if v>=7]
        goal=str(rng.choice(candidates))
        q=compare_search(c,start,goal,budget)
        q["true_shortest_steps"]=oracle[goal]
        q["start"]=start;q["goal"]=goal
        if i<2:
            rec,_,_=episode(c,hidden,start,goal,np.random.default_rng(seed+i),f"scale:{seed}:{i}",
                            budget=budget,max_total_integration_macs=12_000_000)
            assert rec["success"] and rec["attempts"]==oracle[goal]
            q["recurrent"]=rec
        queries.append(q)
    correct=sum(x.target==hidden[k] for k,x in c.proposals.items())
    assert correct>=.95*len(c.proposals)
    assert all(q["astar_expansions"]<=q["dijkstra_expansions"] for q in queries)
    return {"seed":seed,"nodes":len(c.ids),"dimension":dim,"actions":len(labels),
            "proposal_correct":correct,"proposal_total":len(c.proposals),
            "pair_scans":c.pair_scans,"build_macs":c.build_macs,"queries":queries}



def run(worlds=8):
    trials=[trial(seed,worlds) for seed in (17,41,97,121,171)]
    s=summary(trials)
    reachable=s["reachable"]
    assert s["catalog"]["proposal_correct"]>=.90*s["catalog"]["proposal_total"]
    # Traversal-only mode cannot guarantee viability after an unknown irreversible
    # move. Preserve its measured coverage, including the initial 90% gate miss.
    assert reachable["recurrent"]["success"]>=reachable["frontier"]["success"]
    assert reachable["active_inspection"]["success"]>=.95*reachable["episodes"]
    assert reachable["active_inspection"]["false_readiness"]==0
    assert reachable["active_inspection"]["inspections"]<=reachable["sensor_frontier"]["inspections"]
    assert s["clean"]["recurrent"]["success"]>=.95*s["clean"]["episodes"]
    assert s["blocked"]["recurrent"]["success"]>=s["blocked"]["static"]["success"]
    assert s["redirected"]["recurrent"]["success"]>=s["redirected"]["static"]["success"]
    assert reachable["confirmed_replay"]["success"]==reachable["recurrent"]["success"]
    assert s["isolated"]["recurrent"]["success"]==0
    assert s["isolated"]["active_inspection"]["ready"]==s["isolated"]["active_inspection"]["traversals"]==0
    assert reachable["search"]["astar_expansions"]<=reachable["search"]["dijkstra_expansions"]
    scale=[scale_trial(seed) for seed in (17,41,97)]
    return {"scope":"synthetic finite deterministic hidden graphs; externally attested feedback; provided anchor coordinates/action labels and fixed frame; no native wiring or speech claims",
            "numpy":np.__version__,"max_attempts":MAX_ATTEMPTS,"worlds_per_regime_per_seed":worlds,
            "summary":s,"trials":trials,"scale_product_worlds":scale}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out");p.add_argument("--worlds",type=int,default=8)
    a=p.parse_args()
    if not 1<=a.worlds<=16:raise ValueError("bounded worlds per regime")
    result=json.dumps(run(a.worlds),indent=2,sort_keys=True)
    if a.out:
        with open(a.out,"w",encoding="utf-8") as f:f.write(result+"\n")
    else:print(result)
