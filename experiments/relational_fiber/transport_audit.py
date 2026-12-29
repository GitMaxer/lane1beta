"""RFC-04: unseen nonabelian graph worlds, dissipative maps and RFC-03 transport.

Hidden generators and metric roots are ONLY synthetic generation/evaluation.
Banks receive labeled paired one-step states. Test sequences are never fitted.
"""
import argparse
import json
import numpy as np

from connectome import RelationalFiberConnectome
from contextual_manifolds import ContextAtlas
from manifold_audit import world as manifold_world,true_metrics,batch as preferences,join,CUES
from noncommutative_geometry import (MetricFrame,Transitions,TransportBank,Hop,
    execute_route,rank_endpoint,compile_path,commutator_norm,transport_frames,Checkpoint,discover_cycles)

DIM=24
A3=np.array([[0,1,0],[-1,0,0],[0,0,1]],dtype=int)
B3=np.array([[1,0,0],[0,0,1],[0,-1,0]],dtype=int)
SPACE="rfc04:canonical-anchor-coordinates"


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def hidden_family(seed):
    rng=np.random.default_rng(seed)
    u,_=np.linalg.qr(rng.normal(size=(DIM,3)))
    def lift(m):return np.eye(DIM)+u@(m-np.eye(3))@u.T
    return {"A":lift(A3),"B":lift(B3),"D":lift(np.diag([0.,.40,1.]))},u


def group():
    """24 exact integer signed-permutation rotations; not exposed to learning."""
    first=np.eye(3,dtype=int);seen={tuple(first.ravel()):first};queue=[first]
    while queue:
        x=queue.pop(0)
        for g in (A3,B3):
            y=x@g;k=tuple(y.ravel())
            if k not in seen:seen[k]=y;queue.append(y)
    assert len(seen)==24
    return tuple(seen.values())


def root(metric,inverse=False):
    e,u=np.linalg.eigh(metric)
    return (u*(e**(-.5 if inverse else .5)))@u.T


def transitions(matrix,relation,n,seed,partition,source_frame,target_frame,
                true_source=None,true_target=None,noise=.0015,random_target=False):
    rng=np.random.default_rng(seed)
    a=unit(rng.normal(size=(n,DIM)))
    b=a@matrix
    if random_target:b=unit(rng.normal(size=(n,DIM)))
    source=a if true_source is None else a@root(true_source,True)
    target=b if true_target is None else b@root(true_target,True)
    source=source+rng.normal(0,noise,source.shape)
    target=target+rng.normal(0,noise,target.shape)
    return Transitions(relation,source,target,tuple(f"{partition}:{i}" for i in range(n)),
                       source_frame,target_frame)


def fit_baselines(train):
    """Same paired training evidence: additive, commuting diagonal, dense LS."""
    out={}
    for relation in sorted({b.relation for b in train}):
        rows=[b.canonical_pairs() for b in train if b.relation==relation]
        x=np.concatenate([a for a,_ in rows]); y=np.concatenate([b for _,b in rows])
        out[relation]={"translation":np.mean(y-x,axis=0),
                       "diagonal":np.sum(x*y,axis=0)/np.maximum(np.sum(x*x,axis=0),1e-12),
                       "dense":np.linalg.solve(x.T@x+1e-6*np.eye(DIM),x.T@y)}
    return out


def baseline_path(base,kind,x,path):
    out=x.copy()
    for r in path:
        m=base[r][kind]
        if kind=="translation":out=out+m
        elif kind=="diagonal":out=out*m
        else:out=out@m
    return out


def closest(points,x):
    distance=np.linalg.norm(points-x,axis=1)
    return int(np.argmin(distance))


def true_path(matrices,x,path):
    for r in path:x=x@matrices[r]
    return x


def orbit(seed,u,rotations,namespace):
    rng=np.random.default_rng(seed)
    # A sizable but not exhaustive active projection; separately randomized
    # nuisance complement per world. All identities are held out.
    active=unit(rng.normal(size=3))@u.T
    nuisance=rng.normal(size=DIM);nuisance=unit(nuisance-(nuisance@u)@u.T)
    z=.70*active+np.sqrt(1-.70**2)*nuisance
    points=np.array([z+((z@u)@(g-np.eye(3)))@u.T for g in rotations])
    index=RelationalFiberConnectome({f"{namespace}:{j:03d}":p for j,p in enumerate(points)},("entity",))
    return index,np.asarray([index.anchor(i) for i in index.ids],dtype=float)


def spectral_payload(bank):
    return sum(m.operator.axes.nbytes+m.operator.core.nbytes for m in bank.models)


def context_trial(seed,matrices):
    """Actual RFC-03 learned frames vs true hidden metric coordinates.

    State observations are generated using hidden metrics (not the estimated
    charts). Fit chart preferences independently from operator pairs. Interior
    context frames and ordered paths are both withheld from transition fit.
    """
    true,_=true_metrics(seed+900)
    _,vt=manifold_world(seed+910,f"ct:{seed}:metrictrain")
    _,vc=manifold_world(seed+920,f"ct:{seed}:metriccal")
    t=[];c=[]
    for j in range(2):
        t.append(preferences(vt,true[j],CUES[j],1400,seed+930+j,f"ct:{seed}:mt:{j}")[0])
        c.append(preferences(vc,true[j],CUES[j],500,seed+940+j,f"ct:{seed}:mc:{j}")[0])
    atlas=ContextAtlas.learn(join(*t,seed=seed),join(*c,seed=seed))
    def metric(w): return (1-w)*true[0]+w*true[1]
    def frame(w):
        cue=(1-w)*CUES[0]+w*CUES[1]
        view=atlas.view(cue)
        assert view is not None
        return MetricFrame.from_view(view,SPACE)
    frames={w:frame(w) for w in (0.,.25,.5,.75,1.)}
    identity=MetricFrame.identity(DIM,SPACE)
    train=[];cal=[];raw_t=[];raw_c=[]
    n=0
    for r in ("A","B"):
        for s,d in ((0.,0.),(0.,1.),(1.,0.),(1.,1.)):
            n+=1
            tb=transitions(matrices[r],r,180,seed+1000+n,f"ct:{seed}:tr:{n}",frames[s],frames[d],metric(s),metric(d))
            cb=transitions(matrices[r],r,90,seed+1100+n,f"ct:{seed}:cal:{n}",frames[s],frames[d],metric(s),metric(d))
            train.append(tb);cal.append(cb)
            raw_t.append(Transitions(r,tb.source,tb.target,tb.events,identity,identity))
            raw_c.append(Transitions(r,cb.source,cb.target,cb.events,identity,identity))
    bank=TransportBank.learn(train,cal,max_rank=6)
    bare=TransportBank.learn(raw_t,raw_c,max_rank=6)
    dense=fit_baselines(raw_t)
    # Unseen intermediate contexts with arbitrary switching. Canonical true
    # targets from hidden action products; not learned frame roots.
    rng=np.random.default_rng(seed+1200)
    results={}
    for length in (1,4,8,16):
        errors={"learned_frame":[],"no_frame":[],"dense_no_frame":[]}
        abstain=0
        for _ in range(100):
            weights=rng.choice([.25,.5,.75],length+1)
            path=rng.choice(["A","B"],length).tolist()
            state=unit(rng.normal(size=DIM))
            a=state@root(metric(weights[0]),True)
            expected=true_path(matrices,state,path)
            target_root=root(metric(weights[-1]))
            pred=execute_route(bank,a,frames[weights[0]],
                               [Hop(r,frames[w]) for r,w in zip(path,weights[1:])],max_error=10.)
            raw=execute_route(bare,a,identity,[Hop(r,identity) for r in path],max_error=10.)
            if pred.local is None or raw.local is None:
                abstain+=1;continue
            errors["learned_frame"].append(np.linalg.norm(pred.local@target_root-expected)**2)
            errors["no_frame"].append(np.linalg.norm(raw.local@target_root-expected)**2)
            dense_prediction=baseline_path(dense,"dense",a,path)
            errors["dense_no_frame"].append(np.linalg.norm(dense_prediction@target_root-expected)**2)
        results[str(length)]={**{k:float(np.mean(v)) if v else None for k,v in errors.items()},
                              "trials":100,"abstained_either":abstain}
    # Mathematical transport property on estimated frames, not truth accuracy.
    q=unit(rng.normal(size=(64,DIM)));a=frames[0.];b=frames[.5];c_=frames[1.]
    direct=transport_frames(q,a,c_)
    via=transport_frames(transport_frames(q,a,b),b,c_)
    canon_delta=float(np.max(np.abs(a.canonical(q)-c_.canonical(direct))))
    route_equiv=float(np.max(np.abs(via-direct)))
    root_equiv=max(float(np.max(np.abs(f.dense()-atlas.view((1-w)*CUES[0]+w*CUES[1]).dense())))
                   for w,f in frames.items())
    path=["A","B","A","B"]
    start=q[0]; local=start
    for r,s,d in zip(path,(0.,.25,.75,.5),(.25,.75,.5,1.)):
        local=frames[d].local(bank.model(r).operator.apply(frames[s].canonical(local)))
    fused=execute_route(bank,start,frames[0.],[Hop(r,frames[w]) for r,w in zip(path,(.25,.75,.5,1.))],max_error=10.)
    return {"learned_charts":len(atlas.charts),"frame_ranks":[f.rank for f in frames.values()],
            "learned_operator_ranks":[m.operator.rank for m in bank.models],
            "canonical_norm_transport_max_error":canon_delta,"pure_frame_chain_max_error":route_equiv,
            "root_metric_max_error":root_equiv,"canonical_route_fusion_max_error":float(np.max(np.abs(fused.local-local))),
            "heldout_intermediate_context_mse":results,
            "unsupported_context_abstained":execute_route(bank,start,frames[0.],[Hop("A",None)]).local is None}


def trial(seed):
    matrices,u=hidden_family(seed)
    frame=MetricFrame.identity(DIM,SPACE)
    train=[transitions(m,r,600,seed+10+j,f"{seed}:train:{r}",frame,frame)
           for j,(r,m) in enumerate(matrices.items())]
    cal=[transitions(m,r,260,seed+20+j,f"{seed}:cal:{r}",frame,frame)
         for j,(r,m) in enumerate(matrices.items())]
    # Withhold dissipative action until independently confirmed birth.
    bank=TransportBank.learn(train[:2],cal[:2],max_rank=5)
    prior=bank.snapshot
    grown=bank.extend(train[2:],cal[2:])
    assert len(grown.models)==3 and bank.snapshot==prior
    assert all(a is b for a,b in zip(bank.models,grown.models))
    assert grown.extend(train[2:],cal[2:]) is grown
    baseline=fit_baselines(train)
    rotations=group(); rng=np.random.default_rng(seed+100); observation_rng=np.random.default_rng(seed+101)
    lengths=(1,2,4,8,16,32)
    evals={n:{"total":0,"ordered_correct":0,"guarded_correct":0,"guarded_wrong":0,
              "guarded_abstained":0,"translation_correct":0,"diagonal_correct":0,"dense_correct":0,
              "operator_squared_error":0.,"dense_squared_error":0.} for n in lengths}
    swap_total=swap_correct=reverse_total=reverse_recovers_source=0
    cycle=[];anchor_unchanged=True
    checkpoint_counts={"total":0,"correct":0,"wrong":0,"abstained":0,"observations":0,"final_radius_max":0.}
    for i in range(24):
        index,points=orbit(seed*100+i,u,rotations,f"{seed}:world:{i}")
        digest=index.anchor_digest()
        for length in lengths:
            counts=evals[length]
            for sample_i in range(16):
                start=int(rng.integers(len(points)));x=points[start]
                seq=tuple(rng.choice(["A","B"],length))
                expected=true_path(matrices,x,seq);target=closest(points,expected)
                pred=execute_route(grown,x,frame,[Hop(r,frame) for r in seq],max_error=10.)
                assert pred.local is not None
                hit=rank_endpoint(index,pred,frame,index.ids,require_margin=False)
                cautious=rank_endpoint(index,pred,frame,index.ids)
                counts["total"]+=1
                counts["ordered_correct"]+=int(hit.destination==index.ids[target])
                if cautious.destination is None:counts["guarded_abstained"]+=1
                elif cautious.destination==index.ids[target]:counts["guarded_correct"]+=1
                else:counts["guarded_wrong"]+=1
                for kind in ("translation","diagonal","dense"):
                    y=baseline_path(baseline,kind,x,seq)
                    counts[kind+"_correct"]+=int(closest(points,y)==target)
                counts["operator_squared_error"]+=float(np.sum((pred.local-expected)**2))
                counts["dense_squared_error"]+=float(np.sum((baseline_path(baseline,"dense",x,seq)-expected)**2))
                if length==32:
                    # Fully independent intermediate observation channel from
                    # the simulator, with bounded measurement perturbation.
                    # Never provide the final endpoint or model-predicted anchor.
                    observed=x.copy();checks=[]
                    for step,r in enumerate(seq,1):
                        observed=observed@matrices[r]
                        if step%4==0 and step<length:
                            perturb=unit(observation_rng.normal(size=DIM))*.0015
                            checks.append(Checkpoint(step,f"{seed}:world:{i}:obs:{sample_i}:{step}",
                                                     "synthetic_measurement",frame,observed+perturb,.002))
                    refreshed=execute_route(grown,x,frame,[Hop(r,frame) for r in seq],checkpoints=checks)
                    hit=rank_endpoint(index,refreshed,frame,index.ids)
                    checkpoint_counts["total"]+=1
                    checkpoint_counts["observations"]+=len(checks)
                    checkpoint_counts["final_radius_max"]=max(checkpoint_counts["final_radius_max"],refreshed.error_radius)
                    if hit.destination is None:checkpoint_counts["abstained"]+=1
                    elif hit.destination==index.ids[target]:checkpoint_counts["correct"]+=1
                    else:checkpoint_counts["wrong"]+=1
        # Same start, same labels, swapped order. Fully disjoint novel graph IDs.
        for j,x in enumerate(points):
            ab=closest(points,true_path(matrices,x,["A","B"]))
            ba=closest(points,true_path(matrices,x,["B","A"]))
            if ab==ba:continue
            swap_total+=1
            p=execute_route(grown,x,frame,[Hop("A",frame),Hop("B",frame)])
            q=execute_route(grown,x,frame,[Hop("B",frame),Hop("A",frame)])
            hp=rank_endpoint(index,p,frame,index.ids,require_margin=False)
            hq=rank_endpoint(index,q,frame,index.ids,require_margin=False)
            swap_correct+=int(hp.destination==index.ids[ab] and hq.destination==index.ids[ba])
            # Applying A forward again from A(x) is not a semantic inverse.
            a=closest(points,x@matrices["A"])
            p=execute_route(grown,points[a],frame,[Hop("A",frame)])
            h=rank_endpoint(index,p,frame,index.ids,require_margin=False)
            reverse_total+=1;reverse_recovers_source+=int(h.destination==index.ids[j])
        x=points[0]
        p=execute_route(grown,x,frame,[Hop("A",frame)]*4)
        cycle.append(float(np.linalg.norm(p.local-x)))
        anchor_unchanged &= digest==index.anchor_digest()
    for d in evals.values():
        for key in ("operator_squared_error","dense_squared_error"):d[key]/=d["total"]
    # Reusable long path, exact joint-span fusion vs individual application.
    state=unit(rng.normal(size=DIM))
    seq=tuple(rng.choice(["A","B"],64))
    comp=compile_path(grown,seq,max_rank=10)
    path=execute_route(grown,state,frame,[Hop(r,frame) for r in seq],max_error=10.)
    assert comp is not None and path.local is not None
    fused_error=float(np.linalg.norm(comp.operator.apply(state)-path.local))
    # Stability stress separate from routing: no claim of 1024-step precision.
    long=tuple(rng.choice(["A","B"],1024))
    stress=execute_route(grown,state,frame,[Hop(r,frame) for r in long],max_steps=1024,max_error=100.)
    assert stress.local is not None
    dense_stress=baseline_path(baseline,"dense",state,long)
    # Dissipation and multistep numerical prediction. No semantic inverse.
    dm=grown.model("D").operator
    x=unit(rng.normal(size=(200,DIM)));p=x.copy();y=x.copy()
    for _ in range(8):p=dm.apply(p);y=y@matrices["D"]
    collapse=float(np.linalg.norm(dm.apply(u[:,0])))
    # Uninformative relation: independent random targets in both partitions.
    nt=transitions(np.eye(DIM),"random",600,seed+700,f"{seed}:nullt",frame,frame,random_target=True)
    nc=transitions(np.eye(DIM),"random",260,seed+701,f"{seed}:nullc",frame,frame,random_target=True)
    null_rejected=grown.extend([nt],[nc]) is grown
    unknown=execute_route(grown,state,frame,[Hop("A_inverse",frame)])
    short=execute_route(grown,state,frame,[Hop("A",frame)]*10,max_macs=1)
    uncertain=execute_route(grown,state,frame,[Hop("A",frame)]*10,max_error=1e-6)
    bad_checkpoint=Checkpoint(1,f"{seed}:conflicting-observation","synthetic_measurement",frame,
                              -(state@matrices["A"]),.002)
    rejected_checkpoint=execute_route(grown,state,frame,[Hop("A",frame),Hop("B",frame)],
                                       checkpoints=[bad_checkpoint])
    cycle_hypotheses=discover_cycles(grown,["A","B"],max_depth=6,max_words=128,tolerance=.01)
    def true_cycle(word):
        b=np.eye(3,dtype=int)
        for r in word:b=b@({"A":A3,"B":B3}[r])
        return np.array_equal(b,np.eye(3,dtype=int))
    discovered_cycles={"candidates":len(cycle_hypotheses),
                       "correct":sum(true_cycle(c.relations) for c in cycle_hypotheses),
                       "words":["".join(c.relations) for c in cycle_hypotheses],
                       "false_candidates":sum(not true_cycle(c.relations) for c in cycle_hypotheses)}
    context=context_trial(seed,matrices)
    models={m.relation:{"rank":m.operator.rank,"mode":m.operator.mode,"radius":m.error_radius,
                        "validation_mse":m.validation_mse,"identity_gain":m.identity_gain,
                        "null_gain":m.null_gain,"lipschitz":m.operator.lipschitz}
            for m in grown.models}
    return {"seed":seed,"dimension":DIM,"unseen_graphs":24,"nodes_per_graph":24,
            "models":models,"endpoints_by_length":evals,"order_swap":{"total":swap_total,"both_correct":swap_correct,
                   "commuting_both_correct_max":0},
            "directionality":{"forward_again_total":reverse_total,"incorrectly_recovers_source":reverse_recovers_source,
                              "unobserved_inverse_abstained":unknown.local is None},
            "commutator_frobenius":commutator_norm(grown.model("A").operator,grown.model("B").operator),
            "four_action_cycle_mean_error":float(np.mean(cycle)),
            "cycle_discovery":discovered_cycles,"observed_checkpoint_32_steps":checkpoint_counts,
            "contradictory_checkpoint_rejected":rejected_checkpoint.reason=="observation_conflict",
            "fused_path":{"steps":len(seq),"rank":comp.operator.rank,"sequential_macs":comp.sequential_macs,
                          "fused_macs":comp.operator.macs,"equivalence_error":fused_error},
            "long_stability":{"steps":len(long),"operator_norm_drift":abs(float(np.linalg.norm(stress.local))-1),
                              "dense_norm_drift":abs(float(np.linalg.norm(dense_stress))-1)},
            "dissipation":{"eight_step_mse":float(np.mean(np.sum((p-y)**2,axis=1))),
                           "mean_final_norm":float(np.mean(np.linalg.norm(p,axis=1))),
                           "maximum_norm_increase":float(np.max(np.linalg.norm(p,axis=1)-np.linalg.norm(x,axis=1))),
                           "collapsed_axis_norm":collapse},
            "birth":{"new_relations":len(grown.models)-len(bank.models),"old_models_unchanged":all(a is b for a,b in zip(bank.models,grown.models)),
                     "random_targets_rejected":null_rejected,"replayed_evidence_no_birth":grown.extend(train[2:],cal[2:]) is grown},
            "budget":{"compute":short.reason,"uncertainty":uncertain.reason},
            "anchor_bytes_unchanged":bool(anchor_unchanged),
            "factor_bytes":spectral_payload(grown),"dense_operator_bytes":len(grown.models)*DIM*DIM*8,
            "context_transport":context}


def run():
    trials=[trial(seed) for seed in (17,41,97,121,171)]
    assert all(t["models"]["A"]["mode"]==t["models"]["B"]["mode"]=="isometry"
               and t["models"]["D"]["mode"]=="dissipative" and max(m["rank"] for m in t["models"].values())<=3
               and t["order_swap"]["both_correct"]>=.95*t["order_swap"]["total"]
               and all(v["ordered_correct"]>=.95*v["total"] and v["guarded_wrong"]<=.02*v["total"]
                       for v in t["endpoints_by_length"].values())
               and t["long_stability"]["operator_norm_drift"]<1e-8
               and t["fused_path"]["equivalence_error"]<1e-9
               and t["fused_path"]["fused_macs"]<t["fused_path"]["sequential_macs"]
               and t["dissipation"]["maximum_norm_increase"]<1e-8
               and t["birth"]["new_relations"]==1 and t["birth"]["old_models_unchanged"]
               and t["birth"]["random_targets_rejected"] and t["birth"]["replayed_evidence_no_birth"]
               and t["cycle_discovery"]["candidates"]>=2 and t["cycle_discovery"]["false_candidates"]==0
               and t["observed_checkpoint_32_steps"]["correct"]>=.75*t["observed_checkpoint_32_steps"]["total"]
               and t["observed_checkpoint_32_steps"]["wrong"]==0
               and t["contradictory_checkpoint_rejected"] and t["anchor_bytes_unchanged"]
               and t["context_transport"]["canonical_norm_transport_max_error"]<1e-9
               and t["context_transport"]["canonical_route_fusion_max_error"]<1e-9
               and t["context_transport"]["unsupported_context_abstained"]
               and all(r["learned_frame"]<r["dense_no_frame"] and r["learned_frame"]<r["no_frame"]
                       for r in t["context_transport"]["heldout_intermediate_context_mse"].values()) for t in trials)
    return {"scope":"synthetic CPU labeled transition learning; nonabelian rotation graphs; provided context cues; no native wiring or causal claims",
            "numpy":np.__version__,"trials":trials}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out");args=p.parse_args()
    res=json.dumps(run(),indent=2,sort_keys=True)
    if args.out:
        with open(args.out,"w",encoding="utf-8") as f:f.write(res+"\n")
    else:print(res)
