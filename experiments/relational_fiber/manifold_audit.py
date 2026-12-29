"""RFC-03: disjoint identities, observed preferences and continuous cue transfer.

All hidden metrics and context names are generator/evaluator only.
The learner sees cues, event IDs and observed preferences, never true axes.
"""
import argparse
import json
import numpy as np
from connectome import RelationalFiberConnectome
from contextual_manifolds import (Preferences, ContextAtlas, LowRankMetric,
                                  Neuromodulation, fit_metric, metrics, rank_anchors)

DIM=24
CUES=(np.array([-1.,0.]),np.array([1.,0.]),np.array([0.,1.65]))


def world(seed,namespace,n=360,dim=DIM):
    rng=np.random.default_rng(seed)
    anchors={f"{namespace}:{i:04d}":rng.normal(size=dim) for i in range(n)}
    index=RelationalFiberConnectome(anchors,("participant",))
    return index,np.asarray([index.anchor(i) for i in index.ids],dtype=float)


def true_metrics(seed,dim=DIM):
    rng=np.random.default_rng(seed)
    u,_=np.linalg.qr(rng.normal(size=(dim,6)))
    mats=[np.eye(dim)+(u[:,2*j:2*j+2]*np.array([7.5,4.0]))@u[:,2*j:2*j+2].T for j in range(3)]
    return mats,u


def batch(vectors,matrix,cue,count,seed,partition,*,triples=None,jitter=.033):
    rng=np.random.default_rng(seed)
    if triples is None:
        triples=np.asarray([rng.choice(len(vectors),3,replace=False) for _ in range(count)])
    a,b,c=(vectors[triples[:,j]] for j in range(3))
    def sq(d):return np.sum((d@matrix)*d,axis=1)
    prefer_b=sq(b-a)<sq(c-a)
    p=np.where(prefer_b[:,None],b,c);n=np.where(prefer_b[:,None],c,b)
    # Cue is available independently before observing the chosen endpoint.
    x=np.asarray(cue)+rng.normal(0,jitter,(len(a),len(cue)))
    return Preferences(x,a,p,n,tuple(f"{partition}:{i}" for i in range(len(a)))),triples,prefer_b


def join(*batches,seed=1):
    rng=np.random.default_rng(seed)
    order=rng.permutation(sum(map(len,batches)))
    events=sum((b.events for b in batches),())
    return Preferences(*[np.concatenate([getattr(b,k) for b in batches])[order]
                         for k in ("cues","reference","preferred","alternative")],
                       tuple(events[i] for i in order))


def view_margins(atlas,b,modulation=Neuromodulation(),nearest=False):
    p,n=b.differences()
    margins=[];indices=[]
    for i,c in enumerate(b.cues):
        view=atlas.view(c,modulation)
        if view is None:
            continue
        if nearest:
            chart=min(atlas.charts,key=lambda x:np.linalg.norm(c-x.cue))
            view=atlas.pinned(chart.chart_id,modulation)
        margins.append(float(view.squared(n[i])-view.squared(p[i])))
        indices.append(i)
    return np.asarray(margins),np.asarray(indices,dtype=int)


def selective(atlas,b):
    margins,idx=view_margins(atlas,b)
    floors=np.asarray([atlas.view(b.cues[i]).confidence_floor for i in idx])
    chosen=np.abs(margins)>=floors
    m=margins[chosen]
    return {"total":len(b),"accepted":len(m),"correct":int(np.sum(m>1e-10)),
            "wrong_accepted":int(np.sum(m<=1e-10)),"abstained":len(b)-len(m)}


def evaluate_atlas(atlas,b,modulation=Neuromodulation(),nearest=False):
    m,idx=view_margins(atlas,b,modulation,nearest)
    r=metrics(m) if len(m) else {"loss":None,"accuracy":0.,"ties":0,"rows":0}
    return {**r,"total":len(b),"accepted":len(m),"correct":int(np.sum(m>1e-10)),
            "wrong_accepted":int(np.sum(m<-1e-10)),"abstained":len(b)-len(m)}


def evaluate_metric(model,b):
    if model is None:model=LowRankMetric.identity(b.dim)
    m=model.preference_margins(b)
    return {**metrics(m),"total":len(b),"accepted":len(b),"correct":int(np.sum(m>1e-10)),
            "wrong_accepted":int(np.sum(m<-1e-10)),"abstained":0}


def trial(seed):
    truth,hidden=true_metrics(seed)
    tr,vt=world(seed+10,f"{seed}:train")
    ca,vc=world(seed+20,f"{seed}:cal")
    te,ve=world(seed+30,f"{seed}:test")
    assert set(tr.ids).isdisjoint(te.ids) and set(ca.ids).isdisjoint(te.ids)
    train=[];cal=[];test=[]
    for j in range(2):
        train.append(batch(vt,truth[j],CUES[j],1400,seed+100+j,f"{seed}:train:{j}")[0])
        cal.append(batch(vc,truth[j],CUES[j],500,seed+200+j,f"{seed}:cal:{j}")[0])
        test.append(batch(ve,truth[j],CUES[j],650,seed+300+j,f"{seed}:test:{j}")[0])
    t=join(*train,seed=seed);v=join(*cal,seed=seed)
    atlas=ContextAtlas.learn(t,v,max_rank=4)
    if len(atlas.charts)!=2:
        raise AssertionError(f"expected two supported charts, found {len(atlas.charts)}")
    digest=atlas.digest(); anchor_digest=te.anchor_digest()
    bt=join(*test,seed=seed)
    global_model,_=fit_metric(t,v,max_rank=4)
    controls={"fixed_euclidean":evaluate_metric(None,bt),
              "global_learned":evaluate_metric(global_model,bt),
              "context_low_rank":evaluate_atlas(atlas,bt)}
    for kind,kwargs in (("context_diagonal",{"diagonal":True,"max_rank":4}),
                        ("context_full_spectral",{"max_rank":DIM})):
        results=[]
        for j in range(2):
            model,_=fit_metric(train[j],cal[j],**kwargs)
            results.append(evaluate_metric(model,test[j]))
        controls[kind]={"correct":sum(x["correct"] for x in results),"total":sum(x["total"] for x in results),
                        "loss":float(np.mean([x["loss"] for x in results]))}
    # Identical comparison triples with opposite true preferences across contexts.
    b0,triples,s0=batch(ve,truth[0],CUES[0],1000,seed+400,f"{seed}:swap0",jitter=0)
    b1,_,s1=batch(ve,truth[1],CUES[1],1000,seed+401,f"{seed}:swap1",triples=triples,jitter=0)
    changed=s0!=s1
    m0,_=view_margins(atlas,b0);m1,_=view_margins(atlas,b1)
    swap={"pairs":int(changed.sum()),"both_correct":int(np.sum(changed&(m0>0)&(m1>0))),
          "identity_static_max_both":0}
    # Verify actual RFC-01 index ranking with the same unchanged anchor vectors.
    ranked_correct=0
    for i in np.flatnonzero(changed)[:80]:
        a,b,c=(te.ids[j] for j in triples[i])
        q0=rank_anchors(te,atlas,CUES[0],a,[b,c],top_k=1)
        q1=rank_anchors(te,atlas,CUES[1],a,[b,c],top_k=1)
        assert q0[0].evidence==q1[0].evidence=="geometric_candidate"
        ranked_correct+=q0[0].identity==(b if s0[i] else c) and q1[0].identity==(b if s1[i] else c)
    # Context interpolation: held-out interior cues, never calibrated as labels.
    interiors=[]
    for j,weight in enumerate((.20,.50,.80)):
        matrix=(1-weight)*truth[0]+weight*truth[1]
        cue=(1-weight)*CUES[0]+weight*CUES[1]
        interiors.append(batch(ve,matrix,cue,500,seed+500+j,f"{seed}:interior:{j}",jitter=.025)[0])
    bi=join(*interiors,seed=seed)
    interpolation={"blend":evaluate_atlas(atlas,bi),"nearest":evaluate_atlas(atlas,bi,nearest=True),
                   "global":evaluate_metric(global_model,bi),"identity":evaluate_metric(None,bi)}
    # Budget modulation is a bounded gain, not native chemistry. Report rather
    # than assume monotonic accuracy.
    modulation={str(g):evaluate_atlas(atlas,bt,Neuromodulation(g,1.)) for g in (0.,.5,1.)}
    # Novel chart: previously unseen cue and independent direction. No inference
    # before sufficient observed/calibration preferences.
    _,vb=world(seed+40,f"{seed}:birth")
    _,vbc=world(seed+50,f"{seed}:birthcal")
    ntrain=batch(vb,truth[2],CUES[2],1400,seed+600,f"{seed}:birthtrain")[0]
    ncal=batch(vbc,truth[2],CUES[2],500,seed+601,f"{seed}:birthcal")[0]
    ntest=batch(ve,truth[2],CUES[2],650,seed+602,f"{seed}:birthtest")[0]
    before=evaluate_atlas(atlas,ntest)
    grown=atlas.extend(ntrain,ncal)
    after=evaluate_atlas(grown,ntest)
    old_chart_exact=all(a is b for a,b in zip(atlas.charts,grown.charts))
    previous,_=view_margins(atlas,bt);later,_=view_margins(grown,bt)
    drift=int(np.sum((previous>0)!=(later>0)))
    pinned_equal=all(np.array_equal(atlas.pinned(c.chart_id).dense(),grown.pinned(c.chart_id).dense())
                     for c in atlas.charts)
    replayed=grown.extend(ntrain,ncal) is grown
    too_few=atlas.extend(ntrain.subset(np.arange(20)),ncal.subset(np.arange(20))) is atlas
    # Learned basis innovation (not raw anchor dimensional growth).
    span=np.concatenate([c.metric.axes for c in atlas.charts],axis=1)
    u,s,_=np.linalg.svd(span,full_matrices=False)
    span=u[:,s>1e-8]
    innovation=None
    if len(grown.charts)>len(atlas.charts):
        axis=grown.charts[-1].metric.axes
        innovation=float(np.sum((axis-span@(span.T@axis))**2)/max(axis.shape[1],1))
    # Local non-destructive refinement; fresh replay independent of new learning.
    j=0; cid=min(atlas.charts,key=lambda c:np.linalg.norm(c.cue-CUES[j])).chart_id
    _,vr=world(seed+60,f"{seed}:refresh")
    _,vrc=world(seed+70,f"{seed}:refreshcal")
    _,vp=world(seed+80,f"{seed}:replay")
    refresh=batch(vr,truth[j],CUES[j],2400,seed+700,f"{seed}:refresh")[0]
    rc=batch(vrc,truth[j],CUES[j],800,seed+701,f"{seed}:refreshcal")[0]
    replay=batch(vp,truth[j],CUES[j],1000,seed+702,f"{seed}:protected")[0]
    good=atlas.refine(cid,refresh,rc,replay)
    # Incompatible new evidence from the other context, misrouted into cue 0.
    conflict=batch(vr,truth[1],CUES[j],2400,seed+703,f"{seed}:conflict")[0]
    conflict_cal=batch(vrc,truth[1],CUES[j],800,seed+704,f"{seed}:conflictcal")[0]
    bad=atlas.refine(cid,conflict,conflict_cal,replay,eta=.45)
    # Allow a larger still finite step so the independent replay gate itself,
    # rather than only the trust gate, sees and rejects the conflict.
    bad_replay=atlas.refine(cid,conflict,conflict_cal,replay,eta=.45,max_delta=4.)
    # Uninformative targets: random choice labels, same cue/anchor distributions.
    def randomize(b,seed):
        rng=np.random.default_rng(seed);flip=rng.random(len(b))<.5
        return Preferences(b.cues,b.reference,np.where(flip[:,None],b.alternative,b.preferred),
                           np.where(flip[:,None],b.preferred,b.alternative),b.events)
    null_rejected=False
    try:
        ContextAtlas.learn(randomize(t,seed+800),randomize(v,seed+801),max_rank=4)
    except ValueError as exc:
        null_rejected=str(exc)=="no independently supported context chart"
    wrong_cue=Preferences(-bt.cues,bt.reference,bt.preferred,bt.alternative,bt.events)
    # Old snapshot remains byte identical regardless of mutation proposal.
    assert atlas.digest()==digest and te.anchor_digest()==anchor_digest
    def decision(x):
        return {"committed":x.committed,"reason":x.reason,**x.details}
    ood=[atlas.view(np.array([0.,3.])) is None,atlas.view(np.array([4.,0.])) is None]
    return {"seed":seed,"dimension":DIM,"known_charts":len(atlas.charts),
            "ranks":[c.metric.rank for c in atlas.charts],
            "chart_gains":[c.calibration_gain for c in atlas.charts],
            "controls":controls,"conflicting_context_pairs":swap,
            "selective_margin":selective(atlas,bt),"wrong_context":evaluate_atlas(atlas,wrong_cue),
            "random_preference_gate_rejected":null_rejected,
            "confidence_calibration":[{"threshold":c.margin_floor if np.isfinite(c.margin_floor) else None,
                                       "risk":c.margin_risk,"support":c.margin_support} for c in atlas.charts],
            "indexed_pair_checks":min(80,int(changed.sum())),"indexed_pair_correct":int(ranked_correct),
            "continuous_interpolation":interpolation,"modulation":modulation,
            "novelty":{"before":before,"after":after,"new_charts":len(grown.charts)-len(atlas.charts),
                       "old_chart_objects_unchanged":old_chart_exact,"pinned_metrics_unchanged":pinned_equal,
                       "old_dynamic_prediction_changes":drift,"old_dynamic_test_rows":len(bt),
                       "new_axis_innovation":innovation,"replayed_evidence_no_birth":replayed,
                       "insufficient_support_no_birth":too_few},
            "local_update":{"refresh":decision(good),"conflicting":decision(bad),
                            "old_snapshot_unchanged":True,"conflicting_replay_ablation":decision(bad_replay)},
            "out_of_hull_abstentions":sum(ood),"anchors_unchanged":True,
            "active_factor_bytes":sum(c.metric.axes.nbytes+c.metric.delta.nbytes for c in atlas.charts),
            "dense_metric_bytes":len(atlas.charts)*DIM*DIM*8}


def run():
    trials=[trial(seed) for seed in (17,41,97,121,171)]
    assert all(t["known_charts"]==2 and max(t["ranks"])<=4
               and t["controls"]["context_low_rank"]["correct"] >=
                   t["controls"]["fixed_euclidean"]["correct"] + .05*t["controls"]["fixed_euclidean"]["total"]
               and t["continuous_interpolation"]["blend"]["correct"] >
                   t["continuous_interpolation"]["nearest"]["correct"]
               and t["random_preference_gate_rejected"]
               and t["novelty"]["new_charts"]==1
               and t["novelty"]["before"]["accepted"]==0
               and t["novelty"]["after"]["correct"]>=.78*t["novelty"]["after"]["total"]
               and t["novelty"]["old_chart_objects_unchanged"] and t["novelty"]["pinned_metrics_unchanged"]
               and t["novelty"]["old_dynamic_prediction_changes"]<=.02*t["novelty"]["old_dynamic_test_rows"]
               and t["novelty"]["replayed_evidence_no_birth"] and t["novelty"]["insufficient_support_no_birth"]
               and not t["local_update"]["conflicting"]["committed"]
               and t["local_update"]["conflicting_replay_ablation"]["reason"]=="protected_replay"
               and t["out_of_hull_abstentions"]==2 and t["anchors_unchanged"] for t in trials)
    assert sum(t["local_update"]["refresh"]["committed"] for t in trials)>=4
    return {"scope":"synthetic CPU preference routing; explicit cues and observed comparisons; no native learning or causal claims",
            "numpy":np.__version__,"trials":trials}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out");args=p.parse_args()
    res=json.dumps(run(),indent=2,sort_keys=True)
    if args.out:
        with open(args.out,"w",encoding="utf-8") as f:f.write(res+"\n")
    else:print(res)
