"""RFC-02 reproducible, synthetic and explicitly separated train/cal/test audit."""
from dataclasses import dataclass
import argparse
import json
import numpy as np

from emergent_roles import (ActivityWindow, Pulse, PredictiveGeometry, RoleBank,
                            candidate_event, role_index, virtual_fiber_kernel, _unit, _dist)

# Ground truth lives in the generator/evaluator, NEVER in the learner.
KNOWN = ("initiator","transformer","affected","instrument","recipient","observer")
NOVEL = "relay"
PHASES = 6
# Directed pulse motifs. All identities and row positions are resampled per event.
MOTIF = ((0,0,1),(0,0,5),(1,1,3),(2,3,1),(3,1,2),(3,1,5),(4,2,4),(5,4,0))
EXTRA = ((0,0,6),(4,6,4),(5,4,6))


@dataclass(frozen=True)
class Sample:
    event_id: str
    context: str
    prefix: ActivityWindow
    suffix: ActivityWindow
    truth: tuple[str, ...]
    anchor_vectors: np.ndarray


def generate(seed, count, partition, *, novel=False, nuisance=48,
             rate=22., corruption=0., gain_shift=1., persistent=.05):
    rng=np.random.default_rng(seed)
    roles=KNOWN+(NOVEL,) if novel else KNOWN
    n=len(roles)
    # Disjoint identities across partitions. Within each partition an identity
    # can play any role; independent anchor vectors are never input to RFC-02.
    ids=[f"{partition}:entity:{i}" for i in range(128)]
    anchor_table=rng.normal(size=(len(ids),64))
    out=[]
    for i in range(count):
        actors=rng.choice(len(ids),n,replace=False)
        order=rng.permutation(n)
        by_role=[ids[a] for a in actors]
        participants=tuple(by_role[j] for j in order)
        truth=tuple(roles[j] for j in order)
        gain=gain_shift*float(np.exp(rng.normal(0,.12)))
        base_state=rng.normal(size=(n,nuisance))
        def window(previous=None):
            pulses=[]
            for phase,a,b in MOTIF+(EXTRA if novel else ()):
                # Independently noisy windows; a small probability of missing pulses.
                count_=rng.poisson(rate*gain)
                if rng.random()<corruption:
                    count_ = 0
                if count_:
                    pulses.append(Pulse(phase,by_role[a],by_role[b],float(count_)))
            # Sparse random background traffic, not a role label.
            for _ in range(rng.poisson(1.0)):
                a,b=rng.choice(n,2,replace=False)
                pulses.append(Pulse(int(rng.integers(PHASES)),by_role[a],by_role[b],
                                    float(rng.poisson(1)+1)))
            local = rng.normal(size=(n,nuisance))
            state = (np.sqrt(1-persistent**2)*local+persistent*base_state)[order]
            return ActivityWindow(participants,PHASES,tuple(pulses),state)
        out.append(Sample(f"{partition}:event:{i}",f"{partition}:ctx:{i%7}",
                          window(),window(),truth,anchor_table[actors[order]]))
    return out


def flatten(samples):
    return (np.concatenate([s.prefix.features() for s in samples]),
            np.concatenate([s.suffix.features() for s in samples]),
            np.asarray([s.event_id for s in samples for _ in s.truth]),
            np.asarray([r for s in samples for r in s.truth]))


def labels(bank, x):
    return np.asarray([p.role_id or "ABSTAIN" for p in bank.predict(x)])


def contingency(truth, pred):
    ts,ps=np.unique(truth),np.unique(pred)
    a=np.zeros((len(ts),len(ps)),dtype=np.int64)
    ti={t:i for i,t in enumerate(ts)}; pi={p:i for i,p in enumerate(ps)}
    for t,p in zip(truth,pred):
        a[ti[t],pi[p]]+=1
    return ts,ps,a


def ari(truth,pred):
    _,_,a=contingency(truth,pred)
    def pair(x): return np.sum(x*(x-1)//2)
    n=pair(np.asarray([a.sum()]))
    if n==0: return 1.
    s=float(pair(a)); r=float(pair(a.sum(axis=1))); c=float(pair(a.sum(axis=0)))
    ex=r*c/n; mx=(r+c)/2
    return 1. if mx==ex and s==mx else (s-ex)/(mx-ex) if mx!=ex else 0.


def match_mapping(truth,pred):
    """Exact one-to-one assignment via bitmask DP; evaluation only, no fitting."""
    ts,ps,a=contingency(truth,pred)
    # DP over truth-role mask (small hidden simulated vocabulary).
    states={0:(0,{})}
    for j,p in enumerate(ps):
        if p=="ABSTAIN": continue
        next_states=states.copy()
        for mask,(score,mapping) in states.items():
            for i,t in enumerate(ts):
                if mask&(1<<i) or not a[i,j]: continue
                m=mask|(1<<i); k=score+int(a[i,j])
                if m not in next_states or k>next_states[m][0]:
                    next_states[m]=(k,dict(mapping,**{str(p):str(t)}))
        states=next_states
    return max(states.values(),key=lambda x:x[0])[1]


def evaluate(truth,pred,mapping):
    mapped=np.asarray([mapping.get(p,"UNKNOWN") for p in pred])
    return {"rows":len(truth),"accepted":int(np.sum(pred!="ABSTAIN")),
            "correct":int(np.sum(mapped==truth)), "ari":float(ari(truth,pred)),
            "wrong_accepted":int(np.sum((pred!="ABSTAIN")&(mapped!=truth))),
            "predicted_roles":int(len(set(pred)-{"ABSTAIN"}))}


def kmeans(x,k,seed):
    """Strong unsupervised control with true K supplied (oracle cardinality)."""
    rng=np.random.default_rng(seed)
    best=None
    for _ in range(4):
        centers=[x[rng.integers(len(x))]]
        while len(centers)<k:
            d=_dist(x,np.asarray(centers)).min(axis=1)**2
            j=rng.choice(len(x),p=d/d.sum()) if d.sum()>1e-12 else rng.integers(len(x))
            centers.append(x[j])
        c=np.asarray(centers)
        for _ in range(45):
            a=np.argmin(_dist(x,c),axis=1)
            new=_unit(np.asarray([x[a==j].mean(axis=0) if np.any(a==j) else
                                  x[rng.integers(len(x))] for j in range(k)]))
            if np.linalg.norm(new-c)<1e-6: c=new;break
            c=new
        loss=float(np.sum(_dist(x,c).min(axis=1)**2))
        if best is None or loss<best[0]: best=(loss,c)
    return best[1]


def cluster_labels(x,centers):
    return np.asarray([f"cluster:{j}" for j in np.argmin(_dist(x,centers),axis=1)])


def trial(seed, train_count=320, cal_count=100, test_count=140):
    train=generate(seed,train_count,f"s{seed}:train")
    cal=generate(seed+1000,cal_count,f"s{seed}:cal")
    test=generate(seed+2000,test_count,f"s{seed}:test")
    x,y,events,_=flatten(train)
    xc,yc,ec,tc=flatten(cal)
    xt,yt,_,tt=flatten(test)
    # Distinct event IDs & anchor namespaces; hidden roles never passed to fit.
    assert not set(events)&{s.event_id for s in test}
    assert not {p for s in train for p in s.prefix.participants}&{p for s in test for p in s.prefix.participants}
    geometry=PredictiveGeometry.learn(x,y,energy=.90)
    bank=RoleBank.fit(geometry,x,events,xc,ec,calibration_future=yc,seed=seed)
    pred_cal=labels(bank,xc)
    mapping=match_mapping(tc,pred_cal)
    result=evaluate(tt,labels(bank,xt),mapping)
    raw=PredictiveGeometry.raw(x)
    # Same discovery mechanism + budget, only predictive metric removed.
    try:
        raw_bank=RoleBank.fit(raw,x,events,xc,ec,seed=seed)
        raw_result=evaluate(tt,labels(raw_bank,xt),match_mapping(tc,labels(raw_bank,xc)))
        raw_count=len(raw_bank.prototypes)
    except ValueError as exc:
        raw_result=evaluate(tt,np.full(len(tt),"ABSTAIN"),{})
        raw_count=0
    other_controls={}
    for name,g,a,b,c in (
            ("pca_same_rank",PredictiveGeometry.pca(x,geometry.rank),x,xc,xt),
            ("flux_only",PredictiveGeometry.raw(x[:,:2*PHASES]),x[:,:2*PHASES],
             xc[:,:2*PHASES],xt[:,:2*PHASES])):
        try:
            control=RoleBank.fit(g,a,events,b,ec,seed=seed)
            other_controls[name]={"discovered":len(control.prototypes),
                                  **evaluate(tt,labels(control,c),match_mapping(tc,labels(control,b)))}
        except ValueError:
            other_controls[name]={"discovered":0,**evaluate(tt,np.full(len(tt),"ABSTAIN"),{})}
    # Oracle K given to raw, predictive, and anchor-only spherical kmeans.
    kmeans_results={}
    for name,a,b,c in (("raw_k_oracle",raw.project(x),raw.project(xc),raw.project(xt)),
                       ("predictive_k_oracle",geometry.project(x),geometry.project(xc),geometry.project(xt)),
                       ("identity_k_oracle",_unit(np.concatenate([s.anchor_vectors for s in train])),
                        _unit(np.concatenate([s.anchor_vectors for s in cal])),
                        _unit(np.concatenate([s.anchor_vectors for s in test])))):
        centers=kmeans(a,len(KNOWN),seed)
        m=match_mapping(tc,cluster_labels(b,centers))
        kmeans_results[name]=evaluate(tt,cluster_labels(c,centers),m)
    # Independent random future pairing: controls accidental high-dimensional correlations.
    shuffled=PredictiveGeometry.learn(x,y[np.random.default_rng(seed).permutation(len(y))],energy=.90)
    shuffle_rejected=False
    try:
        RoleBank.fit(shuffled,x,events,xc,ec,calibration_future=yc,seed=seed)
    except ValueError as exc:
        shuffle_rejected=str(exc)=="predictive gain gate failed"
    mse,null=geometry.future_mse(xt,yt)
    shuffle_mse,_=shuffled.future_mse(xt,yt)
    # Unseen seventh functional motif; extension sees only unlabeled prefix windows.
    novelty=generate(seed+3000,70,f"s{seed}:birth",novel=True)
    novel_test=generate(seed+4000,90,f"s{seed}:noveltest",novel=True)
    xn,_,en,tn=flatten(novelty)
    xnt,_,_,tnt=flatten(novel_test)
    before=bank.digest()
    old_preds=labels(bank,xt)
    extended=bank.extend(xn,en,seed=seed+1)
    assert before==bank.digest()
    old_centers_unchanged=all(a is b for a,b in zip(bank.prototypes,extended.prototypes))
    birth_predictions=labels(extended,xn)
    new_ids=set(extended.role_ids)-set(bank.role_ids)
    # Evaluation mapping from adaptation rows, without touching existing mappings.
    new_map=dict(mapping)
    mask=np.isin(birth_predictions,list(new_ids)) & ~np.isin(tn,list(mapping.values()))
    if np.any(mask):
        new_map.update(match_mapping(tn[mask],birth_predictions[mask]))
    before_n=labels(bank,xnt)
    after_n=labels(extended,xnt)
    novel_mask=tnt==NOVEL
    new_correct=sum(new_map.get(p)==NOVEL for p in after_n[novel_mask])
    # Negative control: duplicate one event many times cannot manufacture support.
    one=bank.extend(np.tile(xn[:len(KNOWN)+1],(30,1)),
                    [en[0]]*(30*(len(KNOWN)+1)),seed=seed)
    # Shifted gain and lost pulses: evaluate risk/coverage, not a pass by fiat.
    shifted=generate(seed+5000,test_count,f"s{seed}:shift",corruption=.18,gain_shift=.72)
    xsh,_,_,tsh=flatten(shifted)
    shift=evaluate(tsh,labels(bank,xsh),mapping)
    # All held-out events, not just one receipt. Track identities independently
    # of role and verify byte-identical anchors after insertion and role growth.
    anchors={}
    for sample in test:
        for i,a in zip(sample.prefix.participants,sample.anchor_vectors):
            if i in anchors:
                np.testing.assert_array_equal(anchors[i],a)
            anchors[i]=a
    index=role_index(bank,anchors)
    digest=index.anchor_digest()
    receipts=0
    entity_roles={i:set() for i in anchors}
    for sample in test:
        for i,p in zip(sample.prefix.participants,bank.predict(sample.prefix.features())):
            if p.role_id is not None: entity_roles[i].add(p.role_id)
        ev=candidate_event(bank,sample.event_id,sample.context,"synthetic",sample.prefix)
        if ev:
            index.add(ev)
            assert not index.exact(ev.context,ev.bindings)
            assert index.exact(ev.context,ev.bindings,statuses=["geometric_candidate"])==(ev,)
            receipts+=1
    bigger=role_index(extended,anchors)
    assert digest==index.anchor_digest()==bigger.anchor_digest()
    p=(bank.role_ids[0],next(iter(anchors)));q=(bank.role_ids[1],next(iter(anchors)))
    assert virtual_fiber_kernel(bank,index,p,q)==virtual_fiber_kernel(extended,bigger,p,q)
    return {"seed":seed,"train_events":len(train),"cal_events":len(cal),"test_events":len(test),
            "input_dimensions":x.shape[1],"learned_rank":geometry.rank,
            "predictive_energy_fraction":geometry.explained,"roles_discovered":len(bank.prototypes),
            "prediction_mse":mse,"null_mse":null,"shuffled_future_mse":shuffle_mse,
            "rfc02":result,"raw_same_bank":raw_result,"raw_roles_discovered":raw_count,
            **kmeans_results,**other_controls,"perturbed":shift,
            "calibration_predictive_gain":bank.calibration_gain,"shuffled_future_gate_rejected":shuffle_rejected,
            "novelty":{"new_roles":len(new_ids),"pre_birth_novel_abstain":int(np.sum(before_n[novel_mask]=="ABSTAIN")),
                       "novel_rows":int(novel_mask.sum()),"post_birth_novel_correct":int(new_correct),
                       "post_birth_all":evaluate(tnt,after_n,new_map),
                       "old_centers_unchanged":old_centers_unchanged,
                       "old_test_prediction_changes":int(np.sum(labels(extended,xt)!=old_preds)),
                       "duplicate_event_births":len(one.prototypes)-len(bank.prototypes),
                       "replayed_birth_events_new_roles":len(extended.extend(xn,en).prototypes)-len(extended.prototypes)},
            "anchor_bytes_unchanged":True,"mapping_eval_only":mapping,
            "anchor_identities":len(anchors),"identities_with_multiple_roles":sum(len(r)>1 for r in entity_roles.values()),
            "candidate_event_receipts":receipts,
            "projection_macs_unfused":x.shape[1]*y.shape[1]+y.shape[1]*geometry.rank,
            "projection_macs_fused":x.shape[1]*geometry.rank}

def run():
    trials=[trial(s) for s in (17,41,97,121,171)]
    assert all(t["roles_discovered"]==len(KNOWN) and t["rfc02"]["correct"]>=.90*t["rfc02"]["rows"]
               and t["rfc02"]["wrong_accepted"]<=.02*t["rfc02"]["rows"]
               and t["shuffled_future_gate_rejected"] and t["novelty"]["new_roles"]==1
               and t["novelty"]["post_birth_novel_correct"]>=.90*t["novelty"]["novel_rows"]
               and t["novelty"]["duplicate_event_births"]==t["novelty"]["replayed_birth_events_new_roles"]==0
               and t["novelty"]["old_centers_unchanged"] for t in trials)
    return {"scope":"synthetic CPU pulse motifs; no lexical semantics, training/native wiring or GPU benchmark",
            "numpy":np.__version__,"trials":trials}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out")
    args=p.parse_args()
    res=json.dumps(run(),indent=2,sort_keys=True)
    if args.out:
        with open(args.out,"w",encoding="utf-8") as f: f.write(res+"\n")
    else: print(res)
