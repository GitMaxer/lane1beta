"""Matched synthetic branch-geometry and causal conductance panel.

This is an isolated known stationary/interfering response law, NOT Flat,
native semantics, physical ticks, EOS or language generation. Each synthetic
world's hidden response law is explicitly specialist-aligned; this tests
learnability of that geometry, not an unbiased natural data distribution.
All arms share the same 64-contact native-shaped mask, frozen native weights,
fit/held observations, post-projection correction norm bound, 64 scalar m
parameters, and at most four changed contact coefficients per event.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from .agn import AGNEncoder
from .contact_transport import ContactProjector
from .conductance import AGDConductance,ChemistrySample


SEEDS=tuple(range(2701,2709))
FIT_OLD=256
FIT_NEW=192
HELD=96
N=8
DOSE=1.0
BRANCHES=7
D=64
ARMS=("specialized_adaptive","specialized_protected","specialized_frozen",
      "specialized_shuffled_feedback","unified_adaptive","unified_frozen")
OLD_ACTIVE=(True,True,False,True,False,False,False)
NEW_ACTIVE=(False,True,True,False,False,True,False)
CHEM=ChemistrySample(.9,.1,.8,.7,1.0)


def _sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-30.,30.)))


def _normalize(x,norm=1.):
    return (np.asarray(x)*float(norm)/max(float(np.linalg.norm(x)),1e-12)).astype(np.float32)


def _cap(x):
    return (x*min(1.0,DOSE/max(float(np.linalg.norm(x)),1e-12))).astype(np.float32)


def _mask(rng):
    branches=rng.permutation(np.tile(np.arange(BRANCHES),10)[:D])
    return np.arange(BRANCHES)[:,None]==branches[None,:]


def _prob(contact,w,bias):
    u=np.sum(contact.astype(np.float64)*w,axis=-1)
    # A local nonlinear branch/soma response, explicit synthetic law.
    # No vocabulary columns, target IDs or external decoder.
    p=_sigmoid(3.0*np.tanh(u).sum()+bias)
    return u,p


def _case(rng,encoder,projector,act,teacher,w,bias):
    fields=tuple(_normalize(rng.standard_normal(D)) for _ in range(3))
    geometry=encoder.encode(fields,active_lanes=act)
    lanes=geometry.current
    expanded=np.zeros_like(lanes)
    n=sum(act)
    common=lanes[np.asarray(act)].sum(0)
    # Same aggregate logical energy; same branch mask and physical budget. This
    # is intentionally a lossy unified/averaging control, not the native VSA.
    expanded[np.asarray(act)]=_normalize(common,np.linalg.norm(lanes)/np.sqrt(n))
    typed=projector.project(lanes,active=act,mode="balanced",budget=D).branch_values
    unified=projector.project(expanded,active=act,mode="balanced",budget=D).branch_values
    typed=_normalize(typed,DOSE)
    unified=_normalize(unified,DOSE)
    truth=_cap(typed*teacher)
    _,p=_prob(truth,w,bias)
    s=rng.random(N)<p
    return dict(typed=typed,unified=unified,p=p,spikes=s)


def _predict(c,case,w,bias,mode):
    delivered=_cap(c.modulate(case[mode]))
    u,p=_prob(delivered,w,bias)
    branch=np.broadcast_to(_sigmoid(2*u)[None,None,:],(1,N,BRANCHES)).astype(np.float32)
    on=np.broadcast_to((u>.10)[None,None,:],branch.shape)
    return delivered,p,branch,on


def _evaluate(c,rows,w,bias,mode):
    start=time.perf_counter()
    squared=absolute=ce=0.0
    doses=[]; contacts=[]
    for case in rows:
        delivered,p,_,_=_predict(c,case,w,bias,mode)
        truth=case["p"]
        squared+=float(np.sum((p-truth)**2))
        absolute+=float(np.sum(np.abs(p-truth)))
        pp=np.clip(p,1e-8,1-1e-8)
        ce+=float(np.sum(-truth*np.log(pp)-(1-truth)*np.log(1-pp)))
        doses.append(float(np.linalg.norm(delivered)))
        contacts.append(int(np.count_nonzero(delivered)))
    n=len(rows)*N
    return dict(events=len(rows),soma_samples=n,mse=squared/n,mae=absolute/n,
                expected_bce=ce/n,mean_dose=float(np.mean(doses)),
                contacts_total=int(sum(contacts)),elapsed_seconds=time.perf_counter()-start)


def _fit(c,rows,w,bias,arm,tick0=0):
    start=time.perf_counter()
    changed=accepted=0
    norm_sum=norm_max=0.0
    statuses={}
    mode="unified" if arm.startswith("unified") else "typed"
    frozen=arm.endswith("frozen")
    shuffled=arm.endswith("shuffled_feedback")
    for i,case in enumerate(rows):
        delivered,p,branch,on=_predict(c,case,w,bias,mode)
        if frozen:
            continue
        # The sham intentionally substitutes another synthetic event's observed
        # soma while preserving identical update calls; never native evidence.
        actual=rows[(i+len(rows)//2)%len(rows)]["spikes"] if shuffled else case["spikes"]
        tick=tick0+i+1
        e=c.observe(tick,delivered,w,branch,on,actual[None,:],p[None,:],CHEM)
        u=c.settle(e,current_tick=tick)
        statuses[u.status]=statuses.get(u.status,0)+1
        accepted+=int(u.accepted)
        changed+=u.changed_contacts
        norm_sum+=u.update_norm
        norm_max=max(norm_max,u.update_norm)
        if u.changed_contacts>4 or u.update_norm>.080002:
            raise RuntimeError("sparse/trust budget violated")
    return dict(events=len(rows),fit_receipts=0 if frozen else len(rows),
                accepted=accepted,changed_contacts=changed,
                update_norm_sum=norm_sum,update_norm_max=norm_max,
                statuses=statuses,elapsed_seconds=time.perf_counter()-start)


def world(seed):
    rng=np.random.default_rng(seed)
    mask=_mask(rng)
    w=(rng.standard_normal((BRANCHES,D))*.75*mask).astype(np.float32)
    w_digest=w.tobytes()
    bias=rng.normal(0,.35,N)
    encoder=AGNEncoder(seed=seed)
    projector=ContactProjector(mask,seed=seed+200)
    # Two conflicting hidden local conductance configurations; they reuse
    # relation lane 1, so a transfer can damage old observations.
    old=(1.+.5*rng.choice([-1.,1.],size=(BRANCHES,D)))*mask
    new=(1.+.5*rng.choice([-1.,1.],size=(BRANCHES,D)))*mask
    new[1]=np.where(mask[1],2.-old[1],0.)
    separate=[np.random.default_rng(seed+k) for k in (10000,20000,30000,40000)]
    with_data=lambda n,idx,active,teacher:[_case(separate[idx],encoder,projector,active,teacher,w,bias)
                                         for _ in range(n)]
    train_old=with_data(FIT_OLD,0,OLD_ACTIVE,old)
    train_new=with_data(FIT_NEW,1,NEW_ACTIVE,new)
    held_old=with_data(HELD,2,OLD_ACTIVE,old)
    held_new=with_data(HELD,3,NEW_ACTIVE,new)
    outcomes={}
    for arm in ARMS:
        c=AGDConductance(mask)
        mode="unified" if arm.startswith("unified") else "typed"
        before=_evaluate(c,held_old,w,bias,mode)
        fit_old=_fit(c,train_old,w,bias,arm)
        after_old=_evaluate(c,held_old,w,bias,mode)
        before_new=_evaluate(c,held_new,w,bias,mode)
        protection=np.zeros((BRANCHES,D),bool)
        if arm=="specialized_protected":
            change=np.abs(c.multipliers-mask.astype(np.float32)).ravel()
            ids=np.argsort(-change,kind="stable")
            chosen=[int(i) for i in ids if change[i]>0.][:8]
            protection.ravel()[chosen]=True
            c.protect_contacts(protection)
        protected_before=c.multipliers[protection].copy()
        old_image=c.multipliers.copy()
        fit_new=_fit(c,train_new,w,bias,arm,tick0=FIT_OLD)
        after_new=_evaluate(c,held_new,w,bias,mode)
        old_retest=_evaluate(c,held_old,w,bias,mode)
        changed_new=np.abs(c.multipliers-old_image)
        protected_exact=int(np.count_nonzero(c.multipliers[protection]==protected_before))
        if protected_exact!=int(protection.sum()):
            raise RuntimeError("protected previous contact changed")
        if w.tobytes()!=w_digest:
            raise RuntimeError("native-shaped contact weight mutated")
        outcomes[arm]=dict(before_old=before,after_old=after_old,before_new=before_new,
                           after_new=after_new,old_retest=old_retest,
                           fit_old=fit_old,fit_new=fit_new,
                           parameters_bytes=c.parameter_bytes,state_bytes=c.state_bytes,
                           pending_receipt_bytes=c.receipt_bytes,
                           min_multiplier=float(c.parameters.min()),
                           max_multiplier=float(c.parameters.max()),
                           protected_contacts=int(protection.sum()),protected_exact=protected_exact,
                           shared_lane1_drift=float(np.linalg.norm(changed_new[1])),
                           all_contact_drift=float(np.linalg.norm(changed_new)),
                           final_digest=c.digest)
    return dict(seed=seed,arms=outcomes,native_weights_unchanged=True,
                branch_contact_counts=mask.sum(-1).tolist())


def run():
    start=time.perf_counter()
    worlds=[world(seed) for seed in SEEDS]
    aggregate={}
    for arm in ARMS:
        rows=[w["arms"][arm] for w in worlds]
        aggregate[arm]=dict(
            **{name+"_mse":float(np.mean([r[name]["mse"] for r in rows]))
               for name in ("before_old","after_old","old_retest","before_new","after_new")},
            **{name+"_mae":float(np.mean([r[name]["mae"] for r in rows]))
               for name in ("before_old","after_old","old_retest","before_new","after_new")},
            accepted_old=sum(r["fit_old"]["accepted"] for r in rows),
            accepted_new=sum(r["fit_new"]["accepted"] for r in rows),
            changed_old=sum(r["fit_old"]["changed_contacts"] for r in rows),
            changed_new=sum(r["fit_new"]["changed_contacts"] for r in rows),
            protected_contacts=sum(r["protected_contacts"] for r in rows),
            protected_exact=sum(r["protected_exact"] for r in rows),
            shared_lane1_drift=float(np.mean([r["shared_lane1_drift"] for r in rows])),
            old_improvement_seed_count=sum(r["after_old"]["mse"]<r["before_old"]["mse"] for r in rows),
            new_improvement_seed_count=sum(r["after_new"]["mse"]<r["before_new"]["mse"] for r in rows))
    return dict(schema="agd-contact-plasticity-synthetic-v1",
                qualification="synthetic specialist-aligned closed form response law; not native",
                native_physical_ticks=0,seeds=list(SEEDS),
                fixed_design=dict(fit_old=FIT_OLD,fit_new=FIT_NEW,held_per_stage=HELD,
                                  somatic_units=N,physical_contact_budget=D,
                                  max_changed_contacts_per_event=4,
                                  max_delivered_correction_l2=DOSE,
                                  old_lanes=list(OLD_ACTIVE),new_lanes=list(NEW_ACTIVE)),
                caveats=[
                    "The teacher uses specialist-aligned hidden synthetic conductances; it favors that representational organization by design. The comparison is not natural-language or a native task.",
                    "Unified arm deliberately merges role lanes, then uses the same fixed signed partial-isometry contact projection and postprojection norm cap.",
                    "Both tasks share a relation lane with opposite hidden target conductances. Protection is chosen only from observed old-fit multiplier changes, not held teacher weights.",
                    "Shuffled feedback is a deliberately invalid synthetic pairing control; neither it nor its evidence may authorize native updates.",
                    "Frozen arms carry identical m storage but no updates. Adaptive arms have identical maximum update budget, not identical realized accepted counts.",
                    "Actual sparse m bytes and persistent NumPy arrays exclude encoder/transport state, Python metadata, temporary buffers and RSS.",
                    "Synthetic event observations do not prove causal attribution to injected current in a physical owner."
                ],
                aggregate=aggregate,elapsed_seconds=time.perf_counter()-start,worlds=worlds)


if __name__=="__main__":
    r=run()
    Path(__file__).with_name("plasticity_summary.json").write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:v for k,v in r.items() if k!="worlds"},sort_keys=True,indent=2))
