"""HMT-2 deterministic detached CPU audit, including negative controls."""
from __future__ import annotations

from dataclasses import asdict, replace
import json
import platform
from time import perf_counter

import numpy as np

from ziwago.core import harmonic_microzones as h
from ziwago.core import adaptive_harmonic_morphogenesis as a


def random_bins(rng,n):
    x=rng.integers(0,256,(n,8,5),dtype=np.int16)
    while True:
        s=np.sort(x,axis=-1)
        bad=np.any(s[...,1:]==s[...,:-1],axis=-1)
        if not bad.any():
            return s
        x[bad]=rng.integers(0,256,(int(bad.sum()),5),dtype=np.int16)


def panel(rng,name,n,kind,start):
    if kind=="alias":
        anchor=np.empty((n,8,5),int); near=anchor.copy(); far=anchor.copy()
        for i in range(n):
            for m in range(8):
                orbit=(int(rng.integers(0,256))+64*np.arange(4))%256
                rival=(orbit+(16,32,48)[m%3])%256
                forbidden=set(orbit)|set(rival)
                extra=next(int(t) for t in rng.permutation(256)
                           if t not in forbidden and (t+1)%256 not in forbidden)
                anchor[i,m]=[*orbit,extra];near[i,m]=[*orbit,(extra+1)%256];far[i,m]=[*rival,extra]
    else:
        anchor=random_bins(rng,n);near=anchor.copy();far=random_bins(rng,n)
        if kind=="random":
            for i in range(n):
                for m in range(8):
                    near[i,m,0]=next(int(t) for t in rng.permutation(256) if t not in anchor[i,m])
    # Source ordering randomized, target determined by exact sparse overlap.
    swap=rng.random((n,8))<.5
    return a.ContrastBatch(tuple(f"{name}-{i}" for i in range(n)),"synthetic-owner",
                           tuple(range(start,start+n)),anchor,
                           np.where(swap[...,None],far,near),
                           np.where(swap[...,None],near,far),np.ones((n,8),bool))


def chem(tick,time,**kw):
    d=dict(tick=tick,time_ms=time,zone_ids=tuple(range(8)),atp=(1.,)*8,ado=(0.,)*8,
           ach=1.,ne=1.,da=1.,ht=.3,f_mod=1.,awake=True,owner_id="synthetic-owner")
    return a.ResonanceChemistry(**(d|kw))


def rankings(g,p):
    x,y,z=(g.encode(t) for t in (p.anchor,p.left,p.right))
    gap=h.sparse_overlap(p.anchor,p.left)-h.sparse_overlap(p.anchor,p.right)
    margin=(((x-z)**2).sum(axis=-1)-((x-y)**2).sum(axis=-1))*np.sign(gap)
    return (margin>a.TOL)&(gap!=0)


def scores(g1,g2,p,selected):
    old,new=rankings(g1,p),rankings(g2,p)
    ids=list(selected)
    return dict(total=int(old.size),old_correct=int(old.sum()),new_correct=int(new.sum()),
                old_correct_lost=int((old&~new).sum()),
                selected_total=int(old[:,ids].size),selected_old_correct=int(old[:,ids].sum()),
                selected_new_correct=int(new[:,ids].sum()))


def qualified_role(rng):
    x=random_bins(rng,8)
    shifts=np.array([5,17,31,43,59,71,97,113])
    def pair(name,z):
        return h.PairBatch(tuple(f"{name}-{i}" for i in range(len(z))),
                           z,h.shift_bins(z,shifts),np.ones(z.shape[:2],bool))
    return a.qualify_role_transport(a.RolePairEvidence("synthetic-owner",(0,)*4,pair("role-fit",x[:4])),
                                    a.RolePairEvidence("synthetic-owner",(0,)*4,pair("role-held",x[4:])))


def replay(geometry,records):
    x=np.zeros((8,8),dtype=np.float64)
    for bins,r in records:
        source=geometry.encode(bins);source[np.asarray(r.status)!=a.ACTIVE]=0.
        g=np.asarray(r.injection)
        x=geometry.rotate(x,r.transport)*((1.-g)*np.asarray(r.decay))[:,None]+source*g[:,None]
    return x


def migration(rng,old,fit,held,protected,policy):
    c=chem(1000,1000.)
    full=a.initial_resonance(old,c,capacity=32)
    short=a.initial_resonance(old,c,capacity=4)
    law=qualified_role(rng)
    records=[]
    for i,b in enumerate(random_bins(rng,24),1):
        status=np.full(8,a.ACTIVE)
        if i%3==0: status[2]=a.MISSING
        if i%4==0: status[5]=a.SILENT
        event=a.ResonanceEvent(f"native-like-{i}",1000+i,1000.+i,status,b,"synthetic-owner")
        c=chem(999+i,999.+i,ach=.25+.05*i,ne=0. if i%7==0 else .5+.02*i,ht=.2+.01*i)
        full,r=a.advance_resonance(full,event,c,law=law,modules=[0,1,3])
        short,s=a.advance_resonance(short,event,c,law=law,modules=[0,1,3])
        assert full.coordinates.tobytes()==short.coordinates.tobytes()
        assert r.injection==s.injection
        records.append((b,r))
    c=chem(full.tick,full.time_ms)
    p=a.propose_morphogenesis(old,fit,held,protected,c,policy=policy)
    f,receipt=a.commit_morphogenesis(full,p)
    exact=replay(f.geometry,records)
    copied=0
    replaced={(r.module,r.plane) for r in receipt.changes}
    for m in range(8):
        for k in range(4):
            if (m,k) not in replaced:
                copied+=f.coordinates[m,2*k:2*k+2].tobytes()==full.coordinates[m,2*k:2*k+2].tobytes()
    original=short.coordinates.tobytes()
    refused=False
    try:
        a.commit_morphogenesis(short,p)
    except a.MigrationRefused:
        refused=True
    assert short.coordinates.tobytes()==original
    s,receipt2=a.commit_morphogenesis(short,p,max_omitted_error=a.PAIR_NORM_BOUND)
    checks=[]
    for r in receipt2.changes:
        m,k=r.module,r.plane
        e=float(np.linalg.norm(s.coordinates[m,2*k:2*k+2]-exact[m,2*k:2*k+2]))
        checks.append(dict(module=m,plane=k,actual_l2_error=e,bound=r.omitted_l2_bound,
                           contained=e<=r.omitted_l2_bound+1e-14))
    # After an actual modeled 500ms no-observation event, the omitted
    # contribution decays; an independent fresh proposal can be admitted
    # under a smaller error budget, not by erasing the bound.
    event=a.ResonanceEvent("gap",short.tick+1,short.time_ms+500.,
                           np.full(8,a.MISSING),np.full((8,5),-1),"synthetic-owner")
    after,_=a.advance_resonance(short,event,c)
    later=a.propose_morphogenesis(old,fit,held,protected,chem(after.tick,after.time_ms),policy=policy)
    small_budget_admitted=False
    later_changes=[]
    try:
        _,r=a.commit_morphogenesis(after,later,max_omitted_error=1e-5)
        small_budget_admitted=bool(r.changes)
        later_changes=[asdict(x) for x in r.changes]
    except a.MigrationRefused:
        pass
    return dict(events=len(records),complete_terms=len(full.terms),bounded_terms=len(short.terms),
                chemically_closed_transport_requests=sum(rr.transport_status.count("chemistry_closed") for _,rr in records),
                changed_planes=len(replaced),unmodified_planes_bit_exact=int(copied),
                unmodified_planes_total=32-len(replaced),
                complete_replay_max_abs_error=float(np.max(abs(f.coordinates-exact))),
                exact_budget_refused=refused,tail_checks=checks,
                small_budget_after_decay_admitted=small_budget_admitted,
                delayed_migration=later_changes)


def interventions(rng,g):
    s=a.initial_resonance(g,chem(1000,1000.))
    b=random_bins(rng,2)
    status=np.full(8,a.ACTIVE)
    s,_=a.advance_resonance(s,a.ResonanceEvent("baseline-source",1001,1001.,status,b[0],"synthetic-owner"),chem(1000,1000.))
    event=a.ResonanceEvent("intervention-source",1002,1004.,status,b[1],"synthetic-owner")
    c=chem(1001,1001.)
    base,r=a.advance_resonance(s,event,c)
    changes={}
    for key,value in (("ach",.2),("ne",.2),("da",.2),("ht",1.3),
                      ("atp",(.2,)+(1.,)*7),("ado",(.8,)+(0.,)*7)):
        alt,t=a.advance_resonance(s,event,replace(c,**{key:value}))
        changes[key]=dict(l2_delta=float(np.linalg.norm(base.coordinates-alt.coordinates)),
                          changed_modules=int(np.count_nonzero(np.any(base.coordinates!=alt.coordinates,axis=1))),
                          injection_delta_l2=float(np.linalg.norm(np.asarray(r.injection)-t.injection)))
    law=qualified_role(rng)
    active,ar=a.advance_resonance(s,event,c,law=law,modules=[0])
    closed,cr=a.advance_resonance(s,event,replace(c,ne=0.),law=law,modules=[0])
    no_role,_=a.advance_resonance(s,event,replace(c,ne=0.))
    return dict(concentration_interventions=changes,
                role_gate=dict(requested_shift=ar.requested_transport[0],
                               awake_applied_shift=ar.transport[0],
                               zero_ne_applied_shift=cr.transport[0],
                               zero_ne_status=cr.transport_status[0],
                               zero_ne_same_as_no_role=closed.coordinates.tobytes()==no_role.coordinates.tobytes()))


def audit(seed):
    rng=np.random.default_rng(seed)
    old=a.HarmonicGeometry.fixed()
    fit=panel(rng,"fit",32,"alias",1)
    held=panel(rng,"held",32,"alias",100)
    protected=panel(rng,"protected",32,"protected",200)
    fresh=panel(rng,"fresh-alias",128,"alias",300)
    random_fresh=panel(rng,"fresh-random",256,"random",500)
    c=chem(1000,1000.)
    policy=a.MorphPolicy(max_swaps=2)
    start=perf_counter()
    p=a.propose_morphogenesis(old,fit,held,protected,c,policy=policy)
    elapsed_ms=1000*(perf_counter()-start)
    unlimited=a.propose_morphogenesis(old,fit,held,protected,c,policy=a.MorphPolicy(max_swaps=8))
    # No held improvement exists in this already-perfect control panel.
    null=a.propose_morphogenesis(old,fit,protected,random_fresh,c,policy=policy)
    # Independent random source triples: no designed fixed-spectrum alias.
    random_fit=panel(rng,"random-fit",64,"random",1)
    random_held=panel(rng,"random-held",64,"random",100)
    rand=a.propose_morphogenesis(old,random_fit,random_held,protected,c,policy=policy)
    blocked=a.propose_morphogenesis(old,fit,held,protected,replace(c,f_mod=0.),policy=policy)
    b=random_bins(rng,8);x=p.candidate.encode(b)
    equiv=0.
    for k in range(256):
        s=(np.arange(8)*13+k)%256
        equiv=max(equiv,float(np.max(abs(p.candidate.rotate(x,s)-p.candidate.encode(h.shift_bins(b,s))))))
    return dict(seed=seed,evidence_sha256=p.evidence_sha256,proposal_ms=elapsed_ms,
                selected=list(p.selected),frequencies=p.candidate.frequencies,
                module_evidence=[asdict(e) for e in p.evidence],
                alias_fresh=scores(old,p.candidate,fresh,p.selected),
                alias_fresh_full_budget=scores(old,unlimited.candidate,fresh,unlimited.selected),
                full_budget_dispositions=[e.status for e in unlimited.evidence],
                random_fresh=scores(old,p.candidate,random_fresh,p.selected),
                no_held_gain_selected=len(null.selected),random_world_selected=len(rand.selected),
                random_world_dispositions=[e.status for e in rand.evidence],
                zero_fmod_selected=len(blocked.selected),
                cyclic_equivariance_max_abs_error=equiv,
                interventions=interventions(rng,p.candidate),
                migration=migration(rng,old,fit,held,protected,policy))


def main():
    report=dict(base_commit="33382acde4fa939c14cbcc735f21fd9a70aabfa2",
                scope="synthetic source SDR; NumPy CPU; no native/G3 ticks",
                python=platform.python_version(),numpy=np.__version__,
                seeds=[audit(s) for s in (73,211,997,1229)])
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
