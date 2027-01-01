"""Actual one owner with all enrolled anchors, held prefix written only post-fit."""
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,PersistentAtlas,CodecPolicy
from ..purple_hkb_same_owner_tape_jan01.observer import Observer
from ..purple_hkb_fast_tape_jan01.law import train
from ..purple_hkb_one_owner_domains_jan01.gate import OneOwnerDomains
from ..purple_hkb_public_interface_jan01.interface import Write
from ..purple_hkb_packed_domains_jan01.domains import slot,DOMAINS

def prefix_ops(samples,group):
    return tuple(Write(paired(s.tag+'-event-'+str(j),group+'-'+z,s.partition,s.ids[j],pred,s.ids[j+1],s.states[j],s.states[j+1],place=('lab',s.context,s.time-2+j)),None)
                 for s in samples for j,pred in enumerate((s.before_pred,s.middle_pred))for z in ('red','blue'))
def actual_target_ops(s,group):
    return tuple(Write(paired(s.tag+'-event-2',group+'-'+z,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time)),None)for z in ('red','blue'))
def build(seed,oracle_only=False):
    w=World(seed);o=KnowledgeBody('one-body-'+str(seed),[i for s in w.fit+w.cal+w.held for i in s.ids],SCHEMA,deep_limit=2048)
    if oracle_only:
        # Unit branch: known operator for testing source semantics only.
        from ..purple_hkb_local_tt_jan01.test_patch import oracle
        from ..purple_hkb_fast_tape_jan01.law import admit
        import numpy as np
        candidates=[]
        for i,b in enumerate(DOMAINS):
            f=[s for s in w.fit if b.contains(s.cell)];c=[s for s in w.cal if b.contains(s.cell)]
            if len(f)>=24 and len(c)>=12:candidates.append((i,f,c))
        fit=candidates[0][1]+candidates[1][1];cal=candidates[0][2]+candidates[1][2]
    else:fit=w.fit;cal=w.cal
    w.install(o,fit,(0,1,2),'fit');w.install(o,cal,(0,1,2),'cal');PersistentAtlas.attach(o)
    b=PersistentCompactGate(o,CodecPolicy(tuple(sorted(SCHEMA)),seed,representation='flat',locality='direct'),100000000);obs=Observer(b)
    if oracle_only:
        data,groups=obs.tape.arrays(8);fx,fy=data['fit'];cx,cy=data['validate'];spec=oracle(w.oracle_matrices);err=np.abs(spec.predict(cx)-cy);law=admit(obs.tape,8,spec,float(err.mean()),float(err.max()),len(fx),len(cx),groups,tuple(tuple(map(int,np.unique(fx[:,k])))for k in range(fx.shape[1])))
    else:
        _,_,chosen,_,_=train(obs.tape,seed,features=(8,));law=chosen.get(8)
        if law is None or law.spec.family!='tt':raise ValueError('initial source TT not qualified')
    return w,OneOwnerDomains(obs,law),law
