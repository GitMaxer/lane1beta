"""Authored combined source fixture. No authored truth retained by coordinator."""
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import World,SCHEMA
from experiments.knowledge_core_unification.purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,PersistentAtlas,CodecPolicy
from experiments.knowledge_core_unification.purple_hkb_same_owner_tape_jan01.observer import Observer
from experiments.knowledge_core_unification.purple_hkb_fast_tape_jan01.law import train,admit
from experiments.knowledge_core_unification.purple_hkb_one_owner_domains_jan01.gate import OneOwnerDomains
from experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.domains import DOMAINS
from experiments.knowledge_core_unification.purple_hkb_local_tt_jan01.test_patch import oracle
from source29 import build as factor_build
from bench29 import theta
from carrier29 import CarrierAdapter
from public29 import FactorPublic
from sole_deep import SoleSurface
from coordinator import Coordinator
import numpy as np

def combined(seed,unit=False,rep='flat',*,factor_world=None,fit_limit=None,cal_limit=None,extra_anchors=(),extra_packets=(),held_anchor_limit=None):
    lw=World(seed);fw=factor_build(seed+100,'raw',(256,3,2,12)) if factor_world is None else factor_world;fo=fw['body'].owner
    schema=dict(SCHEMA)|dict(fo.roles)
    if unit:
        cases=[]
        for i,b in enumerate(DOMAINS):
            f=[s for s in lw.fit if b.contains(s.cell)];c=[s for s in lw.cal if b.contains(s.cell)]
            if len(f)>=24 and len(c)>=12:cases.append((f,c))
        fit=cases[0][0]+cases[1][0];cal=cases[0][1]+cases[1][1]
    else:fit=lw.fit if fit_limit is None else lw.fit[:fit_limit];cal=lw.cal if cal_limit is None else lw.cal[:cal_limit]
    roster=lw.fit+lw.cal+lw.held if held_anchor_limit is None else fit+cal+lw.held[:held_anchor_limit]
    anchors=set(fo._anchors)|{i for s in roster for i in s.ids}|set(extra_anchors);owner=KnowledgeBody('unified-'+str(seed),sorted(anchors),schema,deep_limit=4096)
    lw.install(owner,fit,(0,1,2),'fit');lw.install(owner,cal,(0,1,2),'cal')
    for packet in extra_packets:owner.write(packet)  # independently authored initial actual observations
    # Authoritative initial observations, not live view replay; all source
    # packets are actually registered once on the new combined owner.
    for op,raw in fo._journal:
        if op!='write':raise ValueError('initial source fixture not pure observation')
        owner.write(raw)
    PersistentAtlas.attach(owner);policy=CodecPolicy(tuple(sorted(schema)),fw['seed'],representation=rep,locality='direct'if rep=='flat'else'context',layout_budget=1<<25,column_cache_budget=1<<20,decision_cache_budget=1<<19)
    body=PersistentCompactGate(owner,policy,100000000);obs=Observer(body)
    if obs.tape is None:raise ValueError('actual optional tape unavailable: '+str(obs.reason))
    if unit:
        data,groups=obs.tape.arrays(8);fx,fy=data['fit'];cx,cy=data['validate'];spec=oracle(lw.oracle_matrices);err=np.abs(spec.predict(cx)-cy);l=admit(obs.tape,8,spec,float(err.mean()),float(err.max()),len(fx),len(cx),groups,tuple(tuple(map(int,np.unique(fx[:,k])))for k in range(fx.shape[1])))
    else:
        _,_,chosen,_,_=train(obs.tape,seed,features=(8,));l=chosen.get(8)
        if l is None or l.spec.family!='tt':raise ValueError('actual learned domain model unqualified')
    d=OneOwnerDomains(obs,l);surface=SoleSurface(body);fw['body']=surface
    # Never retain the fixture authored fields/marker truth in the source
    # capability. The factor view reconstructs its actual descriptor roster.
    factor=FactorPublic(CarrierAdapter(dict(body=surface,tag=fw['tag'],width=fw['width']),theta()))
    return lw,fw,Coordinator(body,d,factor),l
