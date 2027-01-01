"""Local feature-cell collision update over one genuine source CAS.
Path-copy existing numerical-access proof roots (not M), update only actual
changed event closure; independent cold View is benchmark audit baseline.
No alternate source writer, no omitted intermediate source transitions.
"""
from types import MappingProxyType,SimpleNamespace
from time import perf_counter
from ..hkb.contract import require
from ..purple_hkb_deep_law_jan01.histories import FEATURES
from ..purple_hkb_fast_tape_jan01.tape import stamp_event,chain_for,Overlay,change_stamp,check_partition,closure,flat,apply,sem,prov,count
from ..purple_hkb_persistent_sole_jan01.transition import Transition
from ..purple_hkb_same_owner_tape_jan01.observer import derive
from .view import View,FeatureStamp,classify,H

def update(prior,transition):
    start=perf_counter();require(type(prior)is View and prior.intact()and type(transition)is Transition and transition.current()and transition.gate is prior.body and transition.prior_state_id==id(prior.state)and transition.prior_journal_len==prior.journal_len,'exact sequential actual source transition')
    g=prior.body;o=prior.owner;state=o._atlas._state;cut=g._state();n=len(o._journal);changed,transient,_,_=derive(SimpleNamespace(owner=o,state=prior.state),transition)
    old_targets=closure(prior.events,prior.needs,changed);maps=[dict(x)for x in(prior.events,prior.prefixes,prior.needs,prior.entities,prior.groups,prior.chains)];ev,p,d,e,groups,chains=(Overlay(x)for x in maps)
    for eid in sorted(changed):
        old=ev.get(eid);new=stamp_event(o,eid)
        if old is not None:change_stamp(old,-1,p,d,e,groups)
        if new is not None:change_stamp(new,1,p,d,e,groups);ev.set(eid,new)
        else:ev.drop(eid)
    check_partition(e,groups);targets=old_targets|closure(ev,d,changed);buckets=[dict(x)for x in prior.buckets];dirty=[set()for _ in FEATURES]
    for eid in sorted(targets):
        old=chains.get(eid)
        if old is None:continue
        chains.drop(eid)
        for fi,a in enumerate(old.alphas):
            if a is None:continue
            key=old.cell;xs=buckets[fi].get(key,());require(sum(x.target==eid for x in xs)==1,'exact prior feature-cell membership');xs=tuple(x for x in xs if x.target!=eid)
            if xs:buckets[fi][key]=xs
            else:buckets[fi].pop(key,None)
            dirty[fi].add(key)
    for eid in sorted(targets):
        new=chain_for(ev,p,eid,o.roles)
        if new is None:continue
        chains.set(eid,new)
        for fi,a in enumerate(new.alphas):
            if a is None:continue
            key=new.cell;xs=buckets[fi].get(key,());require(all(x.target!=eid for x in xs),'duplicate actual chain identity');buckets[fi][key]=tuple(sorted((*xs,new),key=lambda c:c.target));dirty[fi].add(key)
    for x in(ev,p,d,e,groups,chains):x.publish([])
    roots=[];collisions=[];stamps=[];bs=[];nodes=0
    for fi,keys in enumerate(dirty):
        b=buckets[fi];c=dict(prior.collisions[fi]);updates={}
        for k in sorted(keys):
            xs=b.get(k,());sample,record=classify(xs,fi,maps[0],prior.mode);updates[flat(k)]=sample;c.pop(k,None)
            if record is not None:c[k]=record
        root,nodes0=apply(prior.roots[fi],updates,fi);nodes+=nodes0;roots.append(root);collisions.append(MappingProxyType(c));stamps.append(FeatureStamp(sem(root),prov(root),H(tuple(sorted(c.items()))),count(root)));bs.append(MappingProxyType(b))
    require(g.guard.current()and transition.current()and o._atlas._state is state and g._state()==cut and len(o._journal)==n,'actual current source changed during local collision update')
    out=object.__new__(View);out._publish(g,o,state,cut,n,*maps[:5],maps[5],tuple(bs),tuple(roots),tuple(collisions),tuple(stamps),prior.mode);require(out.current(),'new feature-cell view not current')
    return out,dict(changed_events=len(changed),affected_targets=len(targets),dirty_cells=tuple(map(len,dirty)),new_proof_nodes=nodes,transient=transient,elapsed_ms=(perf_counter()-start)*1000)

def resume_geometry(prior):
    """No new source transition: only pending numerical geometry resumed.
    Reuse exact immutable source-derived proofs, never restore retired law.
    """
    require(type(prior)is View and prior.intact()and prior.cut[1]is None,'explicit prior pending geometry view');g=prior.body;o=prior.owner;st=g._state()
    require(g.guard.current()and o._atlas._state is prior.state and len(o._journal)==prior.journal_len and st[0]==prior.cut[0]and st[2]==prior.cut[2]and st[1]is not None,'resume must preserve exact authoritative source cut')
    new=object.__new__(View);new.body=g;new.owner=o;new.state=prior.state;new.cut=st;new.journal_len=prior.journal_len;new.events=prior.events;new.prefixes=prior.prefixes;new.needs=prior.needs;new.entities=prior.entities;new.groups=prior.groups;new.chains=prior.chains;new.buckets=prior.buckets;new.roots=prior.roots;new.collisions=prior.collisions;new.stamps=prior.stamps;new.mode=prior.mode;new._seal=new._refs();require(new.current(),'current resumed actual feature proof');return new
