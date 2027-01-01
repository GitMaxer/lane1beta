"""Actual scope-stratified feature access over the same source/M.
Two identical categorical cells in different verified source scopes are not
one conflicted training identity. Within a scope, conflicting same-feature
sources still quarantine. A caller's unverified scope is not a selector.
"""
from types import MappingProxyType,SimpleNamespace
from collections import defaultdict
from ..hkb.contract import require,Observation
from ..purple_hkb_deep_law_jan01.histories import FEATURES
from ..purple_hkb_fast_tape_jan01.tape import flat,apply,sem,prov,count
from ..purple_hkb_persistent_sole_jan01.transition import Transition
from ..purple_hkb_same_owner_tape_jan01.observer import derive
from .view import View,FeatureStamp,classify,H

class ScopedAccess:
    def __init__(self,parent,scope):
        require(type(parent)is View and parent.current()and type(scope)is str and 0<len(scope)<=128,'explicit actual source scope')
        self.parent=parent;self.scope=scope;self.body=parent.body;self.owner=parent.owner;self.state=parent.state;self.cut=parent.cut;self.journal_len=parent.journal_len;self.mode='scope_'+parent.mode;self.events=parent.events
        chains={};b=[defaultdict(list)for _ in FEATURES]
        for k,c in parent.chains.items():
            if parent.events[c.target].row.scope!=scope:continue
            require(all(parent.events[e].row.scope==scope for e in c.events),'actual cross-scope chain cannot qualify');chains[k]=c
            for fi,a in enumerate(c.alphas):
                if a is not None:b[fi][c.cell].append(c)
        roots=[];stamps=[];collisions=[];buckets=[]  # Empty actual scope remains a current zero-root refusal view; no model admission.
        for fi,x in enumerate(b):
            u={};col={};v={}
            for k,cs in sorted(x.items()):
                cs=tuple(sorted(cs,key=lambda c:c.target));v[k]=cs;sample,record=classify(cs,fi,parent.events,parent.mode)
                if sample is not None:u[flat(k)]=sample
                if record is not None:col[k]=record
            root,_=apply(None,u,fi);roots.append(root);stamps.append(FeatureStamp(sem(root),prov(root),H((scope,tuple(sorted(col.items())))),count(root)));collisions.append(MappingProxyType(col));buckets.append(MappingProxyType(v))
        self.chains=MappingProxyType(chains);self.roots=tuple(roots);self.stamps=tuple(stamps);self.collisions=tuple(collisions);self.buckets=tuple(buckets);self._seal=self._refs();require(self.current(),'changed actual scoped source')
    def _refs(self):return (self.parent,self.scope,self.body,self.owner,self.state,self.cut,self.journal_len,self.mode,self.events,self.chains,self.roots,self.stamps,self.collisions,self.buckets)
    def current(self):return all(a is b for a,b in zip(self._refs(),self._seal,strict=True))and self.parent.current()
    arrays=View.arrays
    collision=View.collision
    def transient_features(self,prior,transition):
        require(type(prior)is ScopedAccess and prior.body is self.body and prior.scope==self.scope and self.current()and type(transition)is Transition and transition.current()and transition.prior_state_id==id(prior.state)and transition.prior_journal_len==prior.journal_len,'actual sequential scoped source transition')
        _,transient,_,_=derive(SimpleNamespace(owner=self.owner,state=prior.state),transition)
        if not transient:return ()
        features=set();seen={}
        for op,raw in self.owner._journal[prior.journal_len:self.journal_len]:
            if op=='write':r=Observation.parse(raw,self.owner.parameters);seen[r.source]=r
            else:
                r=seen.get(raw[0]);entry=prior.state.sources.get(raw[0]);r=r if r is not None else Observation.parse(entry.record.raw,self.owner.parameters)if entry is not None else None
            if r is not None and r.scope==self.scope and(r.predicate.startswith('prep-')or r.predicate.startswith('act-')):features.update(f for f,_ in r.before if f in FEATURES);features.update(f for f,_ in r.after if f in FEATURES)
        return tuple(sorted(features))

def same_scope(a,b):
    return type(a)is ScopedAccess and type(b)is ScopedAccess and a.current()and b.current()and a.parent.body is b.parent.body and a.scope==b.scope and a.state is b.state and a.cut==b.cut and a.mode==b.mode and a.chains==b.chains and a.buckets==b.buckets and a.collisions==b.collisions and a.stamps==b.stamps

def update_scopes(priors,parent,transition):
    """Reuse only immutable derived scope proofs outside actual changed
    source scopes, with authenticated transition and conservative raw suffix.
    Caller independently audits a cold scope rebuild in experiments.
    """
    from time import perf_counter
    start=perf_counter();require(type(priors)is tuple and 1<=len(priors)<=8 and all(type(x)is ScopedAccess for x in priors)and len({x.scope for x in priors})==len(priors)and type(parent)is View and parent.current(),'bounded actual scope registry')
    old=priors[0].parent;require(all(a.parent is old and all(x is y for x,y in zip(a._refs(),a._seal,strict=True))for a in priors)and old.intact()and old.body is parent.body and old.mode==parent.mode and type(transition)is Transition and transition.current()and transition.gate is parent.body and transition.prior_state_id==id(old.state)and transition.prior_journal_len==old.journal_len,'exact sequential source for scope update')
    changed,_,_,_=derive(SimpleNamespace(owner=parent.owner,state=old.state),transition);touched=set();seen={}
    for eid in changed:
        for view in(old,parent):
            v=view.events.get(eid)
            if v is not None:touched.add(v.row.scope)
    for op,raw in parent.owner._journal[old.journal_len:parent.journal_len]:
        if op=='write':r=Observation.parse(raw,parent.owner.parameters);seen[r.source]=r
        else:
            r=seen.get(raw[0]);entry=old.state.sources.get(raw[0]);r=r if r is not None else Observation.parse(entry.record.raw,parent.owner.parameters)if entry is not None else None
        if r is not None and(r.predicate.startswith('prep-')or r.predicate.startswith('act-')):touched.add(r.scope)
    out=[];reused=[];rebuilt=[]
    for a in priors:
        if a.scope in touched:
            b=ScopedAccess(parent,a.scope);rebuilt.append(a.scope)
        else:
            b=object.__new__(ScopedAccess);b.parent=parent;b.scope=a.scope;b.body=parent.body;b.owner=parent.owner;b.state=parent.state;b.cut=parent.cut;b.journal_len=parent.journal_len;b.mode=a.mode;b.events=parent.events;b.chains=a.chains;b.roots=a.roots;b.stamps=a.stamps;b.collisions=a.collisions;b.buckets=a.buckets;b._seal=b._refs();require(b.current(),'retained scope proof not current');reused.append(a.scope)
        out.append(b)
    require(parent.current()and transition.current(),'source changed during local scope update');return tuple(out),dict(touched=tuple(sorted(touched)),reused=reused,rebuilt=rebuilt,elapsed_ms=(perf_counter()-start)*1000)

def resume_geometry(prior,parent):
    require(type(prior)is ScopedAccess and all(a is b for a,b in zip(prior._refs(),prior._seal,strict=True))and type(parent)is View and parent.current()and prior.body is parent.body and prior.state is parent.state and prior.journal_len==parent.journal_len and prior.cut[1]is None and parent.cut[1]is not None and prior.cut[0]==parent.cut[0]and prior.cut[2]==parent.cut[2]and prior.parent.stamps==parent.stamps,'same actual scope source, explicit pending geometry resume')
    z=object.__new__(ScopedAccess);z.parent=parent;z.scope=prior.scope;z.body=parent.body;z.owner=parent.owner;z.state=parent.state;z.cut=parent.cut;z.journal_len=parent.journal_len;z.mode=prior.mode;z.events=parent.events;z.chains=prior.chains;z.roots=prior.roots;z.stamps=prior.stamps;z.collisions=prior.collisions;z.buckets=prior.buckets;z._seal=z._refs();require(z.current(),'current resumed actual scope');return z
