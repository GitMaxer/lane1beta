#!/usr/bin/env python3
"""Derived sparse index for exact current UKC01 KnowledgeCore. No second authority."""
from __future__ import annotations
from collections import defaultdict
from itertools import combinations
import heapq,sys,time,resource,json,hashlib
import numpy as np
from knowledge_core import KnowledgeCore,Cue,Answer,Evidence,RoleGeometry,_name
import knowledge_core as kc
from witness_fabric import WitnessEvent
CORE_SHA='c96a45a15f265ae4cc5ee1e676390fcc96760e818d629e1983e7529c0802b8d2'
def now():return time.perf_counter_ns()
def ms(t):return (now()-t)/1e6
def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def emit(x):print(json.dumps(x,sort_keys=True),flush=True)
def guard():
    mem=int(next(l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemAvailable:')))
    assert mem>=1536*1024 and rss()<600*1024,(mem,rss())
class ScopeRows:
    """Derived immutable base row IDs + compact uint16 role indices and bounded delta.
    No witness votes, claims, proof, or identity authority copied.
    """
    def __init__(self,owner,scope):
        self.scope=scope;self.epoch=owner.epochs[scope];self.anchor_limit=len(owner.anchors)
        rows=[]
        for sc,o in sorted(owner.witnesses.by_subject):
            if sc==scope:
                v=self.qualified(owner,o)
                if v is not None:rows.append((o,v))
        self.occ=tuple(o for o,row in rows)
        self.rows=np.array([v for o,v in rows],np.uint16).reshape(-1,len(owner.roles))
        self.rows.setflags(write=False)
        self.slot={o:i for i,o in enumerate(self.occ)}
        self.stale=np.zeros(len(rows),bool);self.delta={}
        self.base_sha=hashlib.sha256(self.rows.tobytes()).hexdigest()
    def qualified(self,owner,o):
        v=owner._row_variants(self.scope,o)
        if len(v)!=1 or len({r[0] for r in v[0][2]})<2:return None
        return tuple(owner.anchors.index(i) for _,i in v[0][0])
    def changed(self,owner,o):
        if o in self.slot:self.stale[self.slot[o]]=True
        self.delta[o]=self.qualified(owner,o)
        self.epoch=owner.epochs[self.scope];self.anchor_limit=len(owner.anchors)
    def live(self):
        names=[o for o,stale in zip(self.occ,self.stale) if not stale]
        codes=self.rows[~self.stale] if self.stale.any() else self.rows
        extra=[(o,v) for o,v in sorted(self.delta.items()) if v is not None]
        if extra:
            names.extend(o for o,v in extra)
            codes=np.concatenate([codes,np.asarray([v for o,v in extra],np.uint16)])
        return names,codes
class IndexedKnowledge:
    """Scope generation derives exclusively from current WitnessFabric/KnowledgeCore.
    The public ordinary core is unchanged. Single-threaded synchronous contract.
    """
    def __init__(self,owner,delta_cap=256):
        if type(owner)is not KnowledgeCore:raise TypeError("exact qualified KnowledgeCore required")
        if type(delta_cap)is not int or not 1<=delta_cap<=4096:raise ValueError("delta cap")
        self.owner=owner;self.delta_cap=delta_cap;self.scopes={};self.normal=np.empty((0,64),np.float32)
        self.rebuilds=0;self.compactions=0;self.dirty_updates=0;self._check()
    def _check(self):
        # KnowledgeCore.observe increments one scope epoch per actual new WitnessFabric event.
        # Direct ledger mutations outside this contract must not silently reuse a stale derived cache.
        if len(self.owner.witnesses.events)!=sum(self.owner.epochs.values()):raise RuntimeError("unscoped evidence mutation")
    def _anchors(self):
        o=self.owner;n=len(o.anchors);old=len(self.normal)
        if n<old:raise RuntimeError("anchor shrink")
        if n!=old:
            # Match ZANO RelationalFiberConnectome exact FP32 anchor construction.
            a=np.asarray([o.anchors.code(o.anchors.identity(i)) for i in range(old,n)],np.float64)
            a=a/np.max(np.abs(a),axis=1)[:,None]
            a=(a/np.linalg.norm(a,axis=1)[:,None]).astype(np.float32)
            self.normal=np.concatenate([self.normal,a])
            self.normal.setflags(write=False)
    def _scope(self,scope):
        _name(scope);o=self.owner;old=self.scopes.get(scope)
        if old is None or old.epoch!=o.epochs[scope]:
            s=ScopeRows(o,scope)
            # If a current source reference cache already exists, preserve its actual anchor inventory.
            ref=o._cache.get(scope)
            if ref and ref[0]==s.epoch and ref[1] is not None:s.anchor_limit=len(ref[1].ids)
            self.scopes[scope]=s;self.rebuilds+=1;return s
        return old
    def observe(self,e):
        self._check();o=self.owner;old_epoch=o.epochs.get(e.scope,0) if isinstance(e,Evidence) and type(e.scope)is str else None
        result=o.observe(e)
        if o.epochs[e.scope]!=old_epoch:
            s=self.scopes.get(e.scope)
            if s is not None and s.epoch==old_epoch:
                s.changed(o,e.occurrence);self.dirty_updates+=1
                if len(s.delta)>self.delta_cap:self.compact(e.scope)
        self._check();return result
    def compact(self,scope):
        self._check();s=self._scope(scope);o=self.owner
        # Same authoritative current rows, no new observation or anchor recode.
        old_limit=s.anchor_limit
        self.scopes[scope]=ScopeRows(o,scope)
        self.scopes[scope].anchor_limit=old_limit
        self.compactions+=1
    def _approximate(self,scope,q):
        o=self.owner;s=self._scope(scope);self._anchors()
        if any(o.anchors.index(i)>=s.anchor_limit for i in q.values()):return ()
        names,rows=s.live()
        if not len(names):return ()
        score=None
        for role,identity in q.items():
            col=o.roles.index(role);ids,inv=np.unique(rows[:,col],return_inverse=True)
            a=self.normal[o.anchors.index(identity)]
            # Scalar reference role kernel only once per distinct anchor, never substitute GEMV.
            ss=np.asarray([float(np.clip(a@self.normal[int(i)],-1,1)) for i in ids],np.float64)[inv]
            score=ss if score is None else np.where(ss<score,ss,score) # preserve first equal (signed-zero semantics)
        k=min(8,len(score));cut=np.partition(score,len(score)-k)[len(score)-k]
        above=np.flatnonzero(score>cut).tolist();ties=np.flatnonzero(score==cut).tolist()
        use=above+heapq.nsmallest(k-len(above),ties,key=lambda i:names[i])
        use.sort(key=lambda i:(-float(score[i]),names[i]))
        return tuple((names[i],float(score[i])) for i in use)
    def _relevant(self,scope,q):
        o=self.owner;posts=[]
        for r,i in q.items():posts.append(o.witnesses.post.get((scope,r,o.anchors.index(i)),{}))
        if not posts or not all(posts):return ()
        posts.sort(key=len);pool=set(posts[0])
        for p in posts[1:]:
            pool.intersection_update(p)
            if not pool:return ()
        return tuple(sorted(pool))
    def query(self,scope,cues,target_role,*,alignment=None):
        return self._query(scope,cues,target_role,alignment=alignment)
    def _query(self,scope,cues,target_role,*,alignment=None,derived=False):
        self._check();o=self.owner
        target_role=_name(target_role);cues=tuple(cues)
        if not all(isinstance(c,Cue) for c in cues):raise ValueError("typed cue required")
        roles=tuple(c.role for c in cues)
        if (not cues or len(set(roles))!=len(roles) or target_role not in o.roles
                or target_role in roles or any(k not in o.roles for k in roles)):
            raise ValueError("typed query roles")
        try:
            for c in cues:o.anchors.index(c.identity)
        except KeyError:return Answer("unknown")
        q={c.role:c.identity for c in cues}
        approximate=self._approximate(scope,q)
        if not derived and (len({c.query_id for c in cues})!=1 or not all(o._cue_valid(scope,c) for c in cues)):
            return Answer("candidate_only",candidates=approximate)
        match=lambda b:all(dict(b).get(k)==v for k,v in q.items())
        conflicts=[];pos=[];neg=[];weak=set()
        # Authoritative current posting intersection; cross-row claims cannot create a joined assertion.
        for occ in self._relevant(scope,q):
            vs=o._row_variants(scope,occ)
            if len(vs)>1:
                if any(match(v[0]) for v in vs):conflicts.append(occ)
                continue
            if len(vs)!=1:continue
            b,p,refs=vs[0]
            if not match(b):continue
            identity=dict(b)[target_role]
            if len({r[0] for r in refs})<2:
                if p==1:weak.add(identity)
                continue
            (pos if p==1 else neg).append((occ,identity,b,refs))
        if conflicts:return Answer("conflict",occurrences=tuple(conflicts),candidates=approximate)
        ids={v[1] for v in pos};negatives={v[1] for v in neg}
        if ids&negatives:return Answer("conflict",occurrences=tuple(sorted([v[0] for v in pos+neg])),candidates=approximate)
        if ids and weak-ids:return Answer("insufficient_evidence",occurrences=tuple(v[0] for v in pos),candidates=approximate)
        if not ids:return Answer("observed_negative" if neg else "unknown",occurrences=tuple(v[0] for v in neg),candidates=approximate)
        if len(ids)!=1:return Answer("ambiguous",occurrences=tuple(v[0] for v in pos),candidates=approximate)
        identity=next(iter(ids));matches=tuple(v[0] for v in pos);proof=tuple((v[0],v[3]) for v in pos)
        geometry=tuple((v[0],RoleGeometry.encode({r:o.anchors.code(i) for r,i in v[2]},tuple(combinations(o.roles,2))).address(step=.125)) for v in pos)
        base=o.anchors.code(identity);direction=alignment.project(base) if alignment is not None else base
        return Answer("observed",identity,matches,proof,approximate,geometry,tuple(map(float,direction)),False)
    def observed_path(self,first_cue,hops):
        current=first_cue;proof=[];last=None
        for step,(scope,src,dst) in enumerate(hops):
            if step==0 and current.role!=src:return Answer("incompatible_role")
            if step:current=Cue(src,current.identity,current.witnesses)
            last=self._query(scope,(current,),dst,derived=bool(step))
            if last.status!="observed":return Answer(last.status,proof=tuple(proof))
            proof.append((scope,last.occurrences,last.proof))
            refs={(e,g) for _,proofs in last.proof for g,w,rev,e in proofs}
            current=Cue(dst,last.identity,tuple(sorted(refs)))
        if last is None:return Answer("unknown")
        return Answer("observed_path",last.identity,proof=tuple(proof),direction=last.direction)
    def verify_scope(self,scope):
        self._check();s=self._scope(scope);o=self.owner
        names,rows=s.live();assert len(names)==len(set(names))
        assert hashlib.sha256(s.rows.tobytes()).hexdigest()==s.base_sha
        derived={name:tuple(map(int,row)) for name,row in zip(names,rows)}
        ref={}
        for sc,name in o.witnesses.by_subject:
            if sc==scope:
                row=s.qualified(o,name)
                if row is not None:ref[name]=row
        assert derived==ref
        graph=o._scope(scope)[1];self._anchors()
        if graph:
            for identity in graph.ids:
                assert np.array_equal(graph.anchor(identity),self.normal[o.anchors.index(identity)])
        return len(ref)
def deep_size(obj,seen):
    i=id(obj)
    if i in seen:return 0
    seen.add(i);sz=sys.getsizeof(obj)
    if isinstance(obj,np.ndarray):
        if not obj.flags.owndata and obj.base is not None:sz+=deep_size(obj.base,seen)
    elif isinstance(obj,dict):sz+=sum(deep_size(k,seen)+deep_size(v,seen) for k,v in obj.items())
    elif isinstance(obj,(list,tuple,set,frozenset)):sz+=sum(deep_size(v,seen) for v in obj)
    elif hasattr(obj,'__dict__'):sz+=deep_size(vars(obj),seen)
    elif hasattr(type(obj),'__slots__'):
        for name in type(obj).__slots__:
            if hasattr(obj,name):sz+=deep_size(getattr(obj,name),seen)
    return sz
def memory(o,a):
    seen=set();authority=deep_size((o.witnesses,o.anchors,o.epochs,o._cue_receipts,o.claim_laws),seen)
    return dict(authoritative_python_est=authority,baseline_derived_python_est=deep_size(o._cache,set(seen)),
                adapter_derived_python_est=deep_size((a.scopes,a.normal),set(seen)),
                anchor_matrix_bytes=a.normal.nbytes,role_matrix_bytes=sum(s.rows.nbytes for s in a.scopes.values()),
                scope_delta_rows=sum(len(s.delta) for s in a.scopes.values()))
