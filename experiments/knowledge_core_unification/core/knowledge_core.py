"""Experimental, trusted source-bound unification; never writes native runtime."""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
from itertools import combinations
from collections import defaultdict
from typing import Mapping
import numpy as np
from connectome import RelationalFiberConnectome, Event
from geometric_credit import RoleGeometry
from tools.probes.frontier_role_space import RoleTensor, Calibration
from witness_fabric import WitnessFabric, WitnessEvent, ScopedWitnessFabric
from noncommutative_geometry import MetricFrame, TransportBank, Transitions, Hop, execute_route

DIM=64

def _name(x):
    if type(x) is not str or not x or len(x)>256:
        raise ValueError("invalid bounded identity")
    return x

def _unit(x):
    v=np.asarray(x,dtype=np.float64)
    if v.shape!=(DIM,) or not np.isfinite(v).all():
        raise ValueError("invalid 64-dimensional anchor")
    scale=np.max(np.abs(v))
    if scale==0:
        raise ValueError("zero anchor")
    z=v/scale;z=z/np.linalg.norm(z)
    return np.frombuffer(z.tobytes(),dtype=np.float64)

def _digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

class Anchors:
    def __init__(self,max_entities=65536):
        if type(max_entities)is not int or not 1<=max_entities<=65536:raise ValueError("entity cap")
        self.max_entities=max_entities;self._ids=[];self._idx={};self._codes={}
    def add(self,identity,vector):
        identity=_name(identity); code=_unit(vector)
        if identity in self._idx:
            if not np.array_equal(self._codes[identity],code):
                raise ValueError("immutable anchor conflict")
            return self._idx[identity]
        if len(self._ids)>=self.max_entities:raise ValueError("entity cap")
        idx=len(self._ids);self._ids.append(identity);self._idx[identity]=idx;self._codes[identity]=code
        return idx
    def index(self,x): return self._idx[x]
    def identity(self,x): return self._ids[x]
    def code(self,x):return self._codes[x]
    def mapping(self): return dict(self._codes)
    def digest(self,x):return sha256(self._codes[x].tobytes()).hexdigest()
    def __len__(self):return len(self._ids)

@dataclass(frozen=True)
class Evidence:
    scope:str
    event_id:str
    occurrence:str
    witness:str
    group:str
    expected:int
    operation:str
    roles:tuple=()
    polarity:int=1

@dataclass(frozen=True)
class Cue:
    role:str
    identity:str
    witnesses:tuple # (observed source event ID, independently declared provenance group)
    query_id:str=""
    @property
    def grounded(self):
        if type(self.witnesses)is not tuple:return False
        groups=set();ids={}
        for pair in self.witnesses:
            if type(pair)is not tuple or len(pair)!=2:return False
            event,group=pair
            if type(event)is not str or type(group)is not str or not event or not group:return False
            if event in ids and ids[event]!=group:return False
            ids[event]=group;groups.add(group)
        return len(ids)>=2 and len(groups)>=2

@dataclass(frozen=True)
class Answer:
    status:str
    identity:str|None=None
    occurrences:tuple=()
    proof:tuple=()
    candidates:tuple=()
    geometry:tuple=()
    direction:tuple=()
    # Direction is only for qualified observed answers, never a token ID.
    execution_permitted:bool=False

class KnowledgeCore:
    def __init__(self,roles=("agent","attribute","object"),max_events=100_000):
        if type(roles)is not tuple or not 2<=len(roles)<=16 or len(set(roles))!=len(roles) or "__polarity__" in roles:raise ValueError("role schema")
        self.roles=tuple(_name(x) for x in roles);self.anchors=Anchors()
        self.witnesses=WitnessFabric(max_events);self.epochs=defaultdict(int);self._cache={};self.claim_laws=ScopedWitnessFabric(max_events)
        self._cue_receipts={};self._cue_cap=max_events
    def add_anchor(self,identity,vector):
        old=len(self.anchors);idx=self.anchors.add(identity,vector)
        # Stable old anchors are never changed. Lazy cache rebuild when an
        # occurrence actually references the new anchor.
        return idx
    def observe(self,e:Evidence):
        if not isinstance(e,Evidence):raise TypeError("Evidence required")
        for x in (e.scope,e.event_id,e.occurrence,e.witness,e.group):_name(x)
        if type(e.polarity)is not int or e.polarity not in (-1,1):raise ValueError("polarity")
        if e.operation=="retract":
            if e.roles:raise ValueError("retract payload")
            claims=()
        else:
            if type(e.roles)is not tuple or len(e.roles)!=len(self.roles):raise ValueError("complete ordered binding required")
            if tuple(k for k,v in e.roles)!=self.roles:raise ValueError("role order mismatch")
            claims=tuple((k,self.anchors.index(v)) for k,v in e.roles)+(("__polarity__",int(e.polarity==1)),)
        key=(e.scope,e.occurrence,e.witness)
        old=self.witnesses.latest.get(key)
        result=self.witnesses.apply(WitnessEvent(e.scope,e.event_id,e.occurrence,e.witness,e.group,e.expected,e.operation,claims))
        if self.witnesses.latest[key] is result and old is not result:
            self.epochs[e.scope]+=1
        return result
    def observe_cue(self,scope,query_id,role,identity,event_id,group):
        """External observed cue registration; group is declared, not authenticated.
        A receipt binds one scope/query/role/entity. Queries cannot mint it.
        """
        for v in (scope,query_id,role,identity,event_id,group):_name(v)
        if role not in self.roles:raise ValueError("cue role")
        self.anchors.index(identity)
        value=(scope,query_id,role,identity,group)
        old=self._cue_receipts.get(event_id)
        if old is not None:
            if old!=value:raise ValueError("cue observation identity conflict")
            return
        if len(self._cue_receipts)>=self._cue_cap:raise ValueError("cue receipt cap")
        self._cue_receipts[event_id]=value
    def _cue_valid(self,scope,c):
        if not c.grounded or not c.query_id:return False
        return all(self._cue_receipts.get(e)==(scope,c.query_id,c.role,c.identity,g)for e,g in c.witnesses)
    def _row_variants(self,scope,occurrence):
        groups=defaultdict(list)
        for w in self.witnesses.by_subject.get((scope,occurrence),()):
            evidence=self.witnesses.latest[scope,occurrence,w]
            if evidence.active:
                groups[evidence.claims].append((evidence.group,evidence.witness,evidence.rev,evidence.event))
        out=[]
        for claims,refs in sorted(groups.items()):
            v=dict(claims)
            # Entire-row witness concurrence, not per-coordinate vote merging.
            bindings=tuple((k,self.anchors.identity(v[k]))for k in self.roles)
            out.append((bindings,1 if v["__polarity__"] else -1,tuple(sorted(refs))))
        return tuple(out)
    def _scope(self,scope):
        _name(scope)
        cached=self._cache.get(scope)
        if cached and cached[0]==self.epochs[scope]:return cached
        graph=RelationalFiberConnectome(self.anchors.mapping(),self.roles) if len(self.anchors) else None
        variants={};auth={};geometry={}
        for sc,o in sorted(self.witnesses.by_subject):
            if sc!=scope:continue
            v=self._row_variants(scope,o)
            if not v:continue
            variants[o]=v
            if len(v)!=1:continue  # conflicting whole-source rows quarantine
            b,p,refs=v[0]
            if len({r[0]for r in refs})<2:continue
            # This index can produce candidate matches only, not authenticate source.
            event=Event(o,scope,b,"declared-independent",p)
            graph.add(event);auth[o]=(b,p,refs)
            role_vectors={r:self.anchors.code(i)for r,i in b}
            geometry[o]=RoleGeometry.encode(role_vectors,tuple(combinations(self.roles,2))).address(step=.125)
        out=(self.epochs[scope],graph,variants,auth,geometry)
        self._cache[scope]=out;return out
    def query(self,scope,cues,target_role,*,alignment:Calibration|None=None):
        return self._query(scope,cues,target_role,alignment=alignment)
    def _query(self,scope,cues,target_role,*,alignment:Calibration|None=None,derived=False):
        target_role=_name(target_role);cues=tuple(cues)
        if not all(isinstance(c,Cue)for c in cues):raise ValueError("typed cue required")
        roles=tuple(c.role for c in cues)
        if (not cues or not all(isinstance(c,Cue)for c in cues)
            or len(set(roles))!=len(roles) or target_role not in self.roles
            or target_role in roles or any(k not in self.roles for k in roles)):
            raise ValueError("typed query roles")
        try:
            for c in cues:self.anchors.index(c.identity)
        except KeyError:
            return Answer("unknown")
        _,graph,variants,auth,geometry=self._scope(scope)
        q={c.role:c.identity for c in cues}
        approximate=tuple((a.event.event_id,a.score)for a in graph.rank(scope,q,top_k=8)) if graph and all(v in graph.ids for v in q.values()) else ()
        if not derived and (len({c.query_id for c in cues})!=1 or not all(self._cue_valid(scope,c) for c in cues)):
            return Answer("candidate_only",candidates=approximate)
        match=lambda b:all(dict(b).get(k)==v for k,v in q.items())
        # Conflict cannot disappear because one bad row was omitted from index.
        relevant_conflicts=tuple(o for o,vs in variants.items()if len(vs)>1 and any(match(x[0])for x in vs))
        if relevant_conflicts:return Answer("conflict",occurrences=relevant_conflicts,candidates=approximate)
        exact=graph.exact(scope,tuple(q.items())) if graph else ()
        exact_pos=[e for e in exact if e.polarity==1];exact_neg=[e for e in exact if e.polarity==-1]
        ids={dict(e.bindings)[target_role]for e in exact_pos}
        negatives={dict(e.bindings)[target_role]for e in exact_neg}
        if ids&negatives:return Answer("conflict",occurrences=tuple(e.event_id for e in exact),candidates=approximate)
        # A distinct unqualified possible positive destination must not turn
        # a witnessed assertion into a false unique answer.
        weak={dict(v[0])[target_role]for o,vs in variants.items()if o not in auth for v in vs if v[1]==1 and match(v[0])}
        if ids and weak-ids:return Answer("insufficient_evidence",occurrences=tuple(e.event_id for e in exact_pos),candidates=approximate)
        if not ids:
            return Answer("observed_negative" if exact_neg else "unknown",occurrences=tuple(e.event_id for e in exact),candidates=approximate)
        if len(ids)!=1:return Answer("ambiguous",occurrences=tuple(e.event_id for e in exact_pos),candidates=approximate)
        identity=next(iter(ids));matches=tuple(e.event_id for e in exact_pos)
        proof=tuple((o,auth[o][2])for o in matches)
        # A direction can be proposed, but not installed, decoded or authorized
        # as speech; use direct anchor for exact observation, optional input-only
        # Frontier calibration. No output IDs, targets, rank or EOS enters it.
        base=self.anchors.code(identity)
        direction=alignment.project(base) if alignment is not None else base
        return Answer("observed",identity,matches,proof,approximate,tuple((o,geometry[o])for o in matches),tuple(map(float,direction)),False)
    def tensor_candidate(self,scope,cues:Mapping[str,np.ndarray],target_role):
        if not cues or target_role in cues or target_role not in self.roles or any(r not in self.roles for r in cues):raise ValueError("role schema")
        _,_,_,auth,_=self._scope(scope)
        rows=[(o,b)for o,(b,p,refs)in sorted(auth.items())if p==1]
        if not 2<=len(rows)<=1024:return Answer("candidate_unavailable")
        tensor=RoleTensor([[self.anchors.code(i)for _,i in b]for _,b in rows])
        query={self.roles.index(r):_unit(v)for r,v in cues.items()}
        result=tensor.read(query,self.roles.index(target_role))
        if result.status!="addressed":return Answer("candidate_"+result.status)
        # Geometry does not become an observed identity, even with score 1.
        return Answer("candidate_only",candidates=((rows[result.row][0],result.support,result.gap),),direction=(),execution_permitted=False)
    def observed_path(self,first_cue:Cue,hops):
        """Ordered exact observational composition. Never substitute a prediction."""
        current=first_cue;proof=[];last=None
        for step,(scope,src,dst) in enumerate(hops):
            if step==0 and current.role!=src:return Answer("incompatible_role")
            if step:current=Cue(src,current.identity,current.witnesses)
            last=self._query(scope,(current,),dst,derived=bool(step))
            if last.status!="observed":
                return Answer(last.status,proof=tuple(proof))
            proof.append((scope,last.occurrences,last.proof))
            # The next cue is derived from actual observed row sources only.
            refs={ (e,g)for _,proofs in last.proof for g,w,rev,e in proofs}
            current=Cue(dst,last.identity,tuple(sorted(refs)))
        if last is None:return Answer("unknown")
        return Answer("observed_path",last.identity,proof=tuple(proof),direction=last.direction)
    def conditional_law(self,scope,endpoint,subject,closed_schema=False):
        """A W23/W24 learned class is explicitly conditional, not a stored entity or output authority."""
        head=self.claim_laws.heads.get((scope,endpoint))
        if head is None:return ("unknown",None,None)
        kind,value=head.query(subject,closed_schema)
        return kind,value,head.digest if kind=="conditional_known_schema" else None
    def qualify_transport(self,scope_roles,event_ids_by_split):
        """Actual ZANO learned directional transport from current independently
        witnessed full rows. Train and calibration source groups disjoint."""
        frame=MetricFrame.identity(DIM,"knowledge-core:canonical:v1")
        batches=[[],[]];groups=[set(),set()]
        for relation,(scope,src,dst) in sorted(scope_roles.items()):
            _,_,_,auth,_=self._scope(scope)
            for k,stage in enumerate(("train","cal")):
                xs=[];ys=[];receipts=[]
                for o in event_ids_by_split[relation][stage]:
                    if o not in auth or auth[o][1]!=1:raise ValueError("nonqualified source occurrence")
                    b,p,refs=auth[o];d=dict(b)
                    xs.append(self.anchors.code(d[src]));ys.append(self.anchors.code(d[dst]))
                    receipts.append(_digest([scope,o]));groups[k].update(r[0]for r in refs)
                batches[k].append(Transitions(relation,np.array(xs),np.array(ys),tuple(receipts),frame,frame))
        if groups[0]&groups[1]:raise ValueError("source group split leakage")
        return TransportBank.learn(*batches,max_rank=6,min_train=64,min_cal=40),frame
    def predict_transport(self,bank,frame,source,ordered_relations):
        # Output is an unconfirmed candidate vector. Caller must rebind actual
        # observations before any next action or speech.
        return execute_route(bank,self.anchors.code(source),frame,tuple(Hop(r,frame)for r in ordered_relations))
