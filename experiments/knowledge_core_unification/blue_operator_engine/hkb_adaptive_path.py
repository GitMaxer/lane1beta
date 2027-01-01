"""Observed Atlas pairs, fixed typed 64D transport, and bounded path evidence.

All path outputs remain inferred candidates. An actual external HKB event,
not a predicted vector, is the only feedback authority.
"""
from __future__ import annotations

from dataclasses import dataclass,field as dc_field
from hashlib import sha256
from pathlib import Path
from collections import defaultdict
from types import MappingProxyType
from itertools import product
from time import perf_counter_ns
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..hkb.body import KnowledgeBody,Frame
from ..hkb.contract import LABELS,Query,SPATIAL_EVENT,SPATIAL_QUERY,decode,encode,require
from ..hkb.joint import factual
from ..hkb.lattice import Field
from ..hkb.trajectory import freeze
from .adaptive_path import PathPolicy,ScalarFeedback,Chemistry,SuccessfulProgramEvidence,SuccessfulLengthEvidence

BODY_BLOB="cc22fffdb686f02f3648382c43d9c5b23513f975"
FACETS=tuple(range(16))
ROLES=("agent","patient")
OP_NAMES=("0","1","2","3")
WIDTH=64


def verify_body_blob():
    from hashlib import sha1
    import inspect
    b=Path(inspect.getfile(KnowledgeBody)).read_bytes()
    require(sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==BODY_BLOB,"unexpected KnowledgeBody blob")


@dataclass(frozen=True)
class EventRef:
    scope:str
    context:str
    time:int
    predicate:str
    event:str
    left:str
    right:str
    partition:str


def query(ref,reverse=False,provenance="declared-witness"):
    return encode({"version":SPATIAL_QUERY,"scope":ref.scope,"context":ref.context,"time":ref.time,
        "cue64":[0.]*64,"micro":{},"levels":{},"uncertain":False,"provenance":provenance,
        "orientations":[{"predicate":ref.predicate,"identity":ref.right if reverse else ref.left,
             "from_role":ROLES[1 if reverse else 0],"to_role":ROLES[0 if reverse else 1],"confidence":1.}]})


def observation_packet(ref,group,before,after,revision=0):
    """External declared synthetic measurement packet, never model output."""
    def fields(f):
        require(type(f) is Field,"typed external Field required")
        return {LABELS[i]:list(w)for i,_,w in f.rows},{LABELS[i]:v for i,v,_ in f.rows}
    b,bl=fields(before);a,al=fields(after)
    return encode({"version":SPATIAL_EVENT,"origin":"external","source":f"{ref.event}.{group}",
        "revision":revision,"group":group,"event":ref.event,"scope":ref.scope,"context":ref.context,
        "time":ref.time,"predicate":ref.predicate,"left":ref.left,"right":ref.right,"present":True,
        "before":b,"after":a,"before_levels":bl,"after_levels":al,"partition":ref.partition,"intervals":{}})


def _assert_facts(body,ref,raw,reverse):
    row=factual(body,Query.parse(raw))
    frame=row.evidence
    require(frame.status=="observed" and frame.events==(ref.event,),"unobserved, ambiguous or different event")
    ident=ref.left if reverse else ref.right
    anchor=body._anchors[ident]
    require(frame.identity==anchor.opaque_id and frame.anchor==anchor.digest,"target anchor mismatch")
    require(row.paired.rows and row.conflict_mask==row.insufficient_mask==0 and
            row.micro_mask==row.level_mask==row.paired.mask,"joint facet/level witness required")
    require(body.current(raw,frame),"stale factual read")
    require(len(frame.groups)>=body._minimum,"independent source support missing")
    for sid,*_ in frame.pins:
        _,r=body._active[sid]
        # Only source metadata checked here. Field values originate exclusively
        # from public factual before/after reads.
        require((r.scope,r.context,r.time,r.predicate,r.event,r.left,r.right,r.partition)==
            (ref.scope,ref.context,ref.time,ref.predicate,ref.event,ref.left,ref.right,ref.partition),"source metadata mismatch")
    return frame,row.paired


@dataclass(frozen=True)
class ObservedPair:
    ref:EventRef
    forward:bytes
    reverse:bytes
    forward_frame:Frame
    reverse_frame:Frame
    before:Field
    after:Field
    pins:tuple
    owner:object=dc_field(repr=False,compare=False)
    atlas:object=dc_field(repr=False,compare=False)

    def wire(self):
        return encode({"ref":vars(self.ref),"forward":decode(self.forward),"reverse":decode(self.reverse),
            "forward_frame":decode(self.forward_frame.wire()),"reverse_frame":decode(self.reverse_frame.wire()),
            "before":self.before.rows,"after":self.after.rows,"pins":self.pins})

    def current(self,body):
        if body._owner is not self.owner or body._atlas is not self.atlas:return False
        try:
            a,af=_assert_facts(body,self.ref,self.forward,False)
            b,bf=_assert_facts(body,self.ref,self.reverse,True)
            return (a.wire()==self.forward_frame.wire()and b.wire()==self.reverse_frame.wire()
                    and af==self.after and bf==self.before and a.pins==b.pins==self.pins)
        except (ValueError,KeyError,AttributeError):return False


def capture_pair(body,ref):
    require(type(body)is KnowledgeBody and type(ref)is EventRef,"actual HKB and exact event ref")
    f,r=query(ref),query(ref,True)
    af,a=_assert_facts(body,ref,f,False);bf,b=_assert_facts(body,ref,r,True)
    require(af.events==bf.events and af.pins==bf.pins and af.groups==bf.groups,
        "before/after provenance differs")
    return ObservedPair(ref,f,r,af,bf,b,a,af.pins,body._owner,body._atlas)


def capture_before(body,ref):
    raw=query(ref,True)
    frame,cue=_assert_facts(body,ref,raw,True)
    return raw,frame,cue


def pack_field(field):
    """Exact fixed subset of HKB Field.vector layout, using float64 payload.

    16 declared facets × [level/63,p0,p1,p2] = 64 real coordinates.
    Missing facet stays all zero, never interpreted as an observed level0.
    """
    require(type(field)is Field,"typed field")
    arr=np.zeros((16,4),dtype=np.float64)
    for i,level,w in field.rows:
        require(i in FACETS,"field outside declared 16-facet chart")
        arr[FACETS.index(i)]=(level/63,*w)
    return arr.reshape(WIDTH)


def unpack_field(x,tol=1e-12):
    a=np.asarray(x,dtype=float)
    require(a.shape==(WIDTH,)and np.isfinite(a).all(),"typed 64D field")
    rows=[]
    for i,v in zip(FACETS,a.reshape(16,4)):
        if np.max(abs(v))<=tol:continue
        level=int(round(float(v[0])*63))
        require(0<=level<64 and abs(v[0]-level/63)<=tol,"invalid inferred ordinal")
        w=tuple(float(z)for z in v[1:])
        require(min(w)>=0 and max(w)<=1 and abs(sum(w)-1)<=tol,"invalid inferred simplex")
        rows.append((i,level,w))
    return Field(tuple(rows))


def _partition_guard(pairs):
    groups={};identities={};sources=set();events=set()
    for pair in pairs:
        part=pair.ref.partition
        require(part in ("fit","validate"),"actual FIT/CAL partition")
        require(pair.ref.event not in events,"duplicated event");events.add(pair.ref.event)
        for pin in pair.pins:
            require(pin[0]not in sources,"duplicate source");sources.add(pin[0])
            require(groups.setdefault(pin[2],part)==part,"group partition overlap")
        for identity in (pair.ref.left,pair.ref.right):
            require(identities.setdefault(identity,part)==part,"identity partition overlap")
    return groups,identities


def learn_geometry(pairs):
    """Unknown exact coordinate permutation from actual paired observations."""
    fit=[p for p in pairs if p.ref.partition=="fit"];cal=[p for p in pairs if p.ref.partition=="validate"]
    require(fit and cal,"FIT and CAL observations required")
    x=np.stack([pack_field(p.before)for p in fit]);y=np.stack([pack_field(p.after)for p in fit])
    # Each output column is compared to input columns on FIT. No latent
    # mapping supplied. Demand unique exact match across whole 64D.
    cost=np.sum((y[:,:,None]-x[:,None,:])**2,axis=0)
    out,src=linear_sum_assignment(cost)
    p=src.astype(np.int64)
    require(np.array_equal(out,np.arange(WIDTH)),"incomplete assignment")
    require(float(np.max(cost[out,p]))<=1e-20,"unsupported coordinate map")
    sorted_cost=np.sort(cost,axis=1)
    gap=float(np.min(sorted_cost[:,1]-sorted_cost[:,0]))
    require(gap>1e-10,"ambiguous coordinate assignment")
    # Reject numerical coordinate matches that violate typed block semantics.
    for block in p.reshape(16,4):
        require(len(set(map(int,block//4)))==1 and block[0]%4==0 and
            set(map(int,block[1:]%4))=={1,2,3},"non-typed transport")
    cx=np.stack([pack_field(q.before)for q in cal]);cy=np.stack([pack_field(q.after)for q in cal])
    require(np.array_equal(cx[:,p],cy),"CAL exact transport refused")
    return np.frombuffer(p.astype(np.uint8).tobytes(),dtype=np.uint8),gap


def typed_map(law,field):
    # Existing HKB trajectory.freeze learned atom mapping from actual Atlas
    # calibrated facts. Level travels with the whole witnessed facet.
    mp=dict(zip(law.source,law.destination,strict=True))
    out=[]
    for i,level,w in field.rows:
        target=[mp[3*i+j]for j in range(3)]
        require(len({a//3 for a in target})==1,"split typed triad")
        values=[0.]*3
        for j,k in enumerate(target):values[k%3]=w[j]
        out.append((target[0]//3,level,tuple(values)))
    return Field(tuple(sorted(out)))


class BoundBank:
    """Source-local calibration dependencies, fail closed on changed evidence.

    Global epoch is only a fast revalidation trigger. Exact paired receipt
    equality allows unrelated context revisions to preserve this bank;
    an existing trajectory.Program is rebuilt when its global epoch expires.
    """
    def __init__(self,body,pairs,location,operators=OP_NAMES):
        self.body=body;self.owner=body._owner;self.atlas=body._atlas;self.pairs=tuple(pairs)
        self.location=tuple(location);self.names=tuple(operators)
        self.epoch=self.atlas.epoch;self.valid=True
        require(self.pairs and all(p.current(body)for p in self.pairs),"stale calibration pair")
        groups,ids=_partition_guard(self.pairs)
        require(all((p.ref.scope,p.ref.context,p.ref.time)==self.location and p.ref.predicate in self.names for p in pairs),"wrong calibration location")
        maps={};gaps={}
        for op in self.names:maps[op],gaps[op]=learn_geometry([p for p in pairs if p.ref.predicate==op])
        self.maps=MappingProxyType(maps);self.gaps=MappingProxyType(gaps)
        self.typed=freeze(body,self.location,self.names)
        self.typed_digest=self.typed.digest
        # Strong existing typed law, independently derived by HKB freeze.
        require(set(self.names)=={l.name for l in self.typed.laws},"incomplete existing typed law")
        for op in self.names:
            law=next(l for l in self.typed.laws if l.name==op)
            require(all(typed_map(law,p.before)==p.after for p in pairs if p.ref.predicate==op and p.ref.partition=="validate"),
                "existing typed CAL disagreement")
        self.fit_groups=tuple(sorted(k for k,v in groups.items()if v=="fit"))
        self.cal_groups=tuple(sorted(k for k,v in groups.items()if v=="validate"))
        self.fit_ids=tuple(sorted(k for k,v in ids.items()if v=="fit"))
        self.cal_ids=tuple(sorted(k for k,v in ids.items()if v=="validate"))
        self.geometry_digest=self._digest();self._bound=(self.maps,self.pairs,self.geometry_digest)
        self.cache={};self.typed_cache={};self.vector_cache={};self.hits=0;self.misses=0

    def _digest(self):
        return sha256(encode([self.location,[(k,v.tolist())for k,v in sorted(self.maps.items())],
            [sha256(p.wire()).hexdigest()for p in self.pairs],self.typed_digest])).hexdigest()

    def current(self):
        if self.body._owner is not self.owner or self.body._atlas is not self.atlas or not self.valid:return False
        if self.maps is not self._bound[0]or self.pairs is not self._bound[1]or self.geometry_digest!=self._bound[2]:
            self.valid=False;return False
        if self.epoch==self.atlas.epoch and self.typed.current():return True
        if self.geometry_digest!=self._digest():self.valid=False;return False
        if not all(p.current(self.body)for p in self.pairs):
            self.valid=False;return False
        try:
            # Do not bypass existing Program.current global epoch guard.
            new=freeze(self.body,self.location,self.names)
            require(new.current() and new.digest==self.typed_digest,"typed law content changed")
            self.typed=new;self.epoch=self.atlas.epoch
            return True
        except (ValueError,KeyError):self.valid=False;return False

    def _path(self,path):
        p=tuple(path)
        require(1<=len(p)<=3 and all(k in self.names for k in p),"bounded registered operator path")
        return p

    def geometry(self,cue,path,*,checked=True):
        if checked:require(self.current(),"stale calibration authority")
        path=self._path(path)
        if path in self.cache:self.hits+=1;q=self.cache[path]
        else:
            self.misses+=1;q=np.arange(WIDTH,dtype=np.uint8)
            for op in path:q=q[self.maps[op]]
            if len(self.cache)<84:self.cache[path]=q
        return unpack_field(pack_field(cue)[q])

    def typed_path(self,cue,path,*,checked=True):
        if checked:require(self.current(),"stale calibration authority")
        path=self._path(path)
        require(self.typed.current(),"stale typed Program")
        for op in path:
            cue=typed_map(next(l for l in self.typed.laws if l.name==op),cue)
        return cue

    def typed_compiled(self,cue,path,*,checked=True):
        """Strong matched-cache baseline: compose typed atom lookup once."""
        if checked:require(self.current(),"stale calibration authority")
        path=self._path(path)
        # In a bounded enumeration, caller checked current() once. No writes
        # can interleave in this exclusive single-writer fixture.
        if path not in self.typed_cache:
            q=np.arange(3*len(FACETS),dtype=np.uint8)
            for name in path:
                law=next(l for l in self.typed.laws if l.name==name)
                mp={i:j for i,j in zip(law.source,law.destination,strict=True)}
                require(len(mp)==len(q),"typed chart incomplete")
                q=np.array([mp[int(i)]for i in q],dtype=np.uint8)
            self.typed_cache[path]=np.frombuffer(q.tobytes(),dtype=np.uint8)
        q=self.typed_cache[path]
        rows=[]
        for i,level,w in cue.rows:
            target=q[3*i:3*i+3]
            require(len(target)==3 and len(set(map(int,target//3)))==1,"split typed cached triad")
            p=[0.]*3
            for j,k in enumerate(target):p[int(k)%3]=w[j]
            rows.append((int(target[0])//3,level,tuple(p)))
        return Field(tuple(sorted(rows)))

    def match_paths(self,cue,outcome,cap,mode="geometry"):
        require(self.current()and mode in ("geometry","typed","typed_compiled"),"stale bank or mode")
        fn=self.geometry if mode=="geometry"else self.typed_compiled if mode=="typed_compiled"else self.typed_path
        candidates=tuple(tuple(p)for k in range(1,cap+1)for p in product(self.names,repeat=k))
        t=perf_counter_ns()
        matching=tuple(p for p in candidates if fn(cue,p,checked=False)==outcome)
        return matching,len(candidates),perf_counter_ns()-t


    def _vector_library(self,mode):
        if mode not in self.vector_cache:
            paths=tuple(tuple(p)for k in range(1,4)for p in product(self.names,repeat=k))
            maps=[]
            for path in paths:
                if mode=="geometry":
                    q=np.arange(WIDTH,dtype=np.uint8)
                    for name in path:q=q[self.maps[name]]
                elif mode=="typed":
                    q=np.arange(3*len(FACETS),dtype=np.uint8)
                    for name in path:
                        law=next(l for l in self.typed.laws if l.name==name)
                        mp=dict(zip(law.source,law.destination,strict=True))
                        require(len(mp)==len(q),"incomplete typed basis")
                        q=np.asarray([mp[int(i)]for i in q],dtype=np.uint8)
                else:raise ValueError("unknown vectorized mode")
                maps.append(q)
            a=np.ascontiguousarray(maps,dtype=np.uint8)
            self.vector_cache[mode]=(paths,np.frombuffer(a.tobytes(),dtype=np.uint8).reshape(a.shape))
        return self.vector_cache[mode]

    def match_paths_vectorized(self,cue,outcome,cap,mode="geometry"):
        """Matched full candidate batching; exact equality, no inferred write."""
        require(self.current()and mode in ("geometry","typed"),"stale bank or mode")
        n=sum(len(self.names)**k for k in range(1,cap+1))
        require(1<=cap<=3,"bounded candidate library")
        paths,matrix=self._vector_library(mode);q=matrix[:n]
        start=perf_counter_ns()
        if mode=="geometry":
            x=pack_field(cue);y=pack_field(outcome)
            good=np.all(x[q]==y,axis=1)
        elif len(cue.rows)!=len(outcome.rows):
            good=np.zeros(n,dtype=bool)
        else:
            src=np.asarray([i for i,_,_ in cue.rows],dtype=int)
            require(all(i in FACETS for i in src),"outside typed subset")
            dstlev=np.full(len(FACETS),-1,dtype=int);dstw=np.zeros((len(FACETS),3))
            for i,v,w in outcome.rows:
                require(i in FACETS,"outside typed subset")
                dstlev[i]=v;dstw[i]=w
            lev=np.asarray([v for _,v,_ in cue.rows]);w=np.asarray([v for _,_,v in cue.rows]).reshape(len(src),3)
            mapped=q[:,3*src[:,None]+np.arange(3)[None,:]]
            facets=mapped[:,:,0]//3;poles=mapped%3
            # Existing freeze qualified a whole-facet bijection. Cardinality,
            # explicit level sentinel and all matching weights imply equality.
            good=np.all(dstlev[facets]==lev[None,:],axis=1)&np.all(
                dstw[facets[:,:,None],poles]==w[None,:,:],axis=(1,2))
        matching=tuple(paths[int(k)]for k in np.flatnonzero(good))
        return matching,n,perf_counter_ns()-start


@dataclass(frozen=True)
class InferredProgram:
    status:str
    path:tuple=()
    field:Field|None=None
    evidence_digest:str|None=None
    execution_permitted:bool=dc_field(default=False,init=False)


def context_from_ref(ref):
    # Explicit declared measurement context; no target label or program ID.
    bits=ref.context.split("-")
    require(len(bits)==3 and bits[0]=="path"and len(bits[1])==3 and set(bits[1])<={"0","1"}and bits[2]in ("1","2","3"),"typed trial context")
    return tuple(map(int,bits[1])),int(bits[2])


@dataclass(frozen=True)
class PendingTrial:
    ref:EventRef
    raw:bytes
    frame:Frame
    before:Field
    context:tuple
    cap:int
    path:tuple
    ticket:object


class PathSession:
    """Observed feedback-backed policy, source-local stale evidence refusal."""
    def __init__(self,bank,trial_body,*,strategy="incremental",seed=0):
        self.bank=bank;self.body=trial_body;self.owner=trial_body._owner;self.atlas=trial_body._atlas
        self.epoch=self.atlas.epoch;self.valid=True;self.support=[]
        self.policy=PathPolicy(bank.names,strategy=strategy,mode="terminal",program_model=True,retention_guard=True,seed=seed)
        self.pending={};self.log=[];self.feedback_groups=set();self.feedback_ids=set();self._digest_cache=None

    def current(self):
        if self.body._owner is not self.owner or self.body._atlas is not self.atlas or not self.valid or not self.bank.current():return False
        if self.epoch!=self.atlas.epoch:
            if not all(p.current(self.body)for p in self.support):self.valid=False;return False
            self.epoch=self.atlas.epoch
        return True

    def _trial(self,ref,chem):
        require(ref.scope==self.bank.location[0]and ref.time==self.bank.location[2]and ref.predicate=="measurement","outside calibrated scope")
        c,cap=context_from_ref(ref);require(chem.depth()==cap,"chemistry/context cap mismatch")
        return c,cap

    def choose(self,ref,chem,remaining):
        require(self.current(),"stale program evidence")
        ctx,cap=self._trial(ref,chem)
        raw,frame,cue=capture_before(self.body,ref)
        ticket=self.policy.choose(ctx,chem,remaining)
        pending=PendingTrial(ref,raw,frame,cue,ctx,cap,ticket.path,ticket)
        self.pending[ticket.id]=pending
        return pending

    def observe(self,pending):
        require(self.current() and self.pending.get(pending.ticket.id)is pending,"stale or foreign feedback ticket")
        pair=capture_pair(self.body,pending.ref)
        require(pair.reverse_frame.wire()==pending.frame.wire()and pair.before==pending.before,"before changed between choice and observation")
        require(pair.ref.partition=="fit"and not set(pair.forward_frame.groups)&set(self.bank.fit_groups+self.bank.cal_groups),"trial/calibration source overlap")
        require(not set(pair.forward_frame.groups)&self.feedback_groups and not {pair.ref.left,pair.ref.right}&self.feedback_ids,"reused outcome evidence source")
        result=self.bank.geometry(pair.before,pending.path)
        reward=float(result==pair.after)
        # Scalar only. Pair and inferred result retained separately for
        # provenance, never written into the Atlas as facts.
        self.policy.observe(ScalarFeedback(pending.ticket.id,reward))
        self.support.append(pair);self.feedback_groups.update(pair.forward_frame.groups);self.feedback_ids.update((pair.ref.left,pair.ref.right))
        self.log.append({"event":pair.ref.event,"path":pending.path,"reward":reward,"pins":pair.pins})
        self._digest_cache=None
        del self.pending[pending.ticket.id]
        return reward

    def digest(self):
        m=self.policy
        if self._digest_cache is None:
            self._digest_cache=sha256(encode([self.bank.geometry_digest,[sha256(p.wire()).hexdigest()for p in self.support],
                 sorted(m.paths),sorted((str(k),v)for k,v in m.terminal.exact.items()),self.log])).hexdigest()
        return self._digest_cache

    def infer(self,ref,chem,query_body=None):
        if not self.current():return InferredProgram("stale_evidence")
        try:
            qb=self.body if query_body is None else query_body
            require(type(qb)is KnowledgeBody and (qb is self.body or ref.partition=="validate"),"held body must be distinct declared validation")
            c,cap=self._trial(ref,chem);_,frame,cue=capture_before(qb,ref)
            path=self.policy.select_greedy(c,chem)
            return InferredProgram("inferred_candidate_only",path,self.bank.geometry(cue,path),self.digest())
        except (ValueError,KeyError):return InferredProgram("refused")


class OutcomeSearch:
    """Strong full observed-outcome consistency baseline.

    A uniquely matching candidate path is an INFERENCE from an observed
    before/after pair and qualified operators, not a directly observed path.
    Never label it as an Atlas fact or feed it as observed terminal reward.
    """
    def __init__(self,bank,body,mode):
        self.bank=bank;self.body=body;self.mode=mode;self.owner=body._owner;self.atlas=body._atlas
        self.epoch=self.atlas.epoch;self.support=[];self.hypotheses=[];self.templates=SuccessfulProgramEvidence(bank.names)
        self.lengths=SuccessfulLengthEvidence();self.exact=defaultdict(set);self.valid=True
        self.candidates=0;self.ns=0;self.groups=set();self.ids=set()
    def current(self):
        if not self.valid or self.owner is not self.body._owner or self.atlas is not self.body._atlas or not self.bank.current():return False
        if self.epoch!=self.atlas.epoch:
            if not all(p.current(self.body)for p in self.support):self.valid=False;return False
            self.epoch=self.atlas.epoch
        return True
    def observe(self,ref,chem):
        require(self.current() and ref.scope==self.bank.location[0]and ref.time==self.bank.location[2]
            and ref.predicate=="measurement"and ref.partition=="fit","stale or wrong trial")
        c,cap=context_from_ref(ref);require(cap==chem.depth(),"cap mismatch")
        p=capture_pair(self.body,ref)
        require(not set(p.forward_frame.groups)&(self.groups|set(self.bank.fit_groups+self.bank.cal_groups))and
             not {ref.left,ref.right}&self.ids,"reused evidence")
        matches,n,ns=self.bank.match_paths(p.before,p.after,cap,self.mode)
        self.candidates+=n;self.ns+=ns;self.support.append(p)
        self.groups.update(p.forward_frame.groups);self.ids.update((ref.left,ref.right))
        status="inferred_unique"if len(matches)==1 else "ambiguous"if matches else"no_match"
        self.hypotheses.append({"event":ref.event,"status":status,"paths":matches,"pins":p.pins})
        if len(matches)==1:
            path=matches[0]
            self.templates.observe(c,cap,path);self.lengths.observe(c,cap,len(path));self.exact[(c,cap)].add(path)
        return status
    def digest(self):
        return sha256(encode([self.bank.geometry_digest,self.mode,self.hypotheses])).hexdigest()
    def infer(self,ref,chem,query_body=None):
        if not self.current():return InferredProgram("stale_evidence")
        try:
            qb=self.body if query_body is None else query_body
            require(type(qb)is KnowledgeBody and (qb is self.body or ref.partition=="validate"),"held body must be distinct declared validation")
            require(ref.scope==self.bank.location[0]and ref.time==self.bank.location[2]and ref.predicate=="measurement","outside scope")
            c,cap=context_from_ref(ref);require(cap==chem.depth(),"cap mismatch")
            _,_,cue=capture_before(qb,ref)
            exact=self.exact.get((c,cap),set())
            if len(exact)==1:path=next(iter(exact))
            elif len(exact)>1:return InferredProgram("ambiguous")
            else:
                options=[]
                for length in range(1,cap+1):
                    lp,ln=self.lengths.estimate(c,cap,length)
                    if ln<2 or lp<1/cap-.02:continue
                    best=[self.templates.best(c,cap,j,self.bank.names)for j in range(1,length+1)]
                    if not all(q>.40 and s>=2 for(q,s),op in best):continue
                    path=tuple(op for _,op in best)
                    score=np.log(lp)+sum(np.log(q)for(q,_),op in best)
                    options.append((score,path))
                if not options:return InferredProgram("insufficient_evidence")
                path=max(options)[1]
            fn=self.bank.geometry if self.mode=="geometry"else self.bank.typed_path
            return InferredProgram("inferred_candidate_only",path,fn(cue,path),self.digest())
        except (ValueError,KeyError):return InferredProgram("refused")
