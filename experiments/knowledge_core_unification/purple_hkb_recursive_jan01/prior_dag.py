"""Finite source-qualified multi-hop HKB proof DAG; detached research only.

Proof DAG shares identical typed subqueries and source evidence; composition
does not create a new observed fact. No hidden target, trained route, or
authority to act. A query may propose alternatives, never collapse them.
"""
from collections import defaultdict
from dataclasses import dataclass,field,asdict
from hashlib import sha256
from functools import cached_property
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,_id,_receipt
from experiments.knowledge_core_unification.hkb.contract import Query,Orientation,encode,name,integer,require

@dataclass(frozen=True)
class Step:
    location:tuple
    predicate:str
    from_role:str
    to_role:str
    def __post_init__(self):
        require(type(self.location)is tuple and len(self.location)==3,"location")
        a,b,t=self.location
        object.__setattr__(self,"location",(name(a),name(b),integer(t)))
        for k in ("predicate","from_role","to_role"):object.__setattr__(self,k,name(getattr(self,k)))
    def key(self,source):return (*self.location,self.predicate,self.from_role,source,self.to_role)
    def packet(self,source):return Query(*self.location,"hkb-compositional-proposal",(0.,)*64,(),False,(Orientation(self.predicate,self.from_role,source,self.to_role,1.),),()).wire()

@dataclass(frozen=True)
class Chain:
    start:str
    steps:tuple
    def __post_init__(self):
        name(self.start)
        require(type(self.steps)is tuple and 1<=len(self.steps)<=3 and all(type(x)is Step for x in self.steps),"bounded typed hops")

@dataclass(frozen=True)
class Edge:
    key:tuple
    target:str
    event:str
    pins:tuple
    query_sha:str
    mode:str                      # observed route or corroborated alternate
    @cached_property
    def id(self):return sha256(encode(asdict(self))).hexdigest()

@dataclass(frozen=True)
class Probe:
    key:tuple
    status:str
    edges:tuple
    pins:tuple
    events:tuple
    @cached_property
    def id(self):return sha256(encode([self.key,self.status,[e.id for e in self.edges],self.pins,self.events])).hexdigest()

@dataclass(frozen=True)
class Branch:
    endpoints:tuple
    edges:tuple

@dataclass(frozen=True)
class Failure:
    prefix:tuple
    step:int
    status:str
    probe:str|None=None

@dataclass(frozen=True)
class Outcome:
    status:str
    complete:tuple=()
    failures:tuple=()
    selected:str|None=None

@dataclass(frozen=True)
class Batch:
    status:str
    epoch:int
    namespace:str
    request_sha:str
    outcomes:tuple=()
    probes:tuple=()
    edges:tuple=()
    probes_computed:int=0
    probes_used:int=0
    flat_postings:int=0
    execution_permitted:bool=field(default=False,init=False)
    source_authority:bool=field(default=False,init=False)
    version:str=field(default="hkb.proof_dag.v1",init=False)
    def wire(self):
        # Canonical wire refers to the edge DAG by hash; no repeated proof payload.
        fields={k:v for k,v in vars(self).items() if k not in ("outcomes","probes","edges")}
        return encode(fields|{"version":self.version,"execution_permitted":self.execution_permitted,"source_authority":self.source_authority,"outcomes":[asdict(x) for x in self.outcomes],
            "probes":[{"key":p.key,"id":p.id,"status":p.status,"edges":[e.id for e in p.edges],"extra_pins":tuple(sorted(set(p.pins)-{pin for e in p.edges for pin in e.pins})),"events":p.events} for p in self.probes],
            "edges":[asdict(e)|{"id":e.id} for e in self.edges]})
    def semantic(self):
        return (self.status,self.epoch,self.namespace,self.request_sha,self.outcomes,self.probes,self.edges)

class Budget(Exception):pass

def _edge_rows(body,step,source,eids,sha,status_hint=None):
    """Independent Atlas event qualification, including ambiguity alternatives."""
    status=[];allpins=[];events=[];eligible=[]
    count=0
    if len(eids)>body._deep:return Probe(step.key(source),"budget_exhausted",(),(),())
    for eid in sorted(eids):
        view=body._atlas.event(body._owner,eid);entries=body._members_of(view)
        count+=len(entries)
        if count>body._deep:return Probe(step.key(source),"budget_exhausted",(),(),())
        key=step.key(source)[:6]
        require(any(key in body._keys(r) for _,r in entries),"posting divergence")
        rows=tuple(sorted(_receipt(p) for p,r in entries));allpins.extend(rows)
        event=entries[0][1].event;events.append(event)
        s=view.status
        if s!="conflict" and len(view.variants[0].groups)<body._minimum:s="insufficient_evidence"
        status.append(s)
        if s=="observed":
            # Event-specific source proof retains all original witness receipts.
            roles=dict(view.variants[0].roles);subject=roles[step.from_role].opaque_id
            target=roles[step.to_role].opaque_id
            require(subject==source,"role posting mismatch")
            eligible.append((target,event,rows))
    overall=("unknown" if not status else "conflict" if "conflict" in status else
             "ambiguous" if len(status)!=1 else status[0])
    if status_hint is not None:require(overall==status_hint,"HKB status disagreement")
    # Conflicting or denied scope blocks every downstream edge; ambiguity keeps
    # independently corroborated alternatives without unique authority.
    edges=() if overall not in ("ambiguous","observed") else tuple(
        Edge(step.key(source),target,event,pins,sha,"candidate_alternate" if overall=="ambiguous" else "observed_edge")
        for target,event,pins in eligible)
    return Probe(step.key(source),overall,edges,tuple(sorted(allpins)),tuple(events))

def probe(body,step,source,postings=None):
    raw=step.packet(source);q=Query.parse(raw);o=q.orientations[0];sha=sha256(q.wire()).hexdigest()
    if postings is not None:
        issue=body._direction(q,o)
        if issue:return Probe(step.key(source),issue,(),(),())
        return _edge_rows(body,step,source,postings.get(step.key(source)[:6],()),sha)
    frame=body.read(raw)
    if frame.status=="observed":
        edge=Edge(step.key(source),frame.identity,frame.events[0],frame.pins,sha,"observed_edge")
        return Probe(step.key(source),frame.status,(edge,),frame.pins,frame.events)
    if frame.status=="ambiguous":
        p=_edge_rows(body,step,source,body._postings.get(step.key(source)[:6],()),sha,frame.status)
        require(p.pins==frame.pins and p.events==frame.events,"proof disagreement")
        return p
    return Probe(step.key(source),frame.status,(),frame.pins,frame.events)

class Session:
    def __init__(self,body,expected_owner=None):
        require(type(body)is KnowledgeBody,"actual HKB owner")
        self.body=body;self.owner=body if expected_owner is None else expected_owner
        self.epoch=body._atlas.epoch
    def _live(self):
        if self.body is not self.owner:return "foreign"
        self.body._atlas._check(self.body._owner)
        if self.body._atlas.epoch!=self.epoch:return "stale"
    def query(self,chains,*,strategy="lazy",max_probes=4096,max_paths=128,max_edges=8192):
        require(type(chains)is tuple and 1<=len(chains)<=1024 and all(type(x)is Chain for x in chains),"bounded batch")
        require(strategy in ("lazy","uncached","flat","source_index"),"strategy")
        require(type(max_probes)is int and 1<=max_probes<=8192 and type(max_paths)is int and 1<=max_paths<=1024 and type(max_edges)is int and 1<=max_edges<=16384,"bounded budgets")
        b=self.body
        request=sha256(encode([tuple(asdict(x) for x in chains),max_probes,max_paths,max_edges,self.epoch,b._owner.namespace])).hexdigest()
        def finish(status,outcomes=(),probes=(),edges=(),computed=0,used=0,flat_count=0):
            return Batch(status,self.epoch,b._owner.namespace,request,tuple(outcomes),tuple(probes),tuple(edges),computed,used,flat_count)
        unavailable=self._live()
        if unavailable:return finish(unavailable)
        postings=None
        if strategy=="flat":
            # Strong exact graph join: one eager live source postings table;
            # no HKB incidence lookup, no cached answer or path.
            postings=defaultdict(set)
            for _,r in b._active.values():
                for key in b._keys(r):postings[key].add(_id(r.scope,r.event))
        unique={};edge_table={};computed=used=0;outcomes=[]
        def get(step,source):
            nonlocal computed,used
            key=step.key(source);used+=1
            if key not in unique or strategy=="uncached":
                if computed>=max_probes:raise Budget
                current=probe(b,step,source,b._postings if strategy=="source_index" else postings);computed+=1
                if current.status=="budget_exhausted":raise Budget
                # Even uncached strategy shares final DAG serialization, not query computation.
                require(key not in unique or unique[key]==current,"probe changed within epoch")
                unique[key]=current
                for e in current.edges:
                    if e.id not in edge_table:
                        if len(edge_table)>=max_edges:raise Budget
                        edge_table[e.id]=e
                return current
            return unique[key]
        try:
            for chain in chains:
                loc=chain.steps[0].location[:2]
                if any(step.location[:2]!=loc for step in chain.steps):
                    outcomes.append(Outcome("different_episode"));continue
                if any(bstep.location[2]<astep.location[2] for astep,bstep in zip(chain.steps,chain.steps[1:])):
                    outcomes.append(Outcome("unordered"));continue
                alive=[Branch((chain.start,),())];failures=[];ambiguous=False
                for i,step in enumerate(chain.steps):
                    nexts=[]
                    for branch in alive:
                        p=get(step,branch.endpoints[-1])
                        if p.status=="ambiguous":
                            ambiguous=True
                            # Even if one survivor completes, the unobserved competitors
                            # cannot be silently ruled out.
                            failures.append(Failure(branch.endpoints,i,"ambiguous",p.id))
                        elif p.status!="observed":
                            failures.append(Failure(branch.endpoints,i,p.status,p.id))
                        for e in p.edges:
                            nexts.append(Branch(branch.endpoints+(e.target,),branch.edges+(e.id,)))
                            if len(nexts)+len(failures)>max_paths:raise Budget
                        if len(failures)>max_paths:raise Budget
                    alive=nexts
                    if not alive:break
                if ambiguous or len(alive)>1:status="ambiguous"
                elif len(alive)==1 and not failures:status="composed_candidate"
                elif not alive and len(failures)==1:status=failures[0].status
                else:status="incomplete"
                outcomes.append(Outcome(status,tuple(alive),tuple(failures),alive[0].endpoints[-1] if status=="composed_candidate" else None))
        except Budget:return finish("budget")
        unavailable=self._live()
        if unavailable:return finish(unavailable)
        return finish("complete",outcomes,tuple(sorted(unique.values(),key=lambda z:z.key)),tuple(sorted(edge_table.values(),key=lambda z:z.id)),computed,used,0 if postings is None else len(postings))
    def verify_current(self,prior,chains,**budget):
        if type(prior)is not Batch or prior.status!="complete":return False
        return prior.semantic()==self.query(chains,**budget).semantic()
