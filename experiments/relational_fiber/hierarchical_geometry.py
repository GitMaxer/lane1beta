"""RFC-06: certified sparse endpoint index and exact witnessed-edge overlays.

The metric index accelerates hypotheses, not truth. The two-level portal
overlay compresses only ledger-backed edges and reconstructs primitive
receipts. All cache validity is scoped to the pinned ledger revision.
"""
from collections import defaultdict
from dataclasses import dataclass,replace
from heapq import heappop, heappush
from itertools import count
from types import MappingProxyType
import math
import numpy as np

from emergent_roles import _frozen
from recurrent_planning import (GeometricCatalog,Proposal,PlanEdge,GeometricPlanner,SearchBudget,SearchResult,
    PathHypothesis,integrate_path,_hash,_id,_int,_nonnegative)


@dataclass(frozen=True)
class _Ball:
    center: np.ndarray
    radius: float
    children: tuple[int,...]
    members: tuple[int,...]


@dataclass(frozen=True)
class NeighborResult:
    indices: tuple[int,...]
    distances: tuple[float,...]
    certified: bool
    evaluations: int
    visited: int


@dataclass(frozen=True)
class CertifiedBallTree:
    points: np.ndarray
    nodes: tuple[_Ball,...]
    root: int
    build_evaluations: int
    leaf_size: int

    @classmethod
    def build(cls,points,*,leaf_size=12,max_nodes=8192,max_evaluations=2_000_000):
        p=np.asarray(points,dtype=float)
        if (p.ndim!=2 or len(p)<2 or not p.shape[1] or not np.isfinite(p).all()
                or not _int(leaf_size,2) or not _int(max_nodes,1) or not _int(max_evaluations,1)):
            raise ValueError("invalid bounded finite point index")
        p=_frozen(p);nodes=[];evaluations=0
        def split(ix):
            nonlocal evaluations
            if len(nodes)>=max_nodes or evaluations+len(ix)>max_evaluations:
                raise ValueError("tree build budget")
            x=p[ix];center=x.mean(axis=0)
            radius=float(np.max(np.linalg.norm(x-center,axis=1)))
            # Conservative floating-point padding, not a formal exact-arithmetic proof.
            radius+=1e-12*(1+radius+float(np.linalg.norm(center)))
            evaluations+=len(ix);k=len(nodes);nodes.append(None)
            if len(ix)<=leaf_size:
                nodes[k]=_Ball(_frozen(center),radius,(),tuple(map(int,ix)))
            else:
                axis=int(np.argmax(np.var(x,axis=0)))
                order=ix[np.argsort(p[ix,axis],kind="stable")];mid=len(order)//2
                children=(split(order[:mid]),split(order[mid:]))
                nodes[k]=_Ball(_frozen(center),radius,children,())
            return k
        root=split(np.arange(len(p)))
        return cls(p,tuple(nodes),root,evaluations,leaf_size)

    def query(self,state,*,max_evaluations=100_000,max_visits=8192):
        """Certified nearest TWO points; no approximate endpoint promotion.

        Every evaluated center/point consumes the distance budget; if the
        proof is interrupted, the returned partial neighbors are diagnostic.
        """
        x=np.asarray(state,dtype=float)
        if (x.shape!=(self.points.shape[1],) or not np.isfinite(x).all()
                or not _int(max_evaluations) or not _int(max_visits)):
            raise ValueError("invalid query state or budget")
        best=[];queue=[];evaluations=visited=0
        def result(ok):
            return NeighborResult(tuple(i for d,i in best),tuple(d for d,i in best),ok,evaluations,visited)
        def bound(k):
            nonlocal evaluations
            if evaluations>=max_evaluations:return None
            b=self.nodes[k];evaluations+=1
            d=float(np.linalg.norm(x-b.center))
            return max(0.,d-b.radius-1e-12*(1+d))
        r=bound(self.root)
        if r is None:return result(False)
        heappush(queue,(r,self.root))
        while queue:
            low,k=heappop(queue)
            if len(best)==2 and low>best[1][0]+1e-11:
                return result(True)
            if visited>=max_visits:return result(False)
            visited+=1;b=self.nodes[k]
            if b.children:
                for child in b.children:
                    v=bound(child)
                    if v is None:return result(False)
                    if len(best)<2 or v<=best[1][0]+1e-11:heappush(queue,(v,child))
            else:
                for i in b.members:
                    if evaluations>=max_evaluations:return result(False)
                    d=float(np.linalg.norm(x-self.points[i]));evaluations+=1
                    best=sorted(best+[(d,i)])[:2]
        return result(len(best)==2)


@dataclass(frozen=True)
class NeighborBatch:
    results: tuple[NeighborResult,...]
    mode: str
    evaluations: int
    pilot_evaluations: int
    visits: int


def adaptive_neighbors(tree,states,*,max_evaluations,max_query_evaluations=100_000,
                       max_query_visits=8192,pilot_size=12):
    """Fixed unlabeled pilot compares estimated tree work with exact scan.

    Pilot results are reused and all pilot/tree/direct distances are paid.
    Both paths use the same two-neighbor certificate. A poor metric tree
    (e.g. high intrinsic dimension) can choose exact vector scan instead.
    """
    x=np.asarray(states,dtype=float)
    if (x.ndim!=2 or x.shape[1]!=tree.points.shape[1] or not np.isfinite(x).all()
            or not _int(max_evaluations) or not _int(max_query_evaluations)
            or not _int(max_query_visits) or not _int(pilot_size,1)):
        raise ValueError("invalid bounded batch")
    n=len(tree.points);m=len(x);spent=visits=0;out={}
    pilot=tuple(sorted(set(map(int,np.linspace(0,m-1,min(m,pilot_size)))))) if m else ()
    def query(i,use_dense):
        nonlocal spent,visits
        cap=max(0,min(max_query_evaluations,max_evaluations-spent))
        if use_dense and cap>=n:
            ds=np.linalg.norm(tree.points-x[i],axis=1)
            ids=tuple(map(int,np.argsort(ds,kind="stable")[:2]))
            q=NeighborResult(ids,tuple(float(ds[j]) for j in ids),True,n,0)
        else:
            q=tree.query(x[i],max_evaluations=cap,max_visits=max_query_visits)
        spent+=q.evaluations;visits+=q.visited;out[i]=q
    for i in pilot:query(i,False)
    pilot_work=spent
    # Compare measured pilot work, with build amortized over this batch.
    # No oracle labels or prediction quality enter the algorithm choice.
    dense=bool(pilot and all(out[i].certified for i in pilot)
               and max_query_evaluations>=n
               and (pilot_work/len(pilot)+tree.build_evaluations/max(1,m))>=.95*n)
    for i in range(m):
        if i not in out:query(i,dense)
    return NeighborBatch(tuple(out[i] for i in range(m)),
                         "dense_fallback" if dense else "tree",spent,pilot_work,visits)


@dataclass(frozen=True)
class SparseCatalogResult:
    catalog: GeometricCatalog
    tree: CertifiedBallTree
    certified_queries: int
    uncertified_queries: int
    query_evaluations: int
    tree_visits: int
    total_evaluations: int
    mode: str
    pilot_evaluations: int


def sparse_catalog(index,bank,frame,*,world,epoch,costs=None,slack=.005,leaf_size=12,
                   max_nodes=4096,max_distance_evaluations=2_000_000,
                   max_query_evaluations=100_000,max_query_visits=8192,max_macs=100_000_000):
    """RFC-05-compatible catalog using exact ball bounds, budget abstention."""
    if (not _id(world) or not _id(epoch) or not _nonnegative(slack)
            or not all(_int(x,1) for x in (max_nodes,max_distance_evaluations,max_macs))
            or not _int(max_query_evaluations) or not _int(max_query_visits)):
        raise ValueError("invalid sparse catalog configuration")
    if (index.dim,frame.dim,frame.space)!=(bank.dim,bank.dim,bank.space):
        raise ValueError("incompatible coordinate lineage")
    ids=tuple(index.ids);n=len(ids);d=bank.dim
    if n<2 or n>max_nodes:raise ValueError("sparse anchor budget")
    costs=dict((r,1.) for r in bank.relations) if costs is None else dict(costs)
    if not costs or any(bank.model(r) is None or not _nonnegative(v) or v<=0 for r,v in costs.items()):
        raise ValueError("unsupported action cost")
    costs=dict(sorted((r,float(v)) for r,v in costs.items()))
    pre=n*frame.macs+sum(n*bank.model(r).operator.macs for r in costs)
    cap=min(max_distance_evaluations,(max_macs-pre)//d)
    if cap<1:raise ValueError("sparse compute budget")
    anchors=_frozen(frame.canonical(np.asarray([index.anchor(i) for i in ids],float)))
    tree=CertifiedBallTree.build(anchors,leaf_size=leaf_size,max_nodes=2*n,
                                 max_evaluations=cap)
    predictions=np.concatenate([bank.model(r).operator.apply(anchors) for r in costs])
    batch=adaptive_neighbors(tree,predictions,max_evaluations=cap-tree.build_evaluations,
                             max_query_evaluations=max_query_evaluations,max_query_visits=max_query_visits)
    proposals={};certified=0
    for j,r in enumerate(costs):
        m=bank.model(r)
        for i in range(n):
            q=batch.results[j*n+i];certified+=int(q.certified)
            distance=q.distances[0] if q.distances else math.inf
            gap=q.distances[1]-distance if len(q.distances)>1 else 0.
            bound=m.error_radius+slack
            target=ids[q.indices[0]] if q.certified and distance<=bound and gap>2*bound else None
            proposals[ids[i],r]=Proposal(ids[i],r,target,distance,gap,m.error_radius)
    total=tree.build_evaluations+batch.evaluations
    digest=index.anchor_digest()
    # Proposal fingerprint matters on exhaustion: don't reuse a cached scope
    # with a different set of hypotheses.
    scope=_hash("RFC06-sparse",world,epoch,bank.snapshot,frame.fingerprint,ids,digest,
                tuple(costs.items()),float(slack),tuple((k,p.target) for k,p in proposals.items()))
    c=GeometricCatalog(world,epoch,scope,bank,frame,ids,anchors,MappingProxyType(costs),
                       MappingProxyType(proposals),MappingProxyType({i:j for j,i in enumerate(ids)}),
                       digest,pre+total*d,total,float(slack))
    return SparseCatalogResult(c,tree,certified,len(proposals)-certified,batch.evaluations,batch.visits,total,
                               batch.mode,batch.pilot_evaluations)


@dataclass(frozen=True)
class Regions:
    scope: str
    members: object
    centers: tuple[str,...]
    radius: float
    max_cover: float
    point_evaluations: int

    @classmethod
    def discover(cls,catalog,*,radius=.4,max_regions=64,max_evaluations=1_000_000):
        """Deterministic farthest-first cover; no ground-truth cluster labels."""
        if not _nonnegative(radius) or radius<=0 or not _int(max_regions,1) or not _int(max_evaluations,1):
            raise ValueError("invalid region cover budget")
        x=catalog.anchors;n=len(x);centers=[];dist=np.full(n,np.inf);labels=np.zeros(n,dtype=int)
        work=0
        while len(centers)<min(n,max_regions):
            if work+n>max_evaluations:raise ValueError("region work budget")
            j=int(np.argmax(dist));centers.append(j)
            ds=np.linalg.norm(x-x[j],axis=1);work+=n
            better=ds<dist;labels[better]=len(centers)-1;dist=np.minimum(dist,ds)
            if float(dist.max())<=radius:break
        return cls(catalog.scope,MappingProxyType({i:int(l) for i,l in zip(catalog.ids,labels)}),
                   tuple(catalog.ids[j] for j in centers),float(radius),float(dist.max()),work)


@dataclass(frozen=True)
class EvidenceMacro:
    source: str
    destination: str
    edges: tuple[PlanEdge,...]
    energy: float
    level: str  # local_macro | boundary | connector

    @property
    def steps(self):return len(self.edges)


@dataclass(frozen=True)
class OverlayResult:
    status: str
    edges: tuple[PlanEdge,...]
    energy: float | None
    local_expansions: int
    overlay_expansions: int
    scans: int
    macros: int

    @property
    def expansions(self):return self.local_expansions+self.overlay_expansions


class _Work:
    def __init__(self,max_expansions,max_scans):
        if not _int(max_expansions) or not _int(max_scans):raise ValueError("invalid search work budget")
        self.max_expansions=max_expansions;self.max_scans=max_scans;self.expansions=0;self.scans=0
    def expand(self):
        if self.expansions>=self.max_expansions:raise _Exhausted
        self.expansions+=1
    def scan(self):
        if self.scans>=self.max_scans:raise _Exhausted
        self.scans+=1


class _Exhausted(Exception):pass


def _dijkstra(adj,start,work,*,targets=None,reverse=False):
    """Adjacency contains EvidenceMacro; reverse keeps primitive order."""
    serial=count();heap=[(0.,next(serial),start)];best={start:0.};paths={start:()};settled={}
    todo=None if targets is None else set(targets)
    if todo is not None and not todo:return {}
    while heap:
        cost,_,node=heappop(heap)
        if node in settled or cost!=best[node]:continue
        work.expand();settled[node]=(cost,paths[node])
        if todo is not None:
            todo.discard(node)
            if not todo:break
        for arc in adj.get(node,()):
            work.scan();dest=arc.source if reverse else arc.destination;nc=cost+arc.energy
            if nc<best.get(dest,math.inf)-1e-12:
                best[dest]=nc;paths[dest]=(arc,)+paths[node] if reverse else paths[node]+(arc,)
                heappush(heap,(nc,next(serial),dest))
    return settled


def _primitive(ledger):
    c=ledger.catalog
    return tuple(EvidenceMacro(e.source,e.destination,(PlanEdge(e.source,e.relation,e.destination,"observed",e.event_ids),),
                               c.costs[e.relation],"boundary")
                 for e in ledger.edges() if e.status=="observed")


def _adj(arcs,reverse=False):
    a=defaultdict(list)
    for m in arcs:a[m.destination if reverse else m.source].append(m)
    return {k:tuple(v) for k,v in a.items()}


def _flatten(route):
    return tuple(e for arc in route for e in arc.edges)


def confirmed_dijkstra(ledger,start,goal,*,max_expansions=100_000,max_scans=1_000_000,
                       max_steps=4096,max_energy=1e9):
    c=ledger.catalog
    if start not in c.positions or goal not in c.positions or not _int(max_steps) or not _nonnegative(max_energy):
        raise ValueError("invalid confirmed query")
    w=_Work(max_expansions,max_scans)
    try:out=_dijkstra(_adj(_primitive(ledger)),start,w,targets={goal})
    except _Exhausted:return OverlayResult("budget",(),None,w.expansions,0,w.scans,0)
    if goal not in out:return OverlayResult("unknown",(),None,w.expansions,0,w.scans,0)
    cost,route=out[goal];edges=_flatten(route)
    if len(edges)>max_steps or cost>max_energy:return OverlayResult("budget",(),None,w.expansions,0,w.scans,0)
    return OverlayResult("evidence_path",edges,cost,w.expansions,0,w.scans,len(route))


class _OverlayLease:
    """Incrementally check append-only changes since the snapshot.

    Newly agreeing observations preserve the original support. Any novel
    edge/status/destination invalidates; no in-place topology repair.
    """
    def __init__(self,ledger):
        self.ledger=ledger;self.cursor=len(ledger.receipts);self.version=ledger.version
        self.signature={(e.source,e.relation):(e.status,e.destination) for e in ledger.edges()}
        self.stale=False;self.scans=0

    def valid(self,ledger):
        if ledger is not self.ledger or self.stale:return False
        if ledger.version==self.version:return True
        receipts=ledger.receipts
        for r in receipts[self.cursor:]:
            self.scans+=1
            key=r.source,r.relation;e=ledger.edge(*key)
            if e is None or self.signature.get(key)!=(e.status,e.destination):
                self.stale=True;return False
        self.cursor=len(receipts);self.version=ledger.version
        return True


@dataclass(frozen=True)
class PortalOverlay:
    """Exact two-level contraction of the CURRENT observed directed graph.

    A route macro may compose individually witnessed edges, not necessarily
    a single witnessed trajectory. It is not a new synapse/edge receipt.
    Pinned ledger and incremental structural revision validation invalidate
    topology changes; agreeing receipts preserve original support.
    """
    ledger: object
    scope: str
    revision: int
    lease: object
    regions: Regions
    portals: tuple[str,...]
    local: object
    local_reverse: object
    arcs: tuple[EvidenceMacro,...]
    overlay_adjacency: object
    base_edges: int
    build_expansions: int
    build_scans: int
    macro_primitive_refs: int

    @classmethod
    def build(cls,ledger,regions,*,max_expansions=200_000,max_scans=2_000_000,
              max_macros=100_000,max_primitive_refs=1_000_000):
        if (regions.scope!=ledger.catalog.scope or set(regions.members)!=set(ledger.catalog.ids)
                or not _int(max_macros,1) or not _int(max_primitive_refs,1)):
            raise ValueError("invalid hierarchy scope or budget")
        local=[];boundary=[];portals=set()
        primitive=_primitive(ledger)
        for m in primitive:
            if regions.members[m.source]==regions.members[m.destination]:local.append(m)
            else:
                boundary.append(m);portals.update((m.source,m.destination))
        li=_adj(local);lr=_adj(local,True)
        ports=defaultdict(set)
        for p in portals:ports[regions.members[p]].add(p)
        w=_Work(max_expansions,max_scans);macros=list(boundary);refs=len(boundary)
        if len(macros)>max_macros or refs>max_primitive_refs:raise ValueError("overlay size budget")
        try:
            for src in sorted(portals):
                targets=ports[regions.members[src]]-{src}
                for dest,(energy,route) in _dijkstra(li,src,w,targets=targets).items():
                    if dest not in targets:continue
                    edges=_flatten(route)
                    if len(macros)>=max_macros or refs+len(edges)>max_primitive_refs:
                        raise ValueError("overlay size budget")
                    macros.append(EvidenceMacro(src,dest,edges,energy,"local_macro"));refs+=len(edges)
        except _Exhausted:raise ValueError("overlay build work budget") from None
        return cls(ledger,ledger.catalog.scope,ledger.version,_OverlayLease(ledger),regions,tuple(sorted(portals)),
                   MappingProxyType(li),MappingProxyType(lr),tuple(macros),MappingProxyType(_adj(macros)),len(primitive),
                   w.expansions,w.scans,refs)

    def valid(self,ledger):
        return ledger.catalog.scope==self.scope and self.lease.valid(ledger)

    def query(self,ledger,start,goal,*,max_expansions=100_000,max_scans=1_000_000,
              max_steps=4096,max_energy=1e9):
        if not self.valid(ledger):return OverlayResult("stale",(),None,0,0,0,0)
        c=ledger.catalog
        if start not in c.positions or goal not in c.positions or not _int(max_steps) or not _nonnegative(max_energy):
            raise ValueError("invalid overlay query")
        if start==goal:return OverlayResult("evidence_path",(),0.,0,0,0,0)
        w=_Work(max_expansions,max_scans);local_work=None
        try:
            start_ports={i for i in self.portals if self.regions.members[i]==self.regions.members[start]}
            goal_ports={i for i in self.portals if self.regions.members[i]==self.regions.members[goal]}
            forward=start_ports-{start}
            if self.regions.members[start]==self.regions.members[goal]:forward.add(goal)
            a=_dijkstra(self.local,start,w,targets=forward)
            b=_dijkstra(self.local_reverse,goal,w,targets=goal_ports-{goal},reverse=True)
            connectors=[]
            for d in sorted(forward & a.keys()):
                cost,path=a[d];connectors.append(EvidenceMacro(start,d,_flatten(path),cost,"connector"))
            for s in sorted((goal_ports-{goal}) & b.keys()):
                cost,path=b[s];connectors.append(EvidenceMacro(s,goal,_flatten(path),cost,"connector"))
            local_work=w.expansions
            adj=dict(self.overlay_adjacency)
            for k,items in _adj(connectors).items():adj[k]=adj.get(k,())+items
            answer=_dijkstra(adj,start,w,targets={goal})
        except _Exhausted:
            return OverlayResult("budget",(),None,w.expansions if local_work is None else local_work,
                                 0 if local_work is None else w.expansions-local_work,w.scans,0)
        if goal not in answer:return OverlayResult("unknown",(),None,local_work,w.expansions-local_work,w.scans,0)
        energy,route=answer[goal];edges=_flatten(route)
        if len(edges)>max_steps or energy>max_energy:
            return OverlayResult("budget",(),None,local_work,w.expansions-local_work,w.scans,0)
        return OverlayResult("evidence_path",edges,energy,local_work,w.expansions-local_work,w.scans,len(route))


class HierarchicalConfirmedPlanner(GeometricPlanner):
    """RFC-05 controller adapter: compress confirmed-only single-path queries.

    Unknown hypotheses and multi-alternative searches use the base planner.
    Macro paths expand back to primitive receipts; the recurrent controller
    still requests one action and waits for an independent measurement.
    """
    def __init__(self,catalog,overlay):
        super().__init__(catalog)
        if overlay.scope!=catalog.scope:raise ValueError("overlay scope mismatch")
        self.overlay=overlay;self.overlay_queries=0;self.fallbacks=0

    def search(self,ledger,start,goal,*,state=None,start_radius=0.,budget=SearchBudget(),
               unknown_penalty=.75,alternatives=2,allow_unknown=True,use_potential=True):
        self._check(ledger);c=self.catalog
        def base(b):
            self.fallbacks+=1
            return super(HierarchicalConfirmedPlanner,self).search(
                ledger,start,goal,state=state,start_radius=start_radius,budget=b,
                unknown_penalty=unknown_penalty,alternatives=alternatives,
                allow_unknown=allow_unknown,use_potential=use_potential)
        if allow_unknown or alternatives!=1 or not self.overlay.valid(ledger):
            return base(budget)
        if start not in c.positions or goal not in c.positions or not _nonnegative(start_radius) or not _nonnegative(unknown_penalty):
            raise ValueError("invalid hierarchical search")
        state=c.anchor(start) if state is None else np.asarray(state,float)
        if (state.shape!=(c.bank.dim,) or not np.isfinite(state).all()
                or np.linalg.norm(state-c.anchor(start))>start_radius+c.slack):
            raise ValueError("invalid actual state")
        if start==goal:return SearchResult("already_at_goal",(),0,0,0,False,0,False,0)
        if not budget.max_expansions or not budget.max_generated or not budget.max_steps:
            return SearchResult("budget_exhausted",(),0,0,0,False,0,True,0)
        self.overlay_queries+=1
        q=self.overlay.query(ledger,start,goal,max_expansions=budget.max_expansions,
                             max_scans=budget.max_generated-1,max_steps=budget.max_steps,max_energy=budget.max_energy)
        used=q.scans+1
        if q.status=="evidence_path":
            i=integrate_path(c,state,start_radius,q.edges,budget.max_integration_macs)
            h=PathHypothesis(q.edges,q.energy,q.energy,0,i,"evidence_path",c.scope,ledger.version)
            return SearchResult("plan",(h,),q.expansions,used,0,False,i.macs,False,0)
        # Exact min-energy path can violate a depth constraint despite a
        # different feasible path. Fall back only within the remaining work.
        if q.status=="budget" and q.expansions<budget.max_expansions and used<budget.max_generated:
            fallback=base(replace(budget,max_expansions=budget.max_expansions-q.expansions,
                                  max_generated=budget.max_generated-used))
            return replace(fallback,expansions=fallback.expansions+q.expansions,generated=fallback.generated+used)
        return SearchResult("budget_exhausted" if q.status=="budget" else "no_candidate",(),
                            q.expansions,used,0,False,0,q.status=="budget",0)
