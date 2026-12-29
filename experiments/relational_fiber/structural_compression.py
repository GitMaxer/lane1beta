"""RFC13: incremental immutable RFC12 views and exact risk-objective bounds.

The cached atlas index is derived, never a new evidence source. Reverse
Dijkstra uses only admissible current-catalog/ledger arcs, not hidden graph.
"""
from collections import defaultdict, OrderedDict
import time
import heapq
import math
from types import MappingProxyType
from geometric_credit import FiberMemory,FiberSnapshot,HISTORY,MAX_CANDIDATES,MAX_WORLDS,GeometryCreditPlanner


class IncrementalFiberMemory(FiberMemory):
    """Copy-on-write immutable views, append/evict one world batch.
    Checkpoint uses original RFC12 data; derived index rebuilt once on restore.
    Snapshots report zero history scans. Copy/update/ranking work is
    separately exposed at finish.
    """
    def __init__(self,bank_snapshot):
        super().__init__(bank_snapshot)
        self._index={};self._routes={};self._route_keys={}
        self.last_work=0;self.operations=0;self.row_updates=0;self.entry_copies=0;self.route_rank_checks=0;self.update_ns=0

    @staticmethod
    def _route(k):return k[0]=="route" and len(k)>5

    @classmethod
    def from_memory(cls,old):
        if old.pending is not None:raise ValueError("cannot restore live fiber scope")
        t0=time.perf_counter_ns();obj=cls(old.bank_snapshot)
        obj.worlds=set(old.worlds)
        obj.batches.extend(dict(batch) for batch in old.batches)
        by=defaultdict(list);route_keys=defaultdict(set);scans=0
        for batch in obj.batches:
            for k,v in batch.items():
                by[k].append(v);scans+=1
                if cls._route(k):route_keys[k[1]].add(k)
        obj._index={k:tuple(v) for k,v in by.items()}
        obj._route_keys={k:frozenset(v) for k,v in route_keys.items()}
        obj._routes={i:obj._rank(keys,obj._index) for i,keys in obj._route_keys.items()}
        obj.row_updates=scans;obj.route_rank_checks=sum(map(len,obj._route_keys.values()))
        obj.operations=scans+obj.route_rank_checks;obj.last_work=obj.operations
        obj.update_ns=time.perf_counter_ns()-t0
        return obj

    @staticmethod
    def _rank(keys,index):
        return tuple(sorted(keys,key=lambda k:(-len(index[k]),len(k[4:]),k))[:MAX_CANDIDATES])

    def _commit_index(self,added,evicted):
        # Shallow copies preserve old immutable views. Only values affected by
        # a new/evicted world are rebuilt. Each tuple copy and route re-ranking
        # is reported, not just row visits. No stale mutable snapshot alias.
        t0=time.perf_counter_ns();old=self._index;index=dict(old);routes=dict(self._routes);route_keys=dict(self._route_keys)
        copies=len(old)+len(routes)+len(route_keys);rows=rank=0
        touched=set(added)|set(evicted or ())
        cells=defaultdict(set)
        for k in touched:
            vals=old.get(k,())
            if evicted is not None and k in evicted:
                if not vals or vals[0]!=evicted[k]:raise RuntimeError("derived index diverged")
                vals=vals[1:];rows+=1;copies+=len(vals)
            if k in added:vals=vals+(added[k],);rows+=1;copies+=len(vals)
            if vals:index[k]=vals
            else:index.pop(k,None)
            if self._route(k):cells[k[1]].add(k)
        for cell,changed in cells.items():
            keys=set(route_keys.get(cell,()))
            copies+=len(keys)
            for k in changed:
                if k in index:keys.add(k)
                else:keys.discard(k)
            rank+=len(changed)+len(keys)
            if keys:route_keys[cell]=frozenset(keys);routes[cell]=self._rank(keys,index)
            else:route_keys.pop(cell,None);routes.pop(cell,None)
        self._index=index;self._routes=routes;self._route_keys=route_keys
        self.row_updates+=rows;self.entry_copies+=copies;self.route_rank_checks+=rank
        self.last_work=rows+copies+rank;self.operations+=self.last_work
        self.update_ns+=time.perf_counter_ns()-t0

    def begin(self,ticket,ledger):
        c=ticket.catalog
        if (self.pending is not None or ledger.catalog is not c or ledger.receipts
                or c.world in self.worlds or len(self.worlds)>=MAX_WORLDS
                or c.bank.snapshot!=self.bank_snapshot):
            raise ValueError("fresh same-bank fiber world required")
        self.pending=(ticket,ledger)
        # No history scan. Proxy pins old dictionaries, never mutated later.
        return FiberSnapshot(MappingProxyType(self._index),MappingProxyType(self._routes),0)

    def finish(self,session,planner):
        evicted=self.batches[0] if len(self.batches)==HISTORY else None
        r=super().finish(session,planner)
        self._commit_index(self.batches[-1],evicted)
        return {**r,"incremental_row_updates":self.row_updates,
                "incremental_entry_copies":self.entry_copies,"incremental_route_rank_checks":self.route_rank_checks,
                "incremental_last_work":self.last_work}


class ExactRiskBound:
    """On one frozen planner/ledger version, exact unconstrained shortest
    risk-weighted cost in the CURRENT hypothesis graph. Nonnegative costs.
    This is an admissible lower bound under extra step/energy/unknown budgets.
    Equal-cost feasible integrated route certifies objective optimality, not
    real-world safety, outcome probability or deterministic tie equivalence.
    """
    def __init__(self,entries=8):
        if type(entries) is not int or not 1<=entries<=32:raise ValueError("invalid risk bound cache")
        self.entries=entries;self.cache=OrderedDict();self.construct=0;self.relax=0;self.hits=0;self.cap_rejections=0

    def distances(self,planner,ledger,goal,scan_budget,unknown_penalty,use=True):
        planner._check(ledger)
        c=planner.catalog
        if ledger.catalog is not c:raise ValueError("foreign ledger object")
        if (goal not in c.positions or type(scan_budget) is not int or scan_budget<0
                or not math.isfinite(unknown_penalty) or unknown_penalty<0):
            raise ValueError("invalid exact risk bound")
        if not use:return {},0,False
        # Certified for exact ledger object, snapshot version and immutable
        # risk mapping. Current planner stores risk mapping as MappingProxy.
        # Keep strong references, not id alone, to avoid id reuse.
        key=(id(planner),id(ledger),ledger.version,goal,float(unknown_penalty),id(planner.risks))
        if key in self.cache:
            p,l,r,dist=self.cache[key]
            if p is planner and l is ledger and r is planner.risks:
                self.cache.move_to_end(key);self.hits+=1;return dist,0,True
        # Count even unavailable proposals in construction. Reverse relaxation
        # scans at most one arc per proposal in nonnegative Dijkstra.
        proposals=len(c.proposals)
        if 2*proposals>scan_budget:
            self.cap_rejections+=1;return {},0,False
        reverse=defaultdict(list);n=0
        for a in c.ids:
            for e in planner._edges(ledger,a,True):
                uncertain=e.evidence!="observed"
                w=c.costs[e.relation]+(unknown_penalty+planner.risks[e.source,e.relation] if uncertain else 0.)
                if not math.isfinite(w) or w<0:raise ValueError("nonnegative frozen risk cost required")
                reverse[e.destination].append((a,w));n+=1
        self.construct+=proposals
        dist={goal:0.};heap=[(0.,goal)];scans=0
        while heap:
            d,node=heapq.heappop(heap)
            if d!=dist[node]:continue
            for src,cost in reverse[node]:
                scans+=1;nd=d+cost
                if nd<dist.get(src,math.inf):
                    dist[src]=nd;heapq.heappush(heap,(nd,src))
        self.relax+=scans
        if scans>proposals or proposals+scans>scan_budget:raise RuntimeError("risk scan accounting")
        frozen=MappingProxyType(dist)
        self.cache[key]=(planner,ledger,planner.risks,frozen)
        if len(self.cache)>self.entries:self.cache.popitem(last=False)
        return frozen,proposals+scans,False


class RiskCertifiedPlanner(GeometryCreditPlanner):
    """Optional stronger RFC12 route gate, with exact cost certificate.
    Retains the original feedback, path integration, risk tolerance and
    fallback budgets. Shape-match alone never authorizes a route.
    """
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.risk_bound=ExactRiskBound();self.certified_bounds=0;self.bound_rejections=0

    def _route_bound(self,ledger,start,goal,scan_budget,use_potential,energy,unknown,cost,unknown_penalty):
        h,scans,hit=self.risk_bound.distances(self,ledger,goal,scan_budget,unknown_penalty,use_potential)
        total=energy+unknown_penalty*unknown+cost
        ok=start in h and math.isclose(total,h[start],rel_tol=1e-12,abs_tol=1e-9)
        self.certified_bounds+=int(ok);self.bound_rejections+=int(not ok)
        return ok,scans,hit
