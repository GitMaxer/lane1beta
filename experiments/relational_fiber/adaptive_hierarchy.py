"""RFC-07: local witnessed topology repair and bounded region plasticity.

Rebuild shortest-path macros only in changed regions. Primitive and macro
indexes are assembled transactionally. Scope/ledger changes are forbidden;
conflicted primitive arcs are removed, never reinterpreted as new evidence.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from types import MappingProxyType
import math
import numpy as np

from recurrent_planning import PlanEdge, _int, _nonnegative
from hierarchical_geometry import (EvidenceMacro, OverlayResult, PortalOverlay, Regions,
                                   _Work, _Exhausted, _dijkstra, _adj, _flatten, HierarchicalConfirmedPlanner)


@dataclass(frozen=True)
class RegionPiece:
    local: tuple
    ports: tuple[str,...]
    macros: tuple
    expansions: int
    scans: int
    edge_checks: int


@dataclass(frozen=True)
class RepairReport:
    status: str
    receipt_scans: int
    changed_keys: int
    dirty_regions: int
    reused_regions: int
    expansions: int
    scans: int
    edge_checks: int
    assembly_items: int
    regions: int
    splits: int=0
    merges: int=0
    geometry_evaluations: int=0


def _arc(ledger,key):
    e=ledger.edge(*key)
    if e is None or e.status!="observed":return None
    return EvidenceMacro(e.source,e.destination,
                        (PlanEdge(e.source,e.relation,e.destination,"observed",e.event_ids),),
                        ledger.catalog.costs[e.relation],"boundary")


def _piece(region,members,keys,arcs,w,max_macros,max_refs):
    local=[];ports=set()
    for k in sorted(keys):
        a=arcs[k]
        if members[a.source]==members[a.destination]:
            local.append(a)
        else:
            if members[a.source]==region:ports.add(a.source)
            if members[a.destination]==region:ports.add(a.destination)
    before=w.expansions,w.scans
    li=_adj(local);macros=[];refs=0
    for src in sorted(ports):
        targets=ports-{src}
        for dest,(energy,route) in _dijkstra(li,src,w,targets=targets).items():
            if dest in targets:
                edges=_flatten(route);refs+=len(edges)
                if len(macros)>=max_macros or refs>max_refs:raise _Exhausted
                macros.append(EvidenceMacro(src,dest,edges,energy,"local_macro"))
    return RegionPiece(tuple(local),tuple(sorted(ports)),tuple(macros),
                       w.expansions-before[0],w.scans-before[1],len(keys))


class _RevisionLease:
    """Immutable publication lease; only same revision may query."""
    def __init__(self,ledger):
        self.ledger=ledger;self.version=ledger.version
    def valid(self,ledger):
        return ledger is self.ledger and ledger.version==self.version


class AdaptiveHierarchy:
    """Incrementally repaired RFC-06-compatible overlay.

    Changes are derived from appended receipts. Agreeing receipts retain old
    witness IDs. Dirty regions include both endpoint regions of changed
    boundaries, so portal creation/removal invalidates the appropriate macros.
    Region edit reclassifies incident edges of moved nodes. Transactionally
    assemble an immutable snapshot (global linear bookkeeping, measured).
    Failed budget never publishes a partial repair. Stale query abstains;
    existing RFC-06 controller can use its ordinary flat fallback.
    """
    def __init__(self,ledger,regions,*,max_expansions=200_000,max_scans=2_000_000,
                 max_macros=100_000,max_refs=1_000_000,max_receipts=8192,
                 max_edge_checks=1_000_000,max_assembly=2_000_000):
        if (regions.scope!=ledger.catalog.scope or set(regions.members)!=set(ledger.catalog.ids)
                or not all(_int(x,1) for x in (max_expansions,max_scans,max_macros,max_refs,max_receipts,max_edge_checks,max_assembly))
                or any(not _int(v) for v in regions.members.values())):
            raise ValueError("invalid bounded hierarchy")
        self.ledger=ledger;self.scope=ledger.catalog.scope;self.members=dict(regions.members)
        self.radius=regions.radius;self._next=max(self.members.values())+1
        self.limits=(max_expansions,max_scans,max_macros,max_refs,max_receipts,max_edge_checks,max_assembly)
        self.cursor=0;self.arcs={};self.incident={};self.by_region={};self.pieces={};self.snapshot=None
        self.last=self.repair()
        if self.last.status!="published":raise ValueError("initial hierarchy budget")

    def valid(self,ledger):
        return ledger is self.ledger and self.snapshot is not None and self.snapshot.valid(ledger)

    def query(self,ledger,start,goal,**kwargs):
        if not self.valid(ledger):return OverlayResult("stale",(),None,0,0,0,0)
        return self.snapshot.query(ledger,start,goal,**kwargs)

    def _transaction(self,members,*,splits=0,merges=0,geo=0,max_expansions=None,max_scans=None):
        l=self.ledger;me,ms,mm,mr,mt,mcheck,ma=self.limits
        if max_expansions is not None:
            if not _int(max_expansions):raise ValueError("invalid repair budget")
            me=min(me,max_expansions)
        if max_scans is not None:
            if not _int(max_scans):raise ValueError("invalid repair budget")
            ms=min(ms,max_scans)
        w=_Work(me,ms);receipt_scans=changed_count=checks=assembly=0
        dirty=set()
        def report(status,reused=0):
            return RepairReport(status,receipt_scans,changed_count,len(dirty),reused,w.expansions,w.scans,
                                checks,assembly,len(set(members.values())),splits,merges,geo)
        revision=l.version;receipts=l.receipts
        if len(receipts)-self.cursor>mt:return report("budget")
        changed={(r.source,r.relation) for r in receipts[self.cursor:]};receipt_scans=len(receipts)-self.cursor
        moved={n for n,i in members.items() if self.members[n]!=i}
        if self.snapshot is not None and not moved:
            def same(key):
                old=self.arcs.get(key);new=_arc(l,key)
                return old is None and new is None or old is not None and new is not None and old.destination==new.destination
            if all(same(key) for key in changed):
                if revision!=l.version:return report("stale")
                self.snapshot=replace(self.snapshot,revision=revision,lease=_RevisionLease(l),build_expansions=0,build_scans=0)
                self.cursor=len(receipts)
                return report("published",len(self.pieces))
        affected=set(changed)
        for n in moved:affected.update(self.incident.get(n,()))
        old_regions=set(self.members.values());new_regions=set(members.values())
        dirty.update(old_regions^new_regions)
        if self.snapshot is None:dirty.update(new_regions)
        # Work on shallow copy plus copy-on-write buckets. Count all copied
        # records and final assembly, not merely Dijkstra expansions.
        assembly+=len(self.arcs)+len(self.incident)+len(self.by_region)+len(members)+len(self.pieces)
        if assembly>ma:return report("budget")
        arcs=dict(self.arcs);incident=dict(self.incident);by=dict(self.by_region)
        copied_nodes=set();copied_regions=set()
        def nodebucket(n):
            nonlocal assembly
            if n not in copied_nodes:
                incident[n]=set(incident.get(n,()));assembly+=len(incident[n]);copied_nodes.add(n)
            return incident[n]
        def regionbucket(i):
            nonlocal assembly
            if i not in copied_regions:
                by[i]=set(by.get(i,()));assembly+=len(by[i]);copied_regions.add(i)
            return by[i]
        for k in sorted(affected):
            old=arcs.get(k);new=_arc(l,k) if k in changed else old
            if old is not None and new is not None and old.destination==new.destination and k[0] not in moved and old.destination not in moved:
                continue  # preserve original certified receipt references
            if old is None and new is None:continue
            changed_count+=1
            if old is not None:
                for n in {old.source,old.destination}:nodebucket(n).discard(k)
                for i in {self.members[old.source],self.members[old.destination]}:
                    regionbucket(i).discard(k);dirty.add(i)
                del arcs[k]
            if new is not None:
                arcs[k]=new
                for n in {new.source,new.destination}:nodebucket(n).add(k)
                for i in {members[new.source],members[new.destination]}:
                    regionbucket(i).add(k);dirty.add(i)
        pieces={i:x for i,x in self.pieces.items() if i in new_regions}
        try:
            # Unchanged pieces consume the same publication size budget.
            clean=[p for i,p in pieces.items() if i not in dirty]
            remaining_macros=mm-sum(members[a.source]!=members[a.destination] for a in arcs.values())-sum(len(p.macros) for p in clean)
            remaining_refs=mr-sum(members[a.source]!=members[a.destination] for a in arcs.values())-sum(len(a.edges) for p in clean for a in p.macros)
            if min(remaining_macros,remaining_refs)<0:return report("budget")
            for i in sorted(dirty&new_regions):
                keys=by.get(i,())
                if checks+len(keys)>mcheck:return report("budget")
                checks+=len(keys)
                p=_piece(i,members,keys,arcs,w,remaining_macros,remaining_refs);pieces[i]=p
                remaining_macros-=len(p.macros);remaining_refs-=sum(len(a.edges) for a in p.macros)
        except _Exhausted:return report("budget")
        if set(pieces)!=new_regions:raise AssertionError("incomplete region repair")
        # No Dijkstra on clean regions. The global concatenation is explicit.
        local=tuple(a for p in pieces.values() for a in p.local)
        boundary=tuple(a for a in arcs.values() if members[a.source]!=members[a.destination])
        macros=boundary+tuple(a for p in pieces.values() for a in p.macros)
        ports=tuple(sorted({n for p in pieces.values() for n in p.ports}))
        refs=sum(len(a.edges) for a in macros)
        assembly+=len(arcs)+len(local)*2+len(macros)*2+refs+len(ports)+len(affected)+len(members)
        if len(macros)>mm or refs>mr or assembly>ma:return report("budget")
        # Region centers are representative IDs, no new anchor coordinates.
        # Cover bound retained conservatively; region edits do not claim a new
        # certified geometric radius.
        reps={}
        for n,i in members.items():reps[i]=min(n,reps.get(i,n))
        centers=tuple(reps[i] for i in sorted(new_regions))
        regions=Regions(self.scope,MappingProxyType(dict(members)),centers,self.radius,math.inf,0)
        snap=PortalOverlay(l,self.scope,revision,_RevisionLease(l),regions,ports,
                           MappingProxyType(_adj(local)),MappingProxyType(_adj(local,True)),macros,
                           MappingProxyType(_adj(macros)),len(arcs),w.expansions,w.scans,refs)
        if revision!=l.version:return report("stale")
        self.members=dict(members);self.arcs=arcs;self.incident=incident
        self.by_region={i:by.get(i,set()) for i in new_regions}
        self.pieces=pieces;self.snapshot=snap;self.cursor=len(receipts)
        return report("published",len(new_regions-dirty))

    def repair(self,*,max_expansions=None,max_scans=None):
        if self.valid(self.ledger):
            self.last=RepairReport("unchanged",0,0,0,len(self.pieces),0,0,0,0,len(self.pieces))
        else:
            self.last=self._transaction(self.members,max_expansions=max_expansions,max_scans=max_scans)
        return self.last

    def adapt(self,*,split_size=32,min_active=16,split_radius=.65,merge_size=12,merge_radius=.35,
              max_regions=128,max_edits=1,max_geometry=100_000):
        """One or more local structural proposals, driven by observed activity.

        Split large active regions using a local deterministic farthest-first cover.
        Merge small low-activity adjacent regions only within diameter bound.
        Hysteresis split_size > merge_size; no modification to neural anchors.
        An exact snapshot is published only on successful bounded repair.
        """
        if (not self.valid(self.ledger) or not all(_int(x,1) for x in (split_size,min_active,merge_size,max_regions,max_edits,max_geometry))
                or split_size<=merge_size or min_active>split_size or not _nonnegative(merge_radius)
                or not _nonnegative(split_radius) or split_radius==0):
            raise ValueError("invalid or stale adaptation request")
        members=dict(self.members);groups=defaultdict(list)
        for n,i in members.items():groups[i].append(n)
        active={i:len({n for n in ns if self.incident.get(n)}) for i,ns in groups.items()}
        splits=merges=geo=0;next_id=self._next;region_count=len(groups)
        for i in sorted(groups,key=lambda i:(-active[i],-len(groups[i]),i)):
            ns=sorted(groups[i])
            if splits+merges>=max_edits or region_count>=max_regions:break
            if len(ns)<=split_size or active[i]<min_active:continue
            n=len(ns)
            if geo+2*n>max_geometry:break
            x=np.asarray([self.ledger.catalog.anchor(node) for node in ns])
            dist=np.full(n,np.inf);labels=np.zeros(n,dtype=int);centers=[]
            cap=min(n,max_regions-region_count+1)
            while len(centers)<cap and geo+n<=max_geometry:
                j=int(np.argmax(dist));centers.append(j)
                ds=np.linalg.norm(x-x[j],axis=1);geo+=n
                better=ds<dist;labels[better]=len(centers)-1;dist=np.minimum(dist,ds)
                if float(dist.max())<=split_radius:break
            if len(centers)<2 or float(dist.max())>split_radius:continue
            ids=[i]+list(range(next_id,next_id+len(centers)-1))
            for node,label in zip(ns,labels):members[node]=ids[int(label)]
            next_id+=len(centers)-1;region_count+=len(centers)-1;splits+=1
        # Merge untouched pairs only, connected by at least one confirmed edge.
        if not splits:
            neighbors=sorted({tuple(sorted((members[a.source],members[a.destination]))) for a in self.arcs.values()
                              if members[a.source]!=members[a.destination]})
            used=set()
            for a,b in neighbors:
                if merges>=max_edits:break
                if used&{a,b} or len(groups[a])+len(groups[b])>merge_size:continue
                if active[a]+active[b]>=min_active:continue
                ns=groups[a]+groups[b];n=len(ns)
                if geo+n*n>max_geometry:break
                x=np.asarray([self.ledger.catalog.anchor(k) for k in ns])
                diameter=max(float(np.linalg.norm(x-z,axis=1).max()) for z in x);geo+=n*n
                if diameter>merge_radius:continue
                for k in groups[b]:members[k]=a
                used.update((a,b));merges+=1
        if not splits and not merges:
            self.last=RepairReport("unchanged",0,0,0,len(self.pieces),0,0,0,0,len(self.pieces),0,0,geo)
        else:
            self.last=self._transaction(members,splits=splits,merges=merges,geo=geo)
            if self.last.status=="published":self._next=next_id
        return self.last

class AdaptiveConfirmedPlanner(HierarchicalConfirmedPlanner):
    """Maintain the exact overlay before a confirmed-only query.

    Maintenance has an independent finite lifetime budget. Session search
    budgets stay separate; exhausting maintenance triggers flat fallback.
    """
    def __init__(self,catalog,overlay,*,max_repairs=256,max_repair_expansions=100_000,max_repair_scans=1_000_000):
        super().__init__(catalog,overlay)
        if not all(_int(x) for x in (max_repairs,max_repair_expansions,max_repair_scans)):
            raise ValueError("invalid planner maintenance budget")
        self.max_repairs=max_repairs;self.max_repair_expansions=max_repair_expansions;self.max_repair_scans=max_repair_scans
        self.repairs=0;self.repair_expansions=0;self.repair_scans=0;self.repair_receipts=0;self.repair_assembly=0

    def search(self,ledger,start,goal,**kwargs):
        self._check(ledger)
        if (not kwargs.get("allow_unknown",True) and kwargs.get("alternatives",2)==1
                and self.overlay.ledger is ledger and not self.overlay.valid(ledger) and self.repairs<self.max_repairs):
            r=self.overlay.repair(max_expansions=self.max_repair_expansions-self.repair_expansions,
                                  max_scans=self.max_repair_scans-self.repair_scans)
            self.repairs+=1;self.repair_expansions+=r.expansions;self.repair_scans+=r.scans
            self.repair_receipts+=r.receipt_scans;self.repair_assembly+=r.assembly_items
        return super().search(ledger,start,goal,**kwargs)
