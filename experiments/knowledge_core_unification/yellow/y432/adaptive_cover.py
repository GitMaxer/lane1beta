"""Detached exact support-cover candidate generation and logical map revision.

Uses only current factual HKB support masks, not target answers or native
spikes. This is combinatorial planning, not learned physiological routing.
"""
from __future__ import annotations
from dataclasses import dataclass
from numbers import Integral
from itertools import combinations
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import encode
from experiments.knowledge_core_unification.yellow.y425.zone_activation import Topology,Hypothesis,Chemistry
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y428.routed_resonance import JoinPin,PhysicalMap


def _int(x,lo,hi):
    if isinstance(x,bool) or not isinstance(x,Integral) or not lo<=x<=hi:raise ValueError('bounded integer')
    return int(x)


def _mask(facets):return sum(1<<int(i) for i in facets)


def _sha(x):return sha256(encode(x)).hexdigest()


@dataclass(frozen=True)
class Observation:
    """Current qualified CAL/FIT source and explicit disjoint session/group."""
    qualified: QualifiedPacket
    memory: object
    group: str

    def current(self):
        if type(self.qualified) is not QualifiedPacket or not isinstance(self.group,str) or not self.group or len(self.group)>256:raise ValueError('typed source and explicit group')
        self.qualified.validate(self.memory)
        return self.qualified


def observed_masks(rows,context,*,exclude_pins=(),exclude_groups=(),min_rows=4):
    rows=tuple(rows)
    if not min_rows<=len(rows)<=512:raise ValueError('bounded independent observed cohort')
    pins=set(exclude_pins);groups=set(exclude_groups);sources=set();out=[]
    # Source lineage includes full receipt AND event identity, so revision
    # under a changed hash cannot be silently reused as independent evidence.
    event_ids={p[0] for p in pins}
    for row in rows:
        if type(row) is not Observation:raise ValueError('actual observation required')
        q=row.current();ids={p[0] for p in q.pins};lineage=set(q.pins)
        if q.address[1]!=context or row.group in groups or q.packet.source_pin in sources or pins&lineage or event_ids&ids:
            raise ValueError('cross-context or reused source/group/lineage')
        pins.update(lineage);event_ids.update(ids);groups.add(row.group);sources.add(q.packet.source_pin);out.append(q.field_mask)
    return tuple(out),tuple(sorted(pins)),tuple(sorted(groups))


def zone_masks(physical_map):
    if type(physical_map) is not PhysicalMap:raise ValueError('explicit physical map')
    return tuple(_mask(f) for f in physical_map.zone_facets)


def touched_zones(physical_map,support):
    support=_int(support,1,(1<<64)-1)
    return tuple(i for i,m in enumerate(zone_masks(physical_map)) if m&support)


@dataclass(frozen=True)
class CoverCandidate:
    hypothesis: Hypothesis
    cost: int
    expected_support_count: int
    edge_coactivation_count: int
    objective: int


@dataclass(frozen=True)
class CoverResult:
    status: str
    required_mask: int
    required_zones: tuple[int,...]
    minimum_cost: int
    effective_budget: int
    feasible_count: int
    omitted_count: int
    candidates: tuple[CoverCandidate,...]
    winner: CoverCandidate | None
    observation_count: int
    map_sha: str
    topology_sha: str


def search_cover(h,qualified,memory,pin,physical_map,topology,cal,chemistry,*,budget,permitted_edges=(),required_mask=None,cost_penalty=1,max_candidates=64):
    """Enumerate all complete-cover zone subsets and allowed logical edge subsets.

    Exact objective = count of CAL-supported facets covered + count of CAL
    endpoint coactivations for included logical edges - cost_penalty * cost.
    No label/target/vector utility; counts are not biological benefit. Only an
    explicit permitted-edge subset may enter enumeration, endpoint policy only.
    The bounded edge family is at most 12; no silent approximation. Returned
    top candidates are <=64, omitted feasible count is explicit. Tied objective
    never authorizes a winner. Independent Y425 g may reject any candidate.
    """
    if type(pin) is not JoinPin or pin._owner_ref is not memory.owner or pin!=JoinPin.capture(h,qualified,memory,physical_map,topology):raise ValueError('stale or foreign map/source pin')
    if type(topology) is not Topology or type(chemistry) is not Chemistry:raise ValueError('explicit graph/chemistry')
    budget=_int(budget,0,topology.full_cost);cost_penalty=_int(cost_penalty,0,10**6);max_candidates=_int(max_candidates,2,64)
    # Complete actual support is mandatory; user-specified subset is not enough
    # to produce a native-eligible candidate downstream of Y428.
    required=qualified.field_mask if required_mask is None else _int(required_mask,1,(1<<64)-1)
    if required!=qualified.field_mask:raise ValueError('full factual support required for cover candidates')
    zmask=zone_masks(physical_map);mandatory=touched_zones(physical_map,required)
    edge_cost={(a,b):c for a,b,c in topology.edge_cost}
    edges=tuple(sorted(tuple(x) for x in permitted_edges))
    if len(edges)>12 or len(set(edges))!=len(edges) or any(e not in edge_cost for e in edges):raise ValueError('explicit bounded admitted logical edges')
    cal_masks,_,_=observed_masks(cal,qualified.address[1],exclude_pins=qualified.pins)
    zutil=tuple(sum((m&row).bit_count() for row in cal_masks) for m in zmask)
    eutil={e:sum(bool(zmask[e[0]]&row) and bool(zmask[e[1]]&row) for row in cal_masks) for e in edges}
    min_cost=sum(topology.zone_cost[z] for z in mandatory)
    effective=min(budget,topology.full_cost*chemistry.ceiling()//512)
    base=(_mask(mandatory));feasible_count=0;best=None;second_score=None;kept=[]
    def key(c):return (-c.objective,c.cost,c.hypothesis.zones,c.hypothesis.edges)
    if effective>=min_cost:
        # Every complete cover MUST include every zone intersecting support,
        # because zones form an exclusive partition. All costs positive =>
        # mandatory zones alone are exact minimum; all other zones optional.
        for bits in range(1,256):
            if bits&base!=base:continue
            zones=tuple(i for i in range(8) if bits>>i&1)
            cost0=sum(topology.zone_cost[z] for z in zones)
            if cost0>effective:continue
            util0=sum(zutil[z] for z in zones)
            avail=tuple(e for e in edges if e[0] in zones and e[1] in zones)
            for k in range(len(avail)+1):
                for subset in combinations(avail,k):
                    cost=cost0+sum(edge_cost[e] for e in subset)
                    if cost>effective:continue
                    edge_util=sum(eutil[e] for e in subset)
                    objective=util0+edge_util-cost_penalty*cost
                    ident='z'+''.join(map(str,zones))+'e'+','.join(f'{a}{b}' for a,b in subset)
                    candidate=CoverCandidate(Hypothesis(ident,zones,subset),cost,util0,edge_util,objective)
                    feasible_count+=1
                    # Bounded deterministic top-list; exact winner/tie counted
                    # independently even when most of the feasible family omitted.
                    if best is None or objective>best:second_score=best;best=objective
                    elif second_score is None or objective>second_score:second_score=objective
                    if len(kept)<max_candidates or key(candidate)<key(kept[-1]):
                        kept.append(candidate);kept.sort(key=key);kept=kept[:max_candidates]
    if pin._owner_ref is not memory.owner or pin!=JoinPin.capture(h,qualified,memory,physical_map,topology):raise ValueError('pin changed during cover search')
    # A unique optimal result requires another feasible candidate, and cannot
    # be promoted to factual authority by merely ranking utility.
    winner=kept[0] if feasible_count>=2 and best!=second_score else None
    status='ranked' if winner is not None else 'ambiguous' if feasible_count>=2 else 'deferred'
    return CoverResult(status,required,mandatory,min_cost,effective,feasible_count,feasible_count-len(kept),tuple(kept),winner,len(cal_masks),physical_map.digest(),pin.topology_sha)


def _cover_cost(zones,zone_cost,masks):
    zm=tuple(_mask(f) for f in zones)
    return tuple(sum(c for m,c in zip(zm,zone_cost) if m&s) for s in masks)


@dataclass(frozen=True)
class MapProposal:
    status: str
    parent_sha: str
    proposed: PhysicalMap
    swapped: tuple[int,int,int,int] | None
    fit_before: tuple[int,...]
    fit_after: tuple[int,...]
    cal_before: tuple[int,...]
    cal_after: tuple[int,...]
    evaluated: int


def revise_map(physical_map,topology,fit,cal,*,context,protect_cal=True):
    """Split two logical zones into 7+1 parts and merge crossed singletons.

    Physical cells never change. The two zones must share a physical column;
    preserve eight facets per zone. Exhaustive FIT-only pair swap candidates,
    CAL gate independent of FIT and no HELD access. No CAL per-row regression by
    default. Nonunique FIT optimum or no strict FIT improvement defers. The
    accepted proposal has new structural map hash and cannot reuse prior pins;
    edge graphs/temperature/feedback need fresh qualification under the new map.
    """
    if type(physical_map) is not PhysicalMap or type(topology) is not Topology or len(topology.zone_cost)!=8 or type(protect_cal) is not bool:raise ValueError('explicit map and 8-zone graph')
    fit_masks,fit_pins,fit_groups=observed_masks(fit,context)
    cal_masks,_,_=observed_masks(cal,context,exclude_pins=fit_pins,exclude_groups=fit_groups)
    zones=physical_map.zone_facets;base=physical_map.digest();fb=_cover_cost(zones,topology.zone_cost,fit_masks);cb=_cover_cost(zones,topology.zone_cost,cal_masks)
    # Layout orientation is unchanged physically; candidate memberships only.
    col=[physical_map.facet_cells[z[0]][0]//128 for z in zones]
    best=sum(fb);best_items=[];evaluated=0
    for a,b in combinations(range(8),2):
        if col[a]!=col[b]:continue
        for x in zones[a]:
            for y in zones[b]:
                proposed=list(zones)
                proposed[a]=tuple(sorted((set(zones[a])-{x})|{y}));proposed[b]=tuple(sorted((set(zones[b])-{y})|{x}));proposed=tuple(proposed)
                f=_cover_cost(proposed,topology.zone_cost,fit_masks);total=sum(f);evaluated+=1
                if total<best:best=total;best_items=[((a,b,x,y),proposed,f)]
                elif total==best and total<sum(fb):best_items.append(((a,b,x,y),proposed,f))
    if not best_items:return MapProposal('no_fit_gain',base,physical_map,None,fb,fb,cb,cb,evaluated)
    # Equal arithmetic alternatives are genuine ties. Do not select by CAL.
    # Distinct unobserved filler swaps often tie: this is deliberately conservative.
    if len(best_items)!=1:return MapProposal('fit_tie',base,physical_map,None,fb,fb,cb,cb,evaluated)
    swap,new_zones,fa=best_items[0];ca=_cover_cost(new_zones,topology.zone_cost,cal_masks)
    if sum(ca)>=sum(cb) or (protect_cal and any(a>b for a,b in zip(ca,cb))):
        return MapProposal('cal_refused',base,physical_map,swap,fb,fa,cb,ca,evaluated)
    identity='zap-map-'+_sha([base,swap,new_zones])[:32]
    proposed=PhysicalMap(identity,new_zones,physical_map.facet_cells)
    return MapProposal('proposed',base,proposed,swap,fb,fa,cb,ca,evaluated)
