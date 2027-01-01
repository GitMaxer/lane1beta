"""Read-only join of Y425 g and an actual current Y427 HKB packet.

No numerical weights are interpreted as source evidence or a native route.
The ingress h and recovered HKB field are different immutable objects.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from hashlib import sha256
from numbers import Integral, Real
import math
import numpy as np
from experiments.knowledge_core_unification.yellow.y425.zone_activation import (
    Decision, Topology, Evidence, fingerprint, route,
)
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.hkb.contract import encode


def _index(x, maximum):
    if isinstance(x,(bool,np.bool_)) or not isinstance(x,Integral) or not 0<=x<=maximum:
        raise ValueError('bounded integer')
    return int(x)


def _digest(value):
    return sha256(encode(value)).hexdigest()


@dataclass(frozen=True)
class PhysicalMap:
    """Explicit 8 logical zones, 8 facets per zone, 4 distinct cells per facet.

    Flattened physical cells 0..255 denote columns (cell//128, cell%128).
    This is a declared experimental mapping, not observed physical connectivity.
    """
    identity: str
    zone_facets: tuple[tuple[int,...],...]
    facet_cells: tuple[tuple[int,...],...]

    def __post_init__(self):
        if not isinstance(self.identity,str) or not self.identity or len(self.identity)>256:
            raise ValueError('map identity')
        zones=tuple(tuple(_index(f,63) for f in z) for z in self.zone_facets)
        cells=tuple(tuple(_index(c,255) for c in row) for row in self.facet_cells)
        if len(zones)!=8 or any(len(z)!=8 for z in zones) or sorted(f for z in zones for f in z)!=list(range(64)):
            raise ValueError('every facet belongs to exactly one logical zone')
        if len(cells)!=64 or any(len(row)!=4 for row in cells) or sorted(c for row in cells for c in row)!=list(range(256)):
            raise ValueError('four exclusive physical cells per facet')
        if any(len({c//128 for f in z for c in cells[f]})!=1 for z in zones):
            raise ValueError('one physical column per microzone')
        object.__setattr__(self,'zone_facets',zones);object.__setattr__(self,'facet_cells',cells)

    @classmethod
    def contiguous(cls):
        return cls('contiguous-8x8x4-v1',tuple(tuple(range(8*i,8*i+8)) for i in range(8)),tuple(tuple(range(4*i,4*i+4)) for i in range(64)))

    def digest(self):
        return _digest([self.identity,self.zone_facets,self.facet_cells])


def _topology_digest(top):
    if type(top) is not Topology or len(top.zone_cost)!=8: raise ValueError('explicit 8-zone topology required')
    return _digest([top.identity,top.zone_cost,top.edge_cost])


@dataclass(frozen=True)
class JoinPin:
    """Capture at issuance; keep this expected pin apart from incoming packet.

    Exact immutable join key, not a signature or authorization token. The
    receiving caller must pin the intended current source independently.
    Pins are process-local: a strong owner reference blocks same-generation
    clone substitution and is not serializable or a native write lease.
    """
    ingress_sha: str
    owner: str
    generation: str
    epoch: int
    address: tuple
    pins: tuple
    field_mask: int
    source_pin: str
    packet_sha: str
    memory_width: int
    binding_seed: int
    map_sha: str
    topology_sha: str
    owner_instance: int
    _owner_ref: object = field(repr=False,compare=False)

    @classmethod
    def capture(cls,h,qualified,memory,physical_map,topology):
        if type(qualified) is not QualifiedPacket or type(physical_map) is not PhysicalMap:
            raise ValueError('actual qualified HKB packet and map required')
        packet=qualified.validate(memory)
        a=packet.h()
        if not np.isfinite(a).all() or a.shape!=(64,4) or np.any(a<0): raise ValueError('finite packet range')
        observed=sum((1<<i) for i in range(64) if np.any(a[i]!=0))
        if observed!=qualified.field_mask or not observed: raise ValueError('exact field support required')
        if any(abs(a[i,:3].sum()-1)>1.e-8 or not 0<=a[i,3]<=1 for i in range(64) if observed>>i&1): raise ValueError('invalid packet field')
        return cls(fingerprint(h),qualified.owner,qualified.generation,qualified.epoch,qualified.address,qualified.pins,qualified.field_mask,packet.source_pin,packet.h_sha,qualified.width,qualified.binding_seed,physical_map.digest(),_topology_digest(topology),id(memory.owner),memory.owner)


@dataclass(frozen=True)
class RoutedResonance:
    status: str
    reason: str
    pin: JoinPin
    decision: Decision
    required_facets: tuple[int,...]
    omitted_facets: tuple[int,...]
    zone_gains: tuple[float,...]
    drive_bytes: bytes | None
    diagnostic_bytes: bytes | None
    configured_dose: float

    @property
    def drive(self):
        return None if self.drive_bytes is None else np.frombuffer(self.drive_bytes,dtype='<f8').reshape(2,128)

    @property
    def diagnostic_drive(self):
        return None if self.diagnostic_bytes is None else np.frombuffer(self.diagnostic_bytes,dtype='<f8').reshape(2,128)


def route_packet(h,qualified,memory,pin,physical_map,topology,hypotheses,evidence,chemistry,calibration,*,budget,dose,required_mask=None,min_probability=.55,min_margin=.10,min_score=0.,cost_penalty=.25):
    """Recalculate g inside the pinned join, never trust an arbitrary Decision.

    A selected plan can produce native-eligible bytes only if every observed
    facet survives. A partial plan is diagnostic and may not deliver a drive;
    requiring a smaller mask does not permit the conversion of a partial fact.
    Invalid/stale pins raise; valid but deferred/ambiguous plans abstain.
    """
    if type(pin) is not JoinPin: raise ValueError('independent expected pin required')
    if pin._owner_ref is not memory.owner or pin.owner_instance!=id(memory.owner): raise ValueError('wrong live HKB owner instance')
    if isinstance(dose,(bool,np.bool_)) or not isinstance(dose,Real) or not math.isfinite(dose) or not 0<dose<=1.e6: raise ValueError('positive finite configured dose')
    dose=float(dose)
    if pin!=JoinPin.capture(h,qualified,memory,physical_map,topology): raise ValueError('ingress/source/owner/generation/map pin mismatch')
    if type(evidence) is not Evidence: raise ValueError('typed planner evidence')
    observed=pin.field_mask
    required=observed if required_mask is None else _index(required_mask,(1<<64)-1)
    if not required or required&~observed: raise ValueError('required support absent from factual packet')
    required_facets=tuple(i for i in range(64) if required>>i&1)
    all_facets=tuple(i for i in range(64) if observed>>i&1)
    decision=route(h,topology,hypotheses,evidence,chemistry,calibration,expected_source=pin.source_pin,expected_context=pin.address[1],expected_generation=pin.epoch,budget=budget,min_probability=min_probability,min_margin=min_margin,min_score=min_score,cost_penalty=cost_penalty)
    def result(status,reason,omitted,gains=(0.,)*8,drive=None,diagnostic=None):
        # Same actual receipt at endpoint: no stale generation or h/source
        # substitution can issue eligible bytes between validation and return.
        if pin._owner_ref is not memory.owner or pin!=JoinPin.capture(h,qualified,memory,physical_map,topology): raise ValueError('pin changed during route')
        return RoutedResonance(status,reason,pin,decision,required_facets,omitted,tuple(map(float,gains)),drive,diagnostic,dose)
    if decision.status!='selected' or decision.chosen is None:
        return result('abstain',decision.reason,all_facets)
    alt=decision.chosen
    gains=np.array(alt.zone_weight,dtype=np.float64)
    # Edge is an endpoint co-activation policy, NOT edge stimulation, transport,
    # measured connectivity, or a learned physiological coupling.
    for (a,b),alpha in zip(topology.edges,alt.edge_weight,strict=True):
        if alpha:
            if a not in alt.zones or b not in alt.zones or (a,b) not in alt.edges: raise ValueError('edge without admitted endpoints')
            gains[a]+=alpha/2;gains[b]+=alpha/2
    if not np.isfinite(gains).all() or np.any(gains<0) or not math.isclose(float(gains.sum()),1.,rel_tol=0,abs_tol=1e-12): raise ValueError('invalid g weights')
    values=qualified.packet.h(); weighted=np.zeros((64,4),dtype='<f8')
    for i,facets in enumerate(physical_map.zone_facets): weighted[list(facets)]=values[list(facets)]*gains[i]
    total=float(weighted.sum())
    # Divide before multiplying by configured dose, to avoid dose/total overflow.
    if total>0: weighted=(weighted/total)*dose
    if not np.isfinite(weighted).all() or np.any(weighted<0): raise ValueError('invalid configured drive')
    omitted=tuple(i for i in all_facets if np.any((values[i]>0)&(weighted[i]<=0)))
    mapped=np.zeros(256,dtype='<f8')
    for i,cells in enumerate(physical_map.facet_cells): mapped[list(cells)]=weighted[i]
    payload=mapped.tobytes()
    if omitted:
        reason='required_support_lost' if any(required>>i&1 for i in omitted) else 'partial_diagnostic_only'
        return result('diagnostic',reason,omitted,gains,diagnostic=payload)
    if not math.isclose(float(mapped.sum()),dose,rel_tol=1e-12,abs_tol=0.):
        return result('abstain','configured_mass_unrepresentable',all_facets,gains)
    return result('admitted','configured_drive_only',(),gains,drive=payload)
