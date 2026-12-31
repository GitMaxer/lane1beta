"""HMT-2: evidence-admitted harmonic morphogenesis and causal resonance.

An adaptive 8 x (4 Fourier planes) chart of the canonical HMT-64 source.
No native default or learned weight changes. Geometry changes are transactional:
only the replaced plane is reconstructed from a bounded source-event ledger.
The missing tail has an explicit analytic error bound, not an invented value.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
from numbers import Integral, Real

import numpy as np

from . import harmonic_microzones as h

M, N, K, W = h.MODULES, h.BINS, h.ACTIVE, h.WIDTH
PLANES = W // 2
SCALE = math.sqrt(2.0 / N)
PAIR_NORM_BOUND = K * SCALE
TOL = 1e-12
TRANSPORT_DRIVE_MIN = .05
FREQS = tuple(range(1, N // 2))


def _int(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _real(value, name, minimum=0., maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real scalar")
    x = float(value)
    if not math.isfinite(x) or x < minimum or (maximum is not None and x > maximum):
        raise ValueError(f"{name} outside finite admitted range")
    return x


def _ro(value, dtype=None):
    arr = np.array(value, dtype=dtype, copy=True)
    arr.setflags(write=False)
    return arr


def _make_phase_table(freqs):
    angles = (2 * np.pi / N) * (np.arange(N)[:, None] * np.asarray(freqs)[None, :] % N)
    return _ro(np.stack((np.cos(angles), np.sin(angles)), axis=-1))


@lru_cache(maxsize=24)
def _phase_table(freqs):
    # Only small deployed frequency sets use this cache.
    return _make_phase_table(freqs)


def _basis(freqs):
    return _phase_table(freqs) * SCALE


@dataclass(frozen=True)
class HarmonicGeometry:
    """Ordered slots are addresses; frequency 1 is an immutable anchor."""
    frequencies: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        try:
            rows = tuple(tuple(_int(f, "frequency", 1) for f in row) for row in self.frequencies)
        except TypeError as exc:
            raise ValueError("expected [8,4] frequency layout") from exc
        if (len(rows) != M or any(len(row) != PLANES or row[0] != 1
                or len(set(row)) != PLANES or any(f >= N//2 for f in row) for row in rows)):
            raise ValueError("each module requires four distinct frequencies 1..127, first fixed to 1")
        object.__setattr__(self, "frequencies", rows)

    @classmethod
    def fixed(cls):
        return cls((h.FREQUENCIES,) * M)

    @property
    def identity(self):
        return "hmt2-" + hashlib.sha256(bytes(f for row in self.frequencies for f in row)).hexdigest()

    def replace(self, module, plane, frequency):
        m, p, f = _int(module,"module"), _int(plane,"plane"), _int(frequency,"frequency",1)
        if m >= M or not 1 <= p < PLANES or f >= N//2 or f in self.frequencies[m]:
            raise ValueError("replace one non-anchor plane with an unused frequency")
        rows = [list(row) for row in self.frequencies]
        rows[m][p] = f
        return HarmonicGeometry(rows)

    def encode(self, bins):
        rows = h._canonical_bins(bins)
        flat = rows.reshape(-1, M, K)
        out = np.empty((len(flat), M, W), dtype=np.float64)
        for m, freqs in enumerate(self.frequencies):
            basis = _basis(freqs)
            for start in range(0,len(flat),1024):
                block = flat[start:start+1024,m]
                out[start:start+1024,m] = basis[block].sum(axis=-3).reshape(len(block),W)
        return out.reshape(rows.shape[:-1] + (W,))

    def rotate(self, coordinates, shifts):
        x = h._vectors(coordinates)
        s = h._shift_vector(shifts)
        out = x.copy()
        for m in np.flatnonzero(s):
            pairs = x[...,m,:].astype(np.float64,copy=False).reshape(x.shape[:-2]+(PLANES,2))
            c,t = _phase_table(self.frequencies[m])[s[m]].T
            a,b = pairs[...,0],pairs[...,1]
            with np.errstate(over="ignore",invalid="ignore"):
                out[...,m,:] = np.stack((a*c-b*t,a*t+b*c),axis=-1).reshape(x.shape[:-2]+(W,))
        if not np.isfinite(out).all():
            raise ValueError("rotation overflow")
        return out


@dataclass(frozen=True)
class ResonanceChemistry:
    """Pre-event chemistry receipt on the shared physiology clock.

    ATP/ADO are local physical pools; ACh/NE/DA/HT and f_mod are global
    native observations. The mapping is explicit, never inferred from 64D.
    """
    tick: int
    time_ms: float
    zone_ids: tuple[int, ...]
    atp: tuple[float, ...]
    ado: tuple[float, ...]
    ach: float
    ne: float
    da: float
    ht: float
    f_mod: float
    awake: bool
    owner_id: str

    def __post_init__(self):
        if not isinstance(self.owner_id,str) or not self.owner_id:
            raise ValueError("explicit source owner identity is required")
        object.__setattr__(self,"tick",_int(self.tick,"chemistry tick"))
        object.__setattr__(self,"time_ms",_real(self.time_ms,"chemistry time"))
        for name in ("zone_ids","atp","ado"):
            seq = tuple(getattr(self,name))
            if len(seq) != M:
                raise ValueError("chemistry requires exactly eight mapped microzones")
            if name == "zone_ids":
                seq = tuple(_int(x,"zone ID") for x in seq)
            else:
                seq = tuple(_real(x,name,0.,1.) for x in seq)
            object.__setattr__(self,name,seq)
        for name in ("ach","ne","da","ht","f_mod"):
            object.__setattr__(self,name,_real(getattr(self,name),name))
        if type(self.awake) is not bool:
            raise ValueError("awake must be a boolean observation")

    @property
    def availability(self):
        return np.asarray(self.atp) * (1.-np.asarray(self.ado))


def capture_native_chemistry(owner, module_to_zone, *, owner_id):
    """Read paused OrganismPhysiology.bundle() and its zonal pools.

    Caller owns exclusive clock access. No owner state changes, no fake
    local global neurotransmitters, no automatic map when G3 has 16 zones.
    """
    ids = tuple(_int(z,"zone ID") for z in module_to_zone)
    count = _int(owner.n_zones,"n_zones",1)
    if len(ids) != M or any(z >= count for z in ids):
        raise ValueError("explicit module-to-zone mapping is required")
    before = (_int(owner.tick,"owner tick"),_real(owner.time_ms,"owner time"))
    bundle = owner.bundle()
    def read(name):
        x = getattr(owner,name)
        if hasattr(x,"detach"):
            x = x.detach().cpu().numpy()
        a = np.asarray(x)
        if a.shape != (count,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all() or np.any((a<0)|(a>1)):
            raise ValueError(f"invalid native {name} pools")
        return tuple(float(a[z]) for z in ids)
    atp,ado = read("zone_atp"),read("zone_ado")
    after = (_int(owner.tick,"owner tick"),_real(owner.time_ms,"owner time"))
    if before != after or before != (_int(bundle["tick"],"bundle tick"),_real(bundle["time_ms"],"bundle time")):
        raise ValueError("chemistry owner advanced during capture")
    return ResonanceChemistry(*before,ids,atp,ado,*(bundle[k] for k in ("ach","ne","da","ht","f_mod")),bundle["awake"],owner_id)


def _sat(x):
    return x/(1.+x)


@dataclass(frozen=True)
class ContrastBatch:
    """Source-only triples; the nearer candidate is derived from SDR overlap.

    No token labels, target responses or future output are consumed. A masked
    module is missing evidence, not an equal distance or observed silence.
    """
    ids: tuple[str, ...]
    owner_id: str
    source_ticks: tuple[int, ...]
    anchor: np.ndarray
    left: np.ndarray
    right: np.ndarray
    observed: np.ndarray


def _contrasts(batch):
    if (not isinstance(batch,ContrastBatch) or isinstance(batch.ids,str)
            or not isinstance(batch.owner_id,str) or not batch.owner_id):
        raise ValueError("expected source-owner-bound ContrastBatch")
    ids = tuple(batch.ids)
    ticks = tuple(_int(t,"source tick") for t in batch.source_ticks)
    a,l,r = (np.asarray(getattr(batch,x)) for x in ("anchor","left","right"))
    mask = np.asarray(batch.observed)
    if (a.ndim!=3 or a.shape[-2:]!=(M,K) or a.shape!=l.shape or a.shape!=r.shape
            or any(x.dtype.kind not in "iu" for x in (a,l,r))
            or mask.shape!=a.shape[:2] or mask.dtype!=np.bool_ or len(ids)!=len(a) or len(ticks)!=len(a)):
        raise ValueError("invalid source contrast shapes")
    if any(not isinstance(i,str) or not i for i in ids) or len(set(ids))!=len(ids):
        raise ValueError("contrast IDs must be unique nonempty strings")
    a,l,r = (h._canonical_bins(np.where(mask[...,None],x,np.arange(K))) for x in (a,l,r))
    gap = h.sparse_overlap(a,l)-h.sparse_overlap(a,r)
    return ids,a,l,r,mask,gap,ticks


def _margin_bank(prepared,m,basis):
    _,a,l,r,mask,gap,_ = prepared
    observed = mask[:,m]
    good = observed & (gap[:,m]!=0)
    # Each source margin is scaled by the exact binary SDR distance gap.
    # Equal-overlap triples aren't a rank target; count them separately.
    sign = np.sign(gap[good,m])
    denominator = 2*np.abs(gap[good,m])
    a,l,r = a[good,m],l[good,m],r[good,m]
    result = np.empty((len(a),len(FREQS)),dtype=np.float64)
    if len(a):
        for start in range(0,len(a),128):
            s = slice(start,start+128)
            x,y,z = (basis[v[s]].sum(axis=-3) for v in (a,l,r))
            distance_gap = ((x-z)**2).sum(axis=-1)-((x-y)**2).sum(axis=-1)
            result[s] = distance_gap * (sign[s]/denominator[s])[:,None]
    return result,int((observed & (gap[:,m]==0)).sum())


@dataclass(frozen=True)
class MorphPolicy:
    max_swaps: int = 2
    min_pairs: int = 8
    min_availability: float = .25
    min_plastic_drive: float = .025
    protected_margin_ratio: float = .5

    def __post_init__(self):
        for name in ("max_swaps","min_pairs"):
            object.__setattr__(self,name,_int(getattr(self,name),name))
        if self.max_swaps>M or self.min_pairs<2:
            raise ValueError("invalid structural budget")
        for name in ("min_availability","min_plastic_drive","protected_margin_ratio"):
            object.__setattr__(self,name,_real(getattr(self,name),name,0.,1.))


@dataclass(frozen=True)
class ModuleMorphEvidence:
    module: int
    status: str
    drive: float
    fit_n: int = 0
    validation_n: int = 0
    protected_n: int = 0
    ties: int = 0
    plane: int | None = None
    old_frequency: int | None = None
    new_frequency: int | None = None
    fit_before: int | None = None
    fit_after: int | None = None
    validation_before: int | None = None
    validation_after: int | None = None
    protected_before: int | None = None
    protected_after: int | None = None


@dataclass(frozen=True)
class MorphProposal:
    source: HarmonicGeometry
    candidate: HarmonicGeometry
    chemistry: ResonanceChemistry
    evidence: tuple[ModuleMorphEvidence, ...]
    policy: MorphPolicy
    evidence_sha256: str

    @property
    def selected(self):
        return tuple(e.module for e in self.evidence if e.status=="selected")


def _positive(m):
    return int(np.count_nonzero(m>TOL))


def _sum(bank,freqs):
    return bank[:,np.asarray(freqs)-1].sum(axis=1)


def _preserved(before,after,ratio):
    good = before>TOL
    return bool(np.all(after[good]>TOL) and np.all(after[good]+TOL>=ratio*before[good]))


def propose_morphogenesis(geometry,fit,validation,protected,chemistry,*,policy=MorphPolicy()):
    """One local plane swap per module, fit-only candidate selection.

    Validation and old protected evidence are gates, never a second search.
    All three source-ID sets must be disjoint; provenance itself is the
    caller's responsibility. Structural changes are bounded and gated by
    actual mapped chemistry. No native ATP is charged by this research API.
    """
    if not isinstance(geometry,HarmonicGeometry) or not isinstance(chemistry,ResonanceChemistry) or not isinstance(policy,MorphPolicy):
        raise ValueError("invalid morphogenesis inputs")
    f,v,p = (_contrasts(x) for x in (fit,validation,protected))
    if any(panel.owner_id!=chemistry.owner_id for panel in (fit,validation,protected)):
        raise ValueError("source contrast owner must match the physiology receipt")
    if len(set(f[0]+v[0]+p[0])) != len(f[0]+v[0]+p[0]):
        raise ValueError("fit/validation/protected source IDs overlap")
    if any(t>chemistry.tick for panel in (f,v,p) for t in panel[-1]):
        raise ValueError("future source observation cannot qualify morphogenesis")
    digest = hashlib.sha256()
    # Canonical, ordered, source-scoped fingerprint of the three panels.
    import json
    for ids,a,l,r,mask,gap,ticks in (f,v,p):
        digest.update(json.dumps([chemistry.owner_id,ids,ticks],separators=(",",":"),ensure_ascii=False).encode())
        for arr in (a,l,r,mask):
            digest.update(arr.tobytes())
    avail = chemistry.availability
    # f_mod is the owner's plasticity gate (already includes DA/NE).
    # This additional local metaplastic policy is an engineering hypothesis.
    drive = avail*_sat(chemistry.f_mod)*_sat(chemistry.ach)*(
        .5+.5*_sat(chemistry.ne))*(.5+.5*_sat(chemistry.da))*(1.-.5*_sat(chemistry.ht))
    if not chemistry.awake:
        drive *= 0.
    evidence = []
    candidates = []
    candidate_basis = None
    for m,old in enumerate(geometry.frequencies):
        d = float(drive[m])
        basic = {"module":m,"drive":d}
        if (not chemistry.awake or chemistry.f_mod==0. or avail[m]<policy.min_availability
                or d<=0. or d<policy.min_plastic_drive):
            evidence.append(ModuleMorphEvidence(status="chemistry_closed",**basic))
            continue
        if candidate_basis is None:
            # 127-frequency search bank is temporary; don't keep it in the
            # hot-path cache after the evidence transaction.
            candidate_basis = _make_phase_table(FREQS) * SCALE
        fb,ft = _margin_bank(f,m,candidate_basis)
        vb,vt = _margin_bank(v,m,candidate_basis)
        pb,pt = _margin_bank(p,m,candidate_basis)
        basic.update(fit_n=len(fb),validation_n=len(vb),protected_n=len(pb),ties=ft+vt+pt)
        if min(len(fb),len(vb),len(pb))<policy.min_pairs:
            evidence.append(ModuleMorphEvidence(status="insufficient_contrasts",**basic))
            continue
        b = _sum(fb,old)
        old_fit = _positive(b)
        best = None
        # Vectorize search per replaceable slot. Each frequency is distinct.
        for plane in range(1,PLANES):
            base = b-fb[:,old[plane]-1]
            proposed = base[:,None]+fb
            correct = (proposed>TOL).sum(axis=0)
            mean = proposed.mean(axis=0)
            was_correct = b>TOL
            preserve = np.all((proposed[was_correct]>TOL) & (
                proposed[was_correct]+TOL>=policy.protected_margin_ratio*b[was_correct,None]),axis=0)
            for frequency in FREQS:
                if frequency in old or not preserve[frequency-1]:
                    continue
                rank = (int(correct[frequency-1]),float(mean[frequency-1]),-plane,-frequency)
                if best is None or rank>best[0]:
                    best = (rank,plane,frequency)
        if best is None:
            evidence.append(ModuleMorphEvidence(status="no_fit_preserving_swap",fit_before=old_fit,**basic))
            continue
        rank,plane,freq = best
        if rank[0]<=old_fit:
            evidence.append(ModuleMorphEvidence(status="no_fit_rank_gain",fit_before=old_fit,fit_after=rank[0],**basic))
            continue
        revised = list(old); revised[plane]=freq
        bv,av = _sum(vb,old),_sum(vb,revised)
        bp,ap = _sum(pb,old),_sum(pb,revised)
        fields = dict(basic,plane=plane,old_frequency=old[plane],new_frequency=freq,
                      fit_before=old_fit,fit_after=rank[0],
                      validation_before=_positive(bv),validation_after=_positive(av),
                      protected_before=_positive(bp),protected_after=_positive(ap))
        if _positive(av)<=_positive(bv) or not _preserved(bv,av,policy.protected_margin_ratio):
            evidence.append(ModuleMorphEvidence(status="validation_rejected",**fields))
        elif _positive(bp)<policy.min_pairs:
            evidence.append(ModuleMorphEvidence(status="insufficient_protected_signal",**fields))
        elif not _preserved(bp,ap,policy.protected_margin_ratio):
            evidence.append(ModuleMorphEvidence(status="retention_rejected",**fields))
        else:
            evidence.append(ModuleMorphEvidence(status="eligible",**fields))
            # Budget ranking is based on fit gains and chemical drive, not
            # validation optimization. Stable tiebreak: module identity.
            candidates.append((rank[0]-old_fit,rank[1],d,-m,m,plane,freq))
    selected = sorted(candidates,reverse=True)[:policy.max_swaps]
    chosen = {e[4]:(e[5],e[6]) for e in selected}
    revised = geometry
    from dataclasses import replace
    for m,e in enumerate(evidence):
        if e.status=="eligible":
            if m in chosen:
                revised = revised.replace(m,*chosen[m])
                evidence[m]=replace(e,status="selected")
            else:
                evidence[m]=replace(e,status="budget_rejected")
    return MorphProposal(geometry,revised,chemistry,tuple(evidence),policy,digest.hexdigest())



@dataclass(frozen=True)
class RolePairEvidence:
    owner_id: str
    source_ticks: tuple[int, ...]
    batch: h.PairBatch


@dataclass(frozen=True)
class RoleTransportTicket:
    owner_id: str
    latest_source_tick: int
    evidence_sha256: str
    law: h.QualifiedTransport


def qualify_role_transport(fit,held,*,min_pairs=2):
    """Reuse HMT-1's exact address law, bound to an owner and source clock."""
    if (not isinstance(fit,RolePairEvidence) or not isinstance(held,RolePairEvidence)
            or not isinstance(fit.owner_id,str) or not fit.owner_id
            or fit.owner_id!=held.owner_id):
        raise ValueError("role fit/held require one explicit source owner")
    import json
    digest=hashlib.sha256()
    chronology=[]
    for panel in (fit,held):
        ids,before,after,mask=h._pairs(panel.batch)
        ticks=tuple(_int(t,"role observation tick") for t in panel.source_ticks)
        if len(ticks)!=len(ids):
            raise ValueError("role source clock length mismatch")
        chronology.extend(ticks)
        digest.update(json.dumps([panel.owner_id,ids,ticks],separators=(",",":"),ensure_ascii=False).encode())
        for arr in (before,after,mask):
            digest.update(arr.tobytes())
    law=h.calibrate_transport(fit.batch,held.batch,min_pairs=min_pairs,min_overlap=K)
    return RoleTransportTicket(fit.owner_id,max(chronology,default=0),digest.hexdigest(),law)


MISSING, SILENT, ACTIVE = 0, 1, 2


@dataclass(frozen=True)
class ResonanceEvent:
    """One observed source event on the next owner tick (not a token clock)."""
    source_id: str
    tick: int
    time_ms: float
    status: np.ndarray
    bins: np.ndarray
    owner_id: str


@dataclass(frozen=True)
class TraceTerm:
    source_id: str
    source_tick: int
    bins: np.ndarray
    weights: tuple[float, ...]
    shifts: tuple[int, ...]


@dataclass(frozen=True)
class ResonanceState:
    geometry: HarmonicGeometry
    zone_ids: tuple[int, ...]
    tick: int
    time_ms: float
    coordinates: np.ndarray
    terms: tuple[TraceTerm, ...]
    tail_mass: tuple[float, ...]
    pair_error_bound: np.ndarray
    capacity: int
    last_source_id: str | None
    owner_id: str
    last_morph_tick: int | None


@dataclass(frozen=True)
class ResonanceStepReceipt:
    tick: int
    elapsed_ms: float
    status: tuple[int, ...]
    alignment: tuple[float | None, ...]
    availability: tuple[float, ...]
    decay: tuple[float, ...]
    injection: tuple[float, ...]
    transport: tuple[int, ...]
    requested_transport: tuple[int, ...]
    transport_status: tuple[str, ...]
    omitted_mass: tuple[float, ...]
    evicted: tuple[str, ...]
    owner_id: str
    source_id: str


def initial_resonance(geometry,chemistry,*,capacity=32):
    if not isinstance(geometry,HarmonicGeometry) or not isinstance(chemistry,ResonanceChemistry):
        raise ValueError("initial state requires geometry and mapped chemistry")
    capacity = _int(capacity,"journal capacity",1)
    return ResonanceState(geometry,chemistry.zone_ids,chemistry.tick,chemistry.time_ms,
                          _ro(np.zeros((M,W))),(),(0.,)*M,_ro(np.zeros((M,PLANES))),
                          capacity,None,chemistry.owner_id,None)


def _same_clock(state,chemistry):
    if (not isinstance(state,ResonanceState) or not isinstance(chemistry,ResonanceChemistry)
            or state.tick!=chemistry.tick or state.time_ms!=chemistry.time_ms
            or state.zone_ids!=chemistry.zone_ids or state.owner_id!=chemistry.owner_id):
        raise ValueError("chemistry must belong to the immediately preceding source clock and mapping")


def _event(state,event):
    if (not isinstance(event,ResonanceEvent) or not isinstance(event.source_id,str)
            or not event.source_id or event.owner_id!=state.owner_id):
        raise ValueError("explicit event ID and matching source owner are required")
    tick = _int(event.tick,"event tick")
    time = _real(event.time_ms,"event time")
    if tick!=state.tick+1 or time<=state.time_ms:
        raise ValueError("event must advance exactly one physical owner tick and positive time")
    if event.source_id==state.last_source_id or any(t.source_id==event.source_id for t in state.terms):
        raise ValueError("source event already retained")
    status = np.asarray(event.status)
    bins = np.asarray(event.bins)
    if (status.shape!=(M,) or status.dtype.kind not in "iu" or np.any((status<MISSING)|(status>ACTIVE))
            or bins.shape!=(M,K) or bins.dtype.kind not in "iu"):
        raise ValueError("invalid event status or source addresses")
    active = status==ACTIVE
    canonical = h._canonical_bins(np.where(active[:,None],bins,np.arange(K)))
    return tick,time,status,active,canonical


def _transport(state,law,modules,active):
    selected = tuple(_int(m,"transport module") for m in modules)
    if len(set(selected))!=len(selected) or any(m>=M for m in selected):
        raise ValueError("invalid transport module set")
    shifts = np.zeros(M,dtype=np.int64)
    if not selected:
        if law is not None:
            raise ValueError("role law supplied without selected modules")
        return shifts
    # HMT-1's role law is calibrated in sparse addresses, independent of
    # the Fourier frequencies. Only an exact 5/5 qualified law crosses here.
    if (not isinstance(law,RoleTransportTicket) or law.owner_id!=state.owner_id
            or _int(law.latest_source_tick,"role evidence tick")>state.tick):
        raise ValueError("transport requires prior, owner-matched role evidence")
    law=law.law
    if (not isinstance(law,h.QualifiedTransport) or law.geometry!=h.GEOMETRY_ID
            or law.min_overlap!=K or len(law.modules)!=M):
        raise ValueError("transport requires an exact source-qualified HMT-1 role")
    for m in selected:
        e=law.modules[m]
        if not active[m] or e.status!="qualified" or e.shift is None:
            raise ValueError("transport requires an active observed event and qualified role")
        shift = _int(e.shift,"role shift")
        if shift>=N:
            raise ValueError("role shift outside canonical ring")
        shifts[m]=shift
    return shifts


def _up_product(a,b):
    # Outward rounding for positive omitted mass; exact zero stays zero.
    return np.where((a>0)&(b>0),np.nextafter(a*b,np.inf),0.)


def _up_add(a,b):
    return np.where(b>0,np.nextafter(a+b,np.inf),a)


def advance_resonance(state,event,chemistry,*,law=None,modules=()):
    """Advance the matrix-free harmonic field using pre-event physiology.

    ATP/ADO control availability; ACh/NE/DA tune injection, HT suppresses
    injection and prolongs retention. A qualified discrete rotation is only
    delivered while awake and local availability * saturated NE >= .05. Their amplitudes and time constants
    are *model hypotheses*, not measured biological calibration. f_mod is
    reserved for structural adaptation, not confused with inference.

    Source terms preserve actual executed scalar gains and shifts. A later
    chart migration reconstructs those same executed dynamics, not a
    counterfactual trajectory in which different gains would be chosen.
    """
    _same_clock(state,chemistry)
    tick,time,status,active,bins = _event(state,event)
    modules = tuple(modules)
    requested = _transport(state,law,modules,active)
    available = chemistry.availability
    ach,ne,da,ht = (_sat(getattr(chemistry,n)) for n in ("ach","ne","da","ht"))
    shifts = requested.copy()
    transport_status = ["not_requested"]*M
    for m in modules:
        if not chemistry.awake or available[m]*ne<TRANSPORT_DRIVE_MIN:
            shifts[m]=0
            transport_status[m]="chemistry_closed"
        elif not shifts[m]:
            transport_status[m]="identity_role"
        else:
            transport_status[m]="applied"
    transported = state.geometry.rotate(state.coordinates,shifts)
    source = state.geometry.encode(bins)
    source[~active]=0.
    elapsed = time-state.time_ms
    # Shorter life under energy shortage; serotonin extends the local
    # time constant. Duration is actual elapsed owner ms, not presentations.
    tau = (20.+60.*ht)*(.25+.75*available)
    decay = np.exp(-elapsed/tau)
    base = available*(.1+.9*ach)*(.1+.9*ne)*(.5+.5*da)*(1.-.5*ht)
    if not chemistry.awake:
        base *= 0.
    injection = np.zeros(M,dtype=np.float64)
    alignment = []
    for m in range(M):
        similarity = None
        if active[m]:
            denom = np.linalg.norm(transported[m])*np.linalg.norm(source[m])
            if denom>TOL:
                similarity=float(np.clip(np.dot(transported[m],source[m])/denom,-1.,1.))
            # No measurable angular alignment is explicitly labelled None.
            surprise=.5 if similarity is None else .5*(1.-similarity)
            injection[m]=base[m]*(.4+.6*surprise)
        elif status[m]==SILENT:
            # Measured silence suppresses an old trace, rather than faking
            # an all-zero source observation for missing evidence.
            injection[m]=.5*base[m]
        alignment.append(similarity)
    attenuation=(1.-injection)*decay
    out=transported*attenuation[:,None]+source*injection[:,None]
    error=_up_product(np.asarray(state.pair_error_bound),attenuation[:,None])
    tail=_up_product(np.asarray(state.tail_mass),attenuation)
    terms=[]
    for term in state.terms:
        weights=np.asarray(term.weights)*attenuation
        if np.any(weights>0.):
            terms.append(TraceTerm(term.source_id,term.source_tick,term.bins,tuple(map(float,weights)),
                                   tuple(map(int,(np.asarray(term.shifts)+shifts)%N))))
    weights=injection*active
    if np.any(weights>0.):
        terms.append(TraceTerm(event.source_id,tick,_ro(bins),tuple(map(float,weights)),(0,)*M))
    evicted=[]
    if len(terms)>state.capacity:
        for term in terms[:-state.capacity]:
            tail=_up_add(tail,np.asarray(term.weights))
            evicted.append(term.source_id)
        terms=terms[-state.capacity:]
    if not np.isfinite(out).all() or not np.isfinite(tail).all():
        raise ValueError("nonfinite resonance state")
    result=ResonanceState(state.geometry,state.zone_ids,tick,time,_ro(out),tuple(terms),tuple(map(float,tail)),
                          _ro(error),state.capacity,event.source_id,state.owner_id,state.last_morph_tick)
    receipt=ResonanceStepReceipt(tick,elapsed,tuple(map(int,status)),tuple(alignment),tuple(map(float,available)),
                                 tuple(map(float,decay)),tuple(map(float,injection)),tuple(map(int,shifts)),
                                 tuple(map(int,requested)),tuple(transport_status),result.tail_mass,tuple(evicted),state.owner_id,event.source_id)
    return result,receipt


@dataclass(frozen=True)
class PlaneMigration:
    module: int
    plane: int
    old_frequency: int
    new_frequency: int
    omitted_l2_bound: float
    retained_terms: int


@dataclass(frozen=True)
class MigrationReceipt:
    source_geometry: str
    destination_geometry: str
    tick: int
    changes: tuple[PlaneMigration, ...]
    owner_id: str
    evidence_sha256: str


class MigrationRefused(ValueError):
    def __init__(self,module,bound,budget):
        self.module=module
        self.bound=bound
        self.budget=budget
        super().__init__(f"journal tail for module {module}: analytic L2 bound {bound:.6g} > {budget:.6g}")


def _proposal_changes(proposal):
    if not isinstance(proposal,MorphProposal) or len(proposal.evidence)!=M:
        raise ValueError("expected complete morph proposal")
    changes=[]
    for m,(old,new,e) in enumerate(zip(proposal.source.frequencies,proposal.candidate.frequencies,proposal.evidence)):
        diff=[p for p in range(PLANES) if old[p]!=new[p]]
        if e.module!=m or len(diff)!=(1 if e.status=="selected" else 0):
            raise ValueError("proposal does not match local selected swaps")
        if diff:
            p=diff[0]
            if p==0 or (e.plane,e.old_frequency,e.new_frequency)!=(p,old[p],new[p]):
                raise ValueError("proposal changed a protected anchor or mismatched frequency")
            changes.append((m,p,old[p],new[p]))
    if len(changes)>proposal.policy.max_swaps:
        raise ValueError("proposal exceeds budget")
    return changes


def commit_morphogenesis(state,proposal,*,max_omitted_error=0.):
    """Atomically reconstruct changed planes from the retained sparse ledger.

    With no forgotten tail, reconstruction is exact up to floating rounding.
    Otherwise the omitted-pair L2 bound is K*sqrt(2/N)*omitted_mass. The bound
    is analytical, conditioned on the executed gains and transports; it
    does not bound altered future decisions, semantic loss, or FP drift.
    Default zero accepts only a complete contributing history. One accepted
    structural transaction per physical owner tick prevents budget reuse.
    No in-place writes or cross-geometry reuse of old phase components.
    """
    changes=_proposal_changes(proposal)
    _same_clock(state,proposal.chemistry)
    if state.geometry!=proposal.source:
        raise ValueError("proposal source geometry is stale")
    budget=_real(max_omitted_error,"migration error budget")
    if changes and state.last_morph_tick==state.tick:
        raise ValueError("one structural transaction per physical owner tick")
    receipts=[]
    for m,p,old,new in changes:
        bound=float(_up_product(np.asarray(state.tail_mass[m]),np.asarray(PAIR_NORM_BOUND)))
        if bound>budget:
            raise MigrationRefused(m,bound,budget)
        receipts.append(PlaneMigration(m,p,old,new,bound,len(state.terms)))
    # Admission of every changed block precedes any state materialization.
    if not receipts:
        return state,MigrationReceipt(state.geometry.identity,state.geometry.identity,state.tick,(),
                                      state.owner_id,proposal.evidence_sha256)
    out=state.coordinates.copy()
    error=state.pair_error_bound.copy()
    for rec in receipts:
        m,p,f=rec.module,rec.plane,rec.new_frequency
        pair=np.zeros(2,dtype=np.float64)
        basis=_basis((f,))
        for term in state.terms:
            weight=term.weights[m]
            if weight:
                shifted=np.sort((term.bins[m].astype(np.int64)+term.shifts[m])%N)
                pair+=weight*basis[shifted,0].sum(axis=0)
        out[m,2*p:2*p+2]=pair
        error[m,p]=rec.omitted_l2_bound
    result=ResonanceState(proposal.candidate,state.zone_ids,state.tick,state.time_ms,_ro(out),state.terms,
                          state.tail_mass,_ro(error),state.capacity,state.last_source_id,state.owner_id,state.tick)
    return result,MigrationReceipt(state.geometry.identity,result.geometry.identity,state.tick,tuple(receipts),
                                   state.owner_id,proposal.evidence_sha256)
