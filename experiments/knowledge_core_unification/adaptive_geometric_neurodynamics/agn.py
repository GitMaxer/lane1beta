"""Seven-lane Adaptive Geometric Neuroencoding (AGN), detached opt-in operator.

This path never changes VSA addresses, HKB, SLL, phase state, MESH or Flat.
The canonical fields are the input, not a mutable learned page. Spatial type
is explicit in seven separate 64D rows: O, R, C, OR, OC, RC, ORC. Full HMT64
and compact independent complete-plane fields are accepted. Role transforms
and phase-key binding are reversible when their known factors are available.
The pair/triple keys are NOT an invertible full tensor of both unknown factors.

GOA is a causal, plane-local orientation of the emitted representation using
only previously observed circular covariance. It neither moves physical
synapses nor changes source knowledge. ``encode`` is read-only. ``observe`` is
an explicit one-receipt update after an observation, with bounded rotation.
The sparse event codec is a signed quantized contact-current/latency *proposal*;
its one amplitude event is not claimed to be one native physiological spike.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from operator import index
from typing import ClassVar

import numpy as np

LANES = ("object", "relation", "context", "object-relation", "object-context",
         "relation-context", "object-relation-context")
DEPS = ((0,), (1,), (2,), (0,1), (0,2), (1,2), (0,1,2))
WIDTH = 64
PLANES = 32
# Matches the existing detached C geometry complete-plane schedule. Compact
# fields from other sources remain valid local coordinates, not SDR evidence.
PLANE_ORDER = np.array([4*m+(m+layer)%4 for layer in range(4) for m in range(8)], dtype=np.intp)
PLANE_ORDER.setflags(write=False)


def _index(x, label):
    if isinstance(x,(bool,np.bool_)):
        raise ValueError(f"{label} must be an integer")
    try:
        return index(x)
    except TypeError as e:
        raise ValueError(f"{label} must be an integer") from e


def _readonly(a,dtype=None):
    a=np.ascontiguousarray(a,dtype=dtype)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)


def _finite(x,shape=None,dtype=np.float32):
    a=np.asarray(x)
    if a.dtype.kind not in "fiu" or (shape is not None and a.shape!=shape):
        raise ValueError("bad geometry shape or dtype")
    a=a.astype(dtype,copy=False)
    if not np.all(np.isfinite(a)):
        raise ValueError("nonfinite geometry")
    return a


def _selected(value,n):
    if value is None:
        return np.ones(n,dtype=bool)
    value=tuple(value)
    if len(value)==n and all(isinstance(v,(bool,np.bool_)) for v in value):
        return np.asarray(value,dtype=bool)
    ids=tuple(_index(v,"selection") for v in value)
    if len(set(ids))!=len(ids) or any(v<0 or v>=n for v in ids):
        raise ValueError("invalid selection")
    out=np.zeros(n,dtype=bool)
    out[list(ids)]=True
    return out


def _phases(theta):
    return np.exp(1j*np.asarray(theta,dtype=np.float64)).astype(np.complex64)


def _complex(x):
    return (x[...,::2]+1j*x[...,1::2]).astype(np.complex64,copy=False)


def _real(z):
    out=np.empty(z.shape[:-1]+(2*z.shape[-1],),dtype=np.float32)
    out[...,::2]=z.real
    out[...,1::2]=z.imag
    if not np.all(np.isfinite(out)):
        raise ValueError("overflowed role geometry")
    return out


def _positions(width):
    return np.arange(PLANES,dtype=np.intp) if width==64 else PLANE_ORDER[:width//2]


def _field(x,width=None):
    a=np.asarray(x)
    if a.shape==(8,8):
        a=a.reshape(WIDTH)
    if a.ndim!=1 or not 2<=len(a)<=WIDTH or len(a)%2 or (width is not None and len(a)!=width):
        raise ValueError("each source role needs even width 2..64 (or native 8x8)")
    return _finite(a)


def _gain_vector(gains):
    g=np.ones(7,dtype=np.float32) if gains is None else _finite(gains,(7,))
    if np.any(g<0) or np.any(g>1):
        raise ValueError("branch gain must be in [0,1]")
    return g


@dataclass(frozen=True,eq=False)
class GeometryFrame:
    """Independent branch coordinates and activation, plus inverse receipt."""
    values: np.ndarray                         # [7,64] before gain
    active: tuple[bool,...]
    gains: tuple[float,...]
    widths: tuple[int,...]
    epoch: int
    orientation: np.ndarray                    # [7,32] actual delta at emission
    computed_bindings: int                     # phase-key products executed
    _owner: object = field(repr=False,compare=False)
    lane_names: ClassVar[tuple[str,...]]=LANES

    @property
    def current(self):
        return self.values*np.asarray(self.gains,dtype=np.float32)[:,None]

    @property
    def active_mask(self):
        return np.asarray(self.active,dtype=bool)


class AGNEncoder:
    """Fixed local role keys plus adaptive local orientation, no dense D² map.

    Direct role embedding is isometric: compact source planes are placed into
    distinct branch-local positions then keyed by permutations within 4-plane
    native module blocks and unit phasors. Ordered interaction lanes bind an
    anchor with independently keyed unit phases of known partners. Each key
    includes relative pair amplitude as a bounded phase offset, but exact
    partner amplitudes remain available only in the independent direct role.
    """
    def __init__(self,seed=0,orientation_rate=0.04,max_step=0.10,min_anisotropy=0.12):
        self.seed=_index(seed,"seed")
        if self.seed<0:
            raise ValueError("seed must be nonnegative")
        self.orientation_rate=float(orientation_rate)
        self.max_step=float(max_step)
        self.min_anisotropy=float(min_anisotropy)
        if not (math.isfinite(self.orientation_rate) and 0<=self.orientation_rate<=1 and
                math.isfinite(self.max_step) and 0<=self.max_step<=math.pi/2 and
                math.isfinite(self.min_anisotropy) and 0<=self.min_anisotropy<=1):
            raise ValueError("invalid orientation controls")
        rng=np.random.default_rng(self.seed)
        self._perm=_readonly(np.stack([np.concatenate([4*m+rng.permutation(4) for m in range(8)]) for _ in range(3)]),np.uint8)
        self._base=_readonly(_phases(rng.uniform(-np.pi,np.pi,(3,PLANES))))
        self._delta=np.zeros((7,PLANES),dtype=np.float64)
        self._moment=np.zeros((7,PLANES),dtype=np.complex128)
        self._energy=np.zeros((7,PLANES),dtype=np.float64)
        self._owner=object()
        self._epoch=0

    @property
    def epoch(self):
        return self._epoch

    @property
    def orientation(self):
        return _readonly(self._delta,np.float32)

    @property
    def parameter_nbytes(self):
        return self._perm.nbytes+self._base.nbytes

    @property
    def orientation_nbytes(self):
        return self._delta.nbytes+self._moment.nbytes+self._energy.nbytes

    def _anchor(self,field,role):
        z=np.zeros(PLANES,dtype=np.complex64)
        z[_positions(len(field))]=_complex(field)
        return z[self._perm[role]]*self._base[role]

    def _unanchor(self,z,role,width):
        out=np.empty(PLANES,dtype=np.complex64)
        out[self._perm[role]]=z*self._base[role].conj()
        return _real(out[_positions(width)])

    def _key(self,x,role,lane):
        # Full branch-width key from a compact independent role, without a
        # tensor product or learned per-token table. Distinct lane/role maps
        # retain order sensitivity. Zero individual planes carry fixed unit
        # phase; a completely absent role suppresses dependent lanes.
        z=_complex(x).astype(np.complex128)
        mag=np.abs(z)
        unit=np.divide(z,mag,out=np.ones_like(z),where=mag>0)
        rms=float(np.sqrt(np.mean(mag*mag)))
        if rms>0:
            unit*=np.exp(0.25j*np.tanh(mag/rms))
        n=len(z)
        stride=2*role+3
        while math.gcd(stride,n)!=1:
            stride+=2
        pick=(np.arange(PLANES)*stride+7*role+3*lane)%n
        return unit[pick].astype(np.complex64)*self._base[role]

    def encode(self,fields,*,active_roles=None,active_lanes=None,gains=None):
        """Read-only map of three independent fields to 7 spatial branches.

        ``active_roles``/``active_lanes`` are explicit masks or index sets.
        Missing (zero) input fields, absent dependencies, zero gains and
        unselected lanes are silent. Only selected bindings are calculated.
        ``values`` are unweighted; ``current`` applies the separate gains.
        """
        if hasattr(fields,"fields"):
            fields=fields.fields
        if len(fields)!=3:
            raise ValueError("three independent fields required")
        fs=tuple(_field(f) for f in fields)
        role_mask=_selected(active_roles,3)
        role_mask &= np.array([np.any(f!=0) if role_mask[i] else False for i,f in enumerate(fs)])
        lane_mask=_selected(active_lanes,7)
        g=_gain_vector(gains)
        active=tuple(bool(lane_mask[i] and g[i]>0 and all(role_mask[j] for j in dep))
                     for i,dep in enumerate(DEPS))
        g=np.where(active,g,0.)
        theta=self.orientation
        out=np.zeros((7,WIDTH),dtype=np.float32)
        anchors={}
        bound=0
        for lane,dep in enumerate(DEPS):
            if not active[lane]:
                continue
            role=dep[0]
            if role not in anchors:
                anchors[role]=self._anchor(fs[role],role)
            z=anchors[role].copy()
            for factor in dep[1:]:
                z*=self._key(fs[factor],factor,lane)
                bound+=1
            z*=_phases(theta[lane])
            out[lane]=_real(z)
        return GeometryFrame(_readonly(out),active,tuple(float(x) for x in g),tuple(len(f) for f in fs),
                             self._epoch,theta,bound,self._owner)

    def _check_frame(self,frame):
        if not isinstance(frame,GeometryFrame) or frame._owner is not self._owner:
            raise ValueError("foreign geometry receipt")

    def decode_role(self,frame,role,*,values=None):
        """Invert active direct role at its original emission orientation."""
        role=_index(role,"role")
        if not 0<=role<3:
            raise ValueError("role out of range")
        return self.unbind(frame,role,(None,None,None),values=values)

    def unbind(self,frame,lane,known_fields,*,values=None):
        """Recover anchor with all other dependency fields supplied explicitly.

        ``values`` can be a reconstructed sparse *unweighted* frame; then
        loss is measured against the anchor, not erased by renormalization.
        Current orientation may have changed; the receipt's snapshot is used.
        """
        self._check_frame(frame)
        lane=_index(lane,"lane")
        if not 0<=lane<7 or not frame.active[lane]:
            raise ValueError("inactive or invalid lane")
        if len(known_fields)!=3:
            raise ValueError("three role slots required; unneeded slots may be None")
        rows=frame.values if values is None else _finite(values,(7,WIDTH))
        z=_complex(rows[lane])*_phases(frame.orientation[lane]).conj()
        dep=DEPS[lane]
        for factor in dep[1:]:
            x=_field(known_fields[factor],frame.widths[factor])
            z*=self._key(x,factor,lane).conj()
        return self._unanchor(z,dep[0],frame.widths[dep[0]])

    def observe(self,frame,*,chemistry=1.0,observed_lanes=None):
        """One causal local GOA update using a frame that was actually emitted.

        The axis statistic is E[z²] / E[|z|²] per Fourier plane, in its fixed
        role-key coordinates. With adequate anisotropy, rotate toward the
        dominant energy axis, limited by ``max_step * chemistry``. No labels,
        future token, oracle role, target decoder or cross-lane moment is used.
        Replaying a receipt after the epoch advances is rejected.
        """
        self._check_frame(frame)
        if frame.epoch!=self._epoch:
            raise ValueError("stale/already consumed geometry receipt")
        c=float(chemistry)
        if not math.isfinite(c) or not 0<=c<=1:
            raise ValueError("chemistry must be finite in [0,1]")
        obs=_selected(observed_lanes,7)&np.asarray(frame.active)
        eta=c*self.orientation_rate
        if eta>0 and np.any(obs):
            z=_complex(frame.values[obs]).astype(np.complex128)*_phases(frame.orientation[obs]).conj()
            self._moment[obs]=(1-eta)*self._moment[obs]+eta*z*z
            self._energy[obs]=(1-eta)*self._energy[obs]+eta*np.abs(z)**2
            anis=np.divide(np.abs(self._moment[obs]),self._energy[obs],
                           out=np.zeros_like(self._energy[obs]),where=self._energy[obs]>0)
            target=-0.5*np.angle(self._moment[obs])
            # Axes are modulo pi, choose a continuous minimal update.
            step=(target-self._delta[obs]+np.pi/2)%np.pi-np.pi/2
            step=np.where(anis>=self.min_anisotropy,step,0.)
            self._delta[obs]+=np.clip(step,-c*self.max_step,c*self.max_step)
        self._epoch+=1
        return int(np.count_nonzero(obs))


@dataclass(frozen=True,eq=False)
class EventPacket:
    """Sparse contact addresses and signed discrete amplitudes.

    A signed latency representation is also available. One encoded event is
    an information-bearing symbol, not automatically one native spike. If
    implemented as unit-amplitude rate pulses the pulse budget is different.
    """
    addresses: np.ndarray                      # uint16 flattened branch*64+slot
    levels: np.ndarray                         # int8 signed quantized amplitude
    scales: np.ndarray                         # seven float32 scales
    gains: np.ndarray                          # seven float32 activation gains
    active: tuple[bool,...]
    epoch: int
    quantization_levels: int

    @property
    def events(self):
        return len(self.addresses)

    @property
    def payload_nbytes(self):
        return self.addresses.nbytes+self.levels.nbytes+self.scales.nbytes

    @property
    def wire_nbytes(self):
        # Fixed-layout metadata: gain[7], active mask byte, epoch uint64,
        # quantization-level byte, event-count uint16. A transport protocol
        # would add framing; source vectors and inverse frame not included.
        return self.payload_nbytes+self.gains.nbytes+1+8+1+2

    @property
    def event_mask(self):
        """Rows with actual delivered events; subset of declared active rows."""
        mask=np.zeros(7,dtype=bool)
        mask[self.addresses//WIDTH]=True
        return mask

    @property
    def rate_pulses(self):
        return int(np.abs(self.levels.astype(np.int16)).sum())

    def reconstruct(self,*,weighted=False):
        out=np.zeros((7,WIDTH),dtype=np.float32)
        out.ravel()[self.addresses]=self.levels*self.scales[self.addresses//WIDTH]
        if weighted:
            out*=self.gains[:,None]
        return out

    def latency_events(self):
        """(address, polarity, delay-bin) in a quantization_levels-bin window."""
        polarity=np.sign(self.levels).astype(np.int8)
        delay=(self.quantization_levels-np.abs(self.levels.astype(np.int16))).astype(np.uint8)
        return self.addresses, _readonly(polarity), _readonly(delay)


class SparseEventCodec:
    """Fixed total coordinate budget; explicit branch floor and local scale.

    Global top-k is a strong energy oracle for coordinate erasure at the
    same budget. With a branch floor, select a minimal prefix per eligible
    branch then fill globally by weighted magnitude, preventing silent loss
    of a weak active branch. A zero gain or silent source costs no events.
    Stable index tie-break and sorted addresses make receipts deterministic.
    """
    def __init__(self,levels=15,min_per_lane=1):
        self.levels=_index(levels,"quantization levels")
        self.min_per_lane=_index(min_per_lane,"minimum per lane")
        if not 1<=self.levels<=127 or not 0<=self.min_per_lane<=WIDTH:
            raise ValueError("invalid event codec controls")

    def encode(self,frame,*,budget):
        if not isinstance(frame,GeometryFrame):
            raise ValueError("GeometryFrame required")
        return self.encode_values(frame.values,active=frame.active,gains=frame.gains,
                                  epoch=frame.epoch,budget=budget)

    def encode_values(self,values,*,budget,active=None,gains=None,epoch=0):
        x=_finite(values,(7,WIDTH))
        budget=_index(budget,"event budget")
        epoch=_index(epoch,"epoch")
        if not 0<=budget<=7*WIDTH or epoch<0:
            raise ValueError("budget or epoch outside supported range")
        g=_gain_vector(gains)
        mask=_selected(active,7)&(g>0)&np.any(x!=0,axis=1)
        g=np.where(mask,g,0.)
        score=np.abs(x.astype(np.float64))*g[:,None]
        score[~mask]=0
        nonzero=score>0
        required=int(sum(min(self.min_per_lane,int(n)) for n in nonzero.sum(axis=1)))
        if budget<required:
            raise ValueError("event budget below explicit active-branch floor; select fewer branches or lower floor")
        chosen=np.zeros((7,WIDTH),dtype=bool)
        for lane in np.flatnonzero(mask):
            k=min(self.min_per_lane,int(nonzero[lane].sum()))
            if k:
                ids=np.argsort(-score[lane],kind="stable")[:k]
                chosen[lane,ids]=True
        left=budget-int(chosen.sum())
        if left:
            rest=np.where(nonzero&~chosen,score,-np.inf).ravel()
            order=np.argsort(-rest,kind="stable")[:left]
            chosen.ravel()[order[np.isfinite(rest[order])]]=True
        scales=np.zeros(7,dtype=np.float32)
        a=np.flatnonzero(chosen.ravel())
        values_out=np.zeros(len(a),dtype=np.int8)
        min_scale=float(np.nextafter(np.float32(0.),np.float32(1.)))
        for lane in np.flatnonzero(chosen.any(axis=1)):
            sel=a//WIDTH==lane
            v=x.ravel()[a[sel]].astype(np.float64)
            if self.levels==1:
                scales[lane]=max(min_scale,float(np.mean(np.abs(v))))
                values_out[sel]=np.sign(v).astype(np.int8)
            else:
                scales[lane]=max(min_scale,float(np.max(np.abs(v))/self.levels))
                # Never claim an event with zero amplitude: quantized zeros
                # are omitted, so a packet has <= budget real contacts.
                q=np.clip(np.rint(v/float(scales[lane])),-self.levels,self.levels)
                values_out[sel]=q.astype(np.int8)
        nz=values_out!=0
        return EventPacket(_readonly(a[nz],np.uint16),_readonly(values_out[nz]),_readonly(scales),
                           _readonly(g,np.float32),tuple(bool(v) for v in mask),epoch,self.levels)
