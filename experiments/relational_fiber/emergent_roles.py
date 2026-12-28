"""RFC-02: predictive role geometry from unlabeled directed activity.

Past-window inference, future-window self-supervision only during fitting.
Immutable role-bank snapshots; local novelty births require independent events.
No lexical role names, entity IDs, or participant row positions enter the model.
"""
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Iterable
import numpy as np

from connectome import Event, RelationalFiberConnectome


def _frozen(x):
    a = np.ascontiguousarray(x, dtype=np.float64)
    return np.frombuffer(a.tobytes(), dtype=np.float64).reshape(a.shape)


def _matrix(x, width=None):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or not a.shape[0] or not a.shape[1] or not np.isfinite(a).all():
        raise ValueError("finite nonempty feature matrix required")
    if width is not None and a.shape[1] != width:
        raise ValueError("feature width mismatch")
    return a


def _unit(a):
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    return np.divide(a, np.maximum(norms, 1e-12))


def _dist(a, b):
    # Unit vectors: chord distance. Clip roundoff without changing polarity.
    return np.sqrt(np.maximum(0., 2. - 2. * np.clip(a @ b.T, -1., 1.)))


@dataclass(frozen=True)
class Pulse:
    phase: int
    sender: str
    receiver: str
    strength: float


@dataclass(frozen=True)
class ActivityWindow:
    participants: tuple[str, ...]
    phases: int
    pulses: tuple[Pulse, ...]
    local_state: np.ndarray

    def features(self):
        """Sparse directed flux per local phase, plus unlabeled state channels.

        Aggregation is equivariant under any participant ordering. No role, anchor
        ID, sender identity vector, or global event position is a feature.
        """
        n = len(self.participants)
        if (not n or len(set(self.participants)) != n or type(self.phases) is not int
                or self.phases <= 0):
            raise ValueError("unique participants and positive phase count required")
        idx = {p: i for i, p in enumerate(self.participants)}
        state = np.asarray(self.local_state,dtype=np.float64)
        if state.ndim!=2 or len(state)!=n or not np.isfinite(state).all():
            raise ValueError("state rows must follow participant ordering")
        flux = np.zeros((n, 2 * self.phases))
        for p in self.pulses:
            if (type(p.phase) is not int or not 0 <= p.phase < self.phases
                    or p.sender not in idx or p.receiver not in idx or p.sender == p.receiver
                    or not np.isfinite(p.strength) or p.strength < 0):
                raise ValueError("invalid directed pulse")
            flux[idx[p.sender], p.phase] += p.strength
            flux[idx[p.receiver], self.phases + p.phase] += p.strength
        # Square-root rate stabilizer; no role-specific engineered thresholds.
        return _matrix(np.column_stack((np.sqrt(flux), state)))


@dataclass(frozen=True)
class PredictiveGeometry:
    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: np.ndarray
    y_scale: np.ndarray
    predictor: np.ndarray
    basis: np.ndarray
    explained: float
    kind: str = "predictive"
    projection: np.ndarray = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        # Fuse W and U once. Inference is D_in × rank, not D_in × D_out
        # followed by D_out × rank. Full W is retained for research auditing.
        object.__setattr__(self,"projection",_frozen(self.predictor@self.basis))

    @property
    def rank(self):
        return self.basis.shape[1]

    @classmethod
    def learn(cls, past, future, *, ridge=.15, energy=.95, max_rank=16):
        """Reduced-rank ridge predictive operator; no role-count target.

        Estimate E[future | past] and keep axes of its predicted covariance.
        Holdout future states are never passed to project().
        """
        x, y = _matrix(past), _matrix(future)
        if (len(x) != len(y) or len(x) < 3 or not np.isfinite(energy) or not 0 < energy <= 1
                or not np.isfinite(ridge) or ridge <= 0 or type(max_rank) is not int or max_rank < 1):
            raise ValueError("invalid paired windows or fit configuration")
        xm, ym = x.mean(axis=0), y.mean(axis=0)
        xs, ys = np.maximum(x.std(axis=0), 1e-6), np.maximum(y.std(axis=0), 1e-6)
        a, b = (x-xm)/xs, (y-ym)/ys
        cov = a.T @ a / len(a)
        w = np.linalg.solve(cov + ridge*np.eye(a.shape[1]), a.T @ b / len(a))
        predicted = a @ w
        _, singular, vt = np.linalg.svd(predicted, full_matrices=False)
        power = singular**2
        if not np.isfinite(power).all() or power.sum() <= 1e-12:
            raise ValueError("no identifiable predictive signal")
        rank = min(max_rank, int(np.searchsorted(np.cumsum(power)/power.sum(), energy))+1)
        return cls(*map(_frozen, (xm, xs, ym, ys, w, vt[:rank].T)),
                   float(power[:rank].sum()/power.sum()))

    @classmethod
    def raw(cls, past):
        """Matched control: no future-based metric, just standardization."""
        x = _matrix(past)
        d = x.shape[1]
        return cls(*map(_frozen, (x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6),
                                  np.zeros(d), np.ones(d), np.eye(d), np.eye(d))),
                   1., "raw")

    @classmethod
    def pca(cls, past, rank):
        """Dimension-matched, nonpredictive control."""
        raw=cls.raw(past)
        a=(_matrix(past)-raw.x_mean)/raw.x_scale
        _,s,vt=np.linalg.svd(a,full_matrices=False)
        if not 1<=rank<=len(s):
            raise ValueError("invalid PCA rank")
        return cls(raw.x_mean,raw.x_scale,raw.y_mean,raw.y_scale,raw.predictor,
                   _frozen(vt[:rank].T),float(np.sum(s[:rank]**2)/max(1e-12,np.sum(s**2))),"pca")

    def project(self, past):
        x = _matrix(past, len(self.x_mean))
        z = ((x-self.x_mean)/self.x_scale) @ self.projection
        return _unit(z)

    def future_mse(self, past, future):
        x, y = _matrix(past, len(self.x_mean)), _matrix(future, len(self.y_mean))
        if len(x) != len(y):
            raise ValueError("unpaired windows")
        b = (y-self.y_mean)/self.y_scale
        p = ((x-self.x_mean)/self.x_scale) @ self.projection @ self.basis.T
        return float(np.mean((b-p)**2)), float(np.mean(b**2))


@dataclass(frozen=True)
class Prototype:
    role_id: str
    center: np.ndarray
    radius: float
    independent_events: int


@dataclass(frozen=True)
class RolePrediction:
    role_id: str | None
    distance: float
    margin: float
    reason: str


@dataclass(frozen=True)
class RoleBank:
    geometry: PredictiveGeometry
    prototypes: tuple[Prototype, ...]
    max_roles: int
    birth_radius: float
    min_events: int
    margin: float
    lineage: str
    calibration_gain: float | None
    seen_events: frozenset[str]
    version: int = 0

    @property
    def role_ids(self):
        return tuple(p.role_id for p in self.prototypes)

    def digest(self):
        h = sha256()
        h.update(repr((self.max_roles,self.birth_radius,self.min_events,self.margin,self.version,self.lineage,self.calibration_gain)).encode())
        h.update(repr(sorted(self.seen_events)).encode())
        for a in (self.geometry.x_mean,self.geometry.x_scale,self.geometry.y_mean,self.geometry.y_scale,
                  self.geometry.predictor,self.geometry.basis):
            h.update(repr(a.shape).encode()); h.update(a.tobytes())
        for p in self.prototypes:
            h.update(repr((p.role_id,p.radius,p.independent_events)).encode())
            h.update(p.center.tobytes())
        return h.hexdigest()

    @staticmethod
    def _groups(z, events, birth_radius, min_events, max_slots, seed):
        """Bounded competitive plasticity: a nearby prototype moves locally;
        unseen patterns form probationary candidates, not immediately roles.
        A replay counts independent events; low-support slots are discarded.
        """
        if max_slots <= 0 or not len(z):
            return []
        rng = np.random.default_rng(seed)
        sums, counts, centers = [], [], []
        for i in rng.permutation(len(z)):
            if np.linalg.norm(z[i]) < .99:
                continue
            d = _dist(z[i:i+1], np.asarray(centers))[0] if centers else np.empty(0)
            j = int(np.argmin(d)) if len(d) else -1
            if j < 0 or d[j] > birth_radius:
                if len(centers) >= max_slots:
                    continue
                sums.append(z[i].copy()); counts.append(1); centers.append(z[i].copy())
            else:
                sums[j] += z[i]; counts[j] += 1
                centers[j] = _unit(sums[j][None,:])[0]
        if not centers:
            return []
        # Merge nearby prototypes without inventing identities. Training replay
        # recomputes support after merges; candidate discovery is not final proof.
        while len(centers)>1:
            d = _dist(np.asarray(centers),np.asarray(centers))
            d[np.tril_indices(len(centers))] = np.inf
            i,j = np.unravel_index(np.argmin(d),d.shape)
            if d[i,j] >= birth_radius*.70:
                break
            sums[i] += sums[j]; counts[i] += counts[j]
            centers[i] = _unit(sums[i][None,:])[0]
            del sums[j]; del counts[j]; del centers[j]
        d = _dist(z,np.asarray(centers))
        nearest = np.argmin(d,axis=1)
        valid = np.linalg.norm(z,axis=1)>.99
        out = []
        for j,c in enumerate(centers):
            mask = valid & (nearest==j) & (d[:,j] <= birth_radius)
            n = len(set(events[mask]))
            if n >= min_events:
                # One vote per independent event in consolidation; duplicated
                # participant rows must not dominate the promoted center.
                per_event=[z[mask & (events==e)].mean(axis=0) for e in sorted(set(events[mask]))]
                center = _unit(np.asarray(per_event).mean(axis=0,keepdims=True))[0]
                out.append((center,n))
        return out

    @classmethod
    def fit(cls, geometry, past, events, calibration, calibration_events, *,
            calibration_future=None, min_predictive_gain=.02, max_roles=12,
            birth_radius=.62, min_events=12, margin=.08, seed=3):
        if (type(max_roles) is not int or max_roles<1 or type(min_events) is not int or min_events<2
                or not 0<birth_radius<2 or not 0<=margin<2 or not 0<=min_predictive_gain<1):
            raise ValueError("invalid role budget or gate")
        z = geometry.project(past)
        cal = geometry.project(calibration)
        events = np.asarray(list(events),dtype=str)
        ce = np.asarray(list(calibration_events),dtype=str)
        if (events.shape!=(len(z),) or np.any(events=="") or ce.shape!=(len(cal),)
                or np.any(ce=="") or set(events)&set(ce)):
            raise ValueError("disjoint training and calibration event IDs required")
        gain=None
        if geometry.kind=="predictive":
            if calibration_future is None:
                raise ValueError("independent future calibration required")
            mse,null=geometry.future_mse(calibration,calibration_future)
            gain=1-mse/max(null,1e-12)
            if null<=1e-12 or not np.isfinite(gain) or gain<min_predictive_gain:
                raise ValueError("predictive gain gate failed")
        groups = cls._groups(z,events,birth_radius,min_events,max_roles,seed)
        if not groups:
            raise ValueError("no supported role; abstain from model promotion")
        # Namespace distinguishes independent fits. Append-only extensions keep
        # this initial lineage, not the changing snapshot digest.
        h=sha256()
        for a in (geometry.x_mean,geometry.x_scale,geometry.predictor,geometry.basis,
                  *[c for c,_ in groups]):
            h.update(repr(a.shape).encode());h.update(a.tobytes())
        lineage=h.hexdigest()[:24]
        p = cls._calibrate(groups,cal,ce,birth_radius,lineage,min_events)
        if not p:
            raise ValueError("no independently calibrated role")
        return cls(geometry,p,max_roles,birth_radius,min_events,margin,lineage,gain,
                   frozenset(events)|frozenset(ce))

    @staticmethod
    def _calibrate(groups, cal, events, cap, lineage, min_events):
        centers = np.asarray([c for c,_ in groups])
        d = _dist(cal,centers)
        nearest = np.argmin(d,axis=1)
        out=[]
        for j,(c,n) in enumerate(groups):
            mask=(nearest==j)&(d[:,j]<=cap)&(np.linalg.norm(cal,axis=1)>.99)
            samples=d[mask,j]
            if len(set(events[mask]))<max(3,min_events//3):
                continue
            # Calibration uses no labels; bounded empirical gate (not a probability).
            radius=float(np.clip(np.quantile(samples,.98)*1.15,.12,cap))
            out.append(Prototype(f"rf2:{lineage}:{len(out):03d}",_frozen(c),radius,n))
        return tuple(out)

    def predict(self, past):
        z = self.geometry.project(past)
        d = _dist(z,np.asarray([p.center for p in self.prototypes]))
        order = np.argsort(d,axis=1,kind="stable")
        out=[]
        for i,row in enumerate(order):
            j = row[0]; p = self.prototypes[j]
            margin = float(d[i,row[1]]-d[i,j]) if len(row)>1 else 2.
            distance = float(d[i,j])
            if np.linalg.norm(z[i])<.99:
                reason="no_direction"
            elif distance>p.radius:
                reason="out_of_support"
            elif margin<self.margin:
                reason="ambiguous"
            else:
                out.append(RolePrediction(p.role_id,distance,margin,"geometric_candidate")); continue
            out.append(RolePrediction(None,distance,margin,reason))
        return tuple(out)

    def extend(self, past, events, *, seed=5):
        """Promote coherent out-of-support activity only. Freeze all prior
        prototypes and the metric. One-off novelty or ambiguity cannot allocate
        a role; IDs are append-only and bounded. New snapshot, no old mutation.
        """
        z = self.geometry.project(past)
        events=np.asarray(list(events),dtype=str)
        if events.shape!=(len(z),) or np.any(events==""):
            raise ValueError("one independent event ID per row")
        if len(self.prototypes)>=self.max_roles:
            return self
        old=np.asarray([p.center for p in self.prototypes])
        distances=_dist(z,old)
        min_sep = self.birth_radius
        # Margin failures near known roles are not novel. Require substantial
        # separation from all established prototypes.
        fresh_events=np.asarray([e not in self.seen_events for e in events])
        mask=fresh_events & (distances.min(axis=1)>min_sep) & (np.linalg.norm(z,axis=1)>.99)
        # Event-level proposal/confirmation split. Repeated participants from
        # the same event cannot appear on both sides of the birth decision.
        unique=np.asarray(sorted(set(events[mask])))
        if len(unique)<self.min_events+max(3,self.min_events//2):
            return self
        rng=np.random.default_rng(seed)
        unique=unique[rng.permutation(len(unique))]
        n_confirm=max(max(3,self.min_events//2),len(unique)//3)
        propose=mask & np.isin(events,unique[n_confirm:])
        confirm=mask & np.isin(events,unique[:n_confirm])
        groups=self._groups(z[propose],events[propose],self.birth_radius,self.min_events,
                            self.max_roles-len(self.prototypes),seed)
        groups=[(c,n) for c,n in groups if _dist(c[None,:],old).min()>min_sep]
        if not groups:
            return self
        d=_dist(z[confirm],np.asarray([c for c,_ in groups]))
        nearest=np.argmin(d,axis=1)
        fresh=[]
        for j,(c,n) in enumerate(groups):
            supporters=(nearest==j)&(d[:,j]<=self.birth_radius)
            n_confirmed=len(set(events[confirm][supporters]))
            if n_confirmed<max(3,self.min_events//2):
                continue
            radius=float(np.clip(np.quantile(d[supporters,j],.98)*1.15,.12,self.birth_radius))
            fresh.append(Prototype(f"rf2:{self.lineage}:{len(self.prototypes)+len(fresh):03d}",
                                   _frozen(c),radius,n))
        if not fresh:
            return self
        return RoleBank(self.geometry,self.prototypes+tuple(fresh),self.max_roles,
                        self.birth_radius,self.min_events,self.margin,self.lineage,self.calibration_gain,
                        self.seen_events|frozenset(events[mask]),self.version+1)


def candidate_event(bank: RoleBank, event_id: str, context: str, source: str,
                    prefix: ActivityWindow, *, polarity=1, conditions=()):
    """RFC-01 interoperability: preserve scope and mark entire proposed
    event as a hypothesis. Partial/ambiguous inference returns no receipt.
    Snapshot digest namespaces inferred event IDs; never overrides assertions.
    """
    # No directed observation for a participant => no complete event proposal.
    # This is deliberately conservative, not a claim that silent roles do not exist.
    active={e for p in prefix.pulses if p.strength>0 for e in (p.sender,p.receiver)}
    features=prefix.features()
    if not set(prefix.participants)<=active:
        return None
    inferred=bank.predict(features)
    if any(p.role_id is None for p in inferred):
        return None
    # Length delimiters avoid concatenation ambiguity; retain full model digest.
    key=sha256(repr((event_id,context,source,bank.digest())).encode()).hexdigest()
    return Event(f"rfc02:{key}",context,
                 tuple(sorted((p.role_id,e) for p,e in zip(inferred,prefix.participants))),
                 source,polarity,"geometric_candidate",tuple(sorted(set(conditions))))


def role_index(bank: RoleBank, anchors):
    """Build fresh RFC-01 snapshot; known role IDs stay stable across births."""
    return RelationalFiberConnectome(anchors,bank.role_ids)


def virtual_fiber_kernel(bank: RoleBank, index: RelationalFiberConnectome,
                         left: tuple[str,str], right: tuple[str,str]):
    """Learned continuous role affinity × fixed anchor affinity.
    Equivalent to a tensor product without materializing D×rank coordinates.
    In contrast to RFC-01's exact role kernel, different roles can be close.
    This kernel is for ranking only: it must never merge IDs or assert facts.
    """
    if set(index.roles)!=set(bank.role_ids):
        raise ValueError("index and role bank snapshot mismatch")
    centers={p.role_id:p.center for p in bank.prototypes}
    r,i=left; s,j=right
    role=float(np.clip(centers[r]@centers[s],-1,1))
    identity=float(np.clip(index.anchor(i)@index.anchor(j),-1,1))
    return role*identity
