"""VSA2 evidence-calibrated typing. Neither a memory writer nor a truth classifier.

64 named axes, independent triangular microzones, explicit unknown masks.
Fit from numerical observations; group-disjoint calibration; no target leakage
from missing annotations. All exported coordinates are candidates.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
from types import MappingProxyType
from collections import Counter
import json
import numpy as np

from ..schema import LABELS, INDEX

SCHEMA_SHA = sha256("\n".join(LABELS).encode()).hexdigest()
N = len(LABELS)
assert N == 64


def _simplex_tuple(w):
    x = np.asarray(w, dtype=float)
    if x.shape != (3,) or not np.isfinite(x).all() or (x < 0).any() or abs(x.sum()-1) > 1e-10:
        raise ValueError("expected finite negative/neutral/positive simplex")
    return tuple(float(t) for t in x / x.sum())


def simplex(x):
    """Euclidean projection onto a probability simplex, not an axis softmax."""
    x = np.asarray(x, dtype=float)
    u = np.sort(x, axis=-1)[..., ::-1]
    j = np.arange(1, 4)
    t = (np.cumsum(u, axis=-1) - 1) / j
    k = (u > t).sum(axis=-1, keepdims=True)-1
    z = np.maximum(x - np.take_along_axis(t, k, axis=-1), 0)
    return z / z.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class Annotation:
    """None occupancy means explicitly reviewed and withheld; omission is unsurveyed."""
    occupancy: tuple | None
    level: int | None = None

    def __post_init__(self):
        if self.occupancy is not None:
            object.__setattr__(self, "occupancy", _simplex_tuple(self.occupancy))
        if self.level is not None and (self.occupancy is None or type(self.level) is not int or not 0 <= self.level < 64):
            raise ValueError("a level is a separately annotated ordinal 0..63")


def _vec(x):
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (64,) or not np.isfinite(x).all() or np.max(np.abs(x)) > 1e6:
        raise ValueError("each observed view must be finite 64D (bounded)")
    return tuple(map(float, x))


@dataclass(frozen=True)
class Example:
    identity: str
    group: str
    views: dict
    annotations: dict

    def __post_init__(self):
        if not all(type(v) is str and v.strip() for v in (self.identity, self.group)):
            raise ValueError("explicit identity and independent group required")
        if not self.views or any(type(k) is not str or not k.strip() for k in self.views):
            raise ValueError("named observed views required")
        if not set(self.annotations) <= set(LABELS) or any(type(a) is not Annotation for a in self.annotations.values()):
            raise ValueError("annotations must use canonical LABELS (no positional aliases)")
        object.__setattr__(self, "views", MappingProxyType({k: _vec(v) for k,v in self.views.items()}))
        object.__setattr__(self, "annotations", MappingProxyType(dict(self.annotations)))


@dataclass(frozen=True)
class Policy:
    ridge: float = 0.06
    ordinal_ridge: float = 0.003
    min_fit_groups: int = 12
    min_withhold_groups: int = 6
    min_cal_groups: int = 12
    max_empirical_risk: float = 0.10
    occupancy_tolerance: float = 0.20  # total variation
    ordinal_tolerance: int = 5
    support_factor: float = 1.25
    # Fixed before held evaluation. No search over test data.
    presence_thresholds: tuple = (0.50, 0.65, 0.80, 0.90)

    def __post_init__(self):
        if not (np.isfinite(self.ridge) and self.ridge > 0 and
                np.isfinite(self.ordinal_ridge) and self.ordinal_ridge > 0 and
                self.min_fit_groups >= 2 and self.min_withhold_groups >= 1 and
                self.min_cal_groups >= 2 and 0 <= self.max_empirical_risk < 1 and
                0 < self.occupancy_tolerance <= 1 and 0 <= self.ordinal_tolerance < 64 and
                np.isfinite(self.support_factor) and self.support_factor >= 1 and
                self.presence_thresholds and all(0 <= t <= 1 for t in self.presence_thresholds)):
            raise ValueError("invalid calibration policy")


@dataclass(frozen=True)
class Proposal:
    """Immutable candidate sidecar; no native write authority and no inferred identity."""
    schema_sha: str
    known: tuple
    occupancy: tuple   # None for withheld, not (0,1,0)
    presence_score: tuple  # raw learned observability, NOT truth probability
    level_prediction: tuple  # independently calibrated prediction; None = withheld
    calibration_risk: tuple  # empirical group error of selected policy (not a guarantee)
    reason: tuple

    def __post_init__(self):
        fields = (self.known, self.occupancy, self.presence_score, self.level_prediction,
                  self.calibration_risk, self.reason)
        if self.schema_sha != SCHEMA_SHA or any(type(x) is not tuple or len(x) != N for x in fields):
            raise ValueError("canonical schema/immutable 64-coordinate proposal required")
        for i,k in enumerate(self.known):
            if type(k) is not bool or k != (self.occupancy[i] is not None):
                raise ValueError("known mask must agree with occupancy")
            if k:
                if type(self.occupancy[i]) is not tuple:
                    raise ValueError("immutable weights required")
                _simplex_tuple(self.occupancy[i])
                if self.calibration_risk[i] is None:
                    raise ValueError("accepted candidate requires calibration")
            elif self.calibration_risk[i] is not None:
                raise ValueError("withheld has no admitted risk")
            v = self.level_prediction[i]
            if v is not None and (not k or type(v) is not int or not 0 <= v < 64):
                raise ValueError("level prediction requires admitted occupancy")
            for s in (self.presence_score[i], self.calibration_risk[i]):
                if s is not None and not (type(s) in (float,int) and np.isfinite(s) and 0<=s<=1):
                    raise ValueError("invalid score")

    def weights(self):
        return {k:self.occupancy[i] for i,k in enumerate(LABELS) if self.known[i]}

    def signed_cue64(self):
        """Lossy router cue ONLY. Preserve the mask and triads separately."""
        return tuple(0.0 if w is None else w[2]-w[0] for w in self.occupancy)

    def to_microfield(self):
        from ...microfield.geometry import Microfield
        return Microfield.from_weights(self.weights())


def _weights(groups):
    counts = Counter(groups)
    return np.array([1/counts[g] for g in groups], float)


def _ridge(x, y, groups, penalty):
    """Weighted least squares with unpenalized intercept; group total = one."""
    w = _weights(groups)
    w /= w.sum()
    mx = w @ x
    y = np.asarray(y, float)
    my = w @ y
    xc = x-mx
    a = (xc.T * w) @ xc
    a.flat[::a.shape[0]+1] += penalty
    coef = np.linalg.solve(a, (xc.T * w) @ (y-my))
    return coef, my-mx@coef


def _predict(model, x):
    return x @ model[0] + model[1]


def _dataset_digest(rows):
    h = sha256()
    for r in sorted(rows,key=lambda a:a.identity):
        h.update(json.dumps([r.identity,r.group,
            [(k, r.annotations[k].occupancy, r.annotations[k].level) for k in sorted(r.annotations)]],
            separators=(",",":"),allow_nan=False).encode())
        for k in sorted(r.views):
            h.update(json.dumps(k).encode())
            h.update(np.asarray(r.views[k],dtype="<f8").tobytes())
    return h.hexdigest()


def _group_risk(groups, selected, bad):
    # A group with several accepted paraphrases counts once; any bad is a fail.
    result = {}
    for g,s,b in zip(groups,selected,bad):
        if s:
            result[g] = result.get(g,False) or bool(b)
    return len(result), sum(result.values()) / len(result) if result else None


class Projector:
    """A specialist for one exact view inventory. Missing views fail closed.

    Train separate specialists for different observed view sets. Inference never
    receives annotations; no implicit zero-filling of missing observations.
    """
    def __init__(self, view_names, policy=Policy(), *, scalar_ablation=False):
        self.views = tuple(view_names)
        if (not self.views or len(set(self.views)) != len(self.views) or
                any(type(v) is not str or not v.strip() for v in self.views)):
            raise ValueError("unique view inventory")
        self.policy = policy
        self.scalar_ablation = scalar_ablation
        self._fitted = False

    def _raw(self, views):
        if set(views) != set(self.views):
            raise ValueError("view inventory mismatch (use a separately calibrated specialist)")
        return np.concatenate([_vec(views[k]) for k in self.views])

    def _design(self, rows):
        return np.stack([self._raw(r.views) for r in rows])

    def _occupancy(self, head, x):
        y = _predict(head["triad"],x)
        if self.scalar_ablation:
            s = np.clip(y,-1,1)
            y = np.stack((np.maximum(-s,0),1-np.abs(s),np.maximum(s,0)),axis=-1)
        return simplex(y)

    def fit(self, train, calibration):
        if self._fitted:
            raise RuntimeError("immutable fit lifecycle: create a new projector")
        train, calibration = tuple(train), tuple(calibration)
        if not train or not calibration:
            raise ValueError("fit and calibration samples required")
        if len({r.identity for r in train+calibration}) != len(train+calibration):
            raise ValueError("duplicate observation identity")
        if {r.group for r in train} & {r.group for r in calibration}:
            raise ValueError("fit/calibration groups overlap")
        x0,c0 = self._design(train),self._design(calibration)
        # Exact vector duplicates across splits cannot be evidence of generalization.
        # Canonicalize signed zero before hashing.
        fingerprint = lambda a: sha256(np.where(a==0,0.,a).astype("<f8").tobytes()).digest()
        if {fingerprint(a) for a in x0} & {fingerprint(a) for a in c0}:
            raise ValueError("identical feature observation across splits")
        g = [r.group for r in train]
        w = _weights(g); w /= w.sum()
        self.fit_digest = _dataset_digest(train)
        self.calibration_digest = _dataset_digest(calibration)
        self.mean = w@x0
        self.scale = np.maximum(np.sqrt(w@np.square(x0-self.mean)),1e-6)
        x,c = (x0-self.mean)/self.scale,(c0-self.mean)/self.scale
        # Global support guard, fit only. Also reject new excursions on constant coordinates.
        self.radius = float(max(np.linalg.norm(x,axis=1))*self.policy.support_factor + 1e-8)
        self.coordinate_bound = np.max(np.abs(x),axis=0)*self.policy.support_factor+1e-8
        self.heads = {}
        self.audit = {}
        p = self.policy
        supported = self._supported(c)
        for label in LABELS:
            surveyed = [i for i,r in enumerate(train) if label in r.annotations]
            pos = [i for i in surveyed if train[i].annotations[label].occupancy is not None]
            pos_set = set(pos)
            neg = [i for i in surveyed if i not in pos_set]
            gc = lambda idx: [train[i].group for i in idx]
            npos,nneg = len(set(gc(pos))),len(set(gc(neg)))
            audit = {"fit_known_groups":npos,"fit_withheld_groups":nneg,"admitted":False}
            self.audit[label] = audit
            if npos < p.min_fit_groups or nneg < p.min_withhold_groups:
                continue
            occ = np.array([train[i].annotations[label].occupancy for i in pos])
            audit["fit_vertex_mass"] = occ.mean(axis=0).tolist()
            head = {"presence":_ridge(x[surveyed],np.array([float(i in pos_set) for i in surveyed]),gc(surveyed),p.ridge),
                    "triad":_ridge(x[pos],occ[:,2]-occ[:,0] if self.scalar_ablation else occ,gc(pos),p.ridge)}
            self.heads[label] = head
            ids = [i for i,r in enumerate(calibration) if label in r.annotations]
            if not ids: continue
            # Explicitly withheld calibration examples are required as a negative control.
            ca = [calibration[i].annotations[label] for i in ids]
            cg = [calibration[i].group for i in ids]
            if len({g for g,a in zip(cg,ca) if a.occupancy is None}) < p.min_withhold_groups:
                continue
            cc = c[ids]
            score = np.clip(_predict(head["presence"],cc),0,1)
            weights = self._occupancy(head,cc)
            bad = np.array([a.occupancy is None or 0.5*np.abs(v-a.occupancy).sum() > p.occupancy_tolerance
                            for a,v in zip(ca,weights)])
            candidates = []
            for t in p.presence_thresholds:
                sel = (score>=t)&supported[ids]
                n,risk = _group_risk(cg,sel,bad)
                if n>=p.min_cal_groups and risk<=p.max_empirical_risk:
                    candidates.append((n,-risk,-t,sel))
            if not candidates: continue
            n,minus_risk,minus_t,sel = max(candidates,key=lambda v:v[:3])
            head.update(threshold=-minus_t,risk=-minus_risk)
            audit.update(admitted=True,cal_accepted_groups=n,cal_group_risk=-minus_risk,threshold=-minus_t)
            li = [i for i in pos if train[i].annotations[label].level is not None]
            if len(set(gc(li))) < p.min_fit_groups: continue
            lm = _ridge(x[li],np.array([train[i].annotations[label].level/63 for i in li]),gc(li),p.ordinal_ridge)
            pred = np.rint(np.clip(_predict(lm,cc),0,1)*63)
            ls = sel & np.array([a.level is not None for a in ca])
            # Missing level labels are unsurveyed, not negative. At inference, levels
            # remain predictions, and never enter an observed-level wire contract.
            lb = np.array([a.level is not None and abs(v-a.level)>p.ordinal_tolerance for a,v in zip(ca,pred)])
            ln,lr = _group_risk(cg,ls,lb)
            audit.update(level_cal_groups=ln,level_cal_risk=lr)
            if ln>=p.min_cal_groups and lr<=p.max_empirical_risk:
                head["level"] = lm
        self._fitted=True
        return self

    def _supported(self,x):
        return (np.linalg.norm(x,axis=-1)<=self.radius)&np.all(np.abs(x)<=self.coordinate_bound,axis=-1)

    def predict(self, views):
        if not self._fitted: raise RuntimeError("fit required")
        x = (self._raw(views)-self.mean)/self.scale
        support = bool(self._supported(x))
        known=[]; weights=[]; scores=[]; levels=[]; risks=[]; reasons=[]
        for label in LABELS:
            h = self.heads.get(label)
            s = None if h is None else float(np.clip(_predict(h["presence"],x),0,1))
            accept = bool(h is not None and "threshold" in h and support and s>=h["threshold"])
            known.append(accept); scores.append(s)
            weights.append(tuple(map(float,self._occupancy(h,x))) if accept else None)
            risks.append(h["risk"] if accept else None)
            levels.append(int(np.rint(np.clip(_predict(h["level"],x),0,1)*63)) if accept and "level" in h else None)
            reasons.append("candidate" if accept else "unsupported_view_region" if not support else
                           "insufficient_fit" if h is None else "uncalibrated" if "threshold" not in h else "withheld_by_presence")
        return Proposal(SCHEMA_SHA,tuple(known),tuple(weights),tuple(scores),tuple(levels),tuple(risks),tuple(reasons))

    def raw_diagnostics(self, views):
        """Uncalibrated predictions for offline ablations only (not a Proposal)."""
        if not self._fitted: raise RuntimeError("fit required")
        x=(self._raw(views)-self.mean)/self.scale
        return {label:tuple(map(float,self._occupancy(h,x))) for label,h in self.heads.items()}

    def state(self):
        """Portable numeric classifier state, NOT organism/runtime state.

        This object has no write grants. Keep the externally verified source/hash
        with an artifact; a valid shape or digest is not a trusted signature.
        """
        if not self._fitted: raise RuntimeError("fit required")
        def encode(head):
            return {k:[v[0].tolist(),np.asarray(v[1]).tolist()] if k in
                    ("presence","triad","level") else v for k,v in head.items()}
        return dict(version="vsa2.projector.v1",schema_sha=SCHEMA_SHA,
                    view_names=list(self.views),policy=asdict(self.policy),
                    scalar_ablation=self.scalar_ablation,fit_digest=self.fit_digest,
                    calibration_digest=self.calibration_digest,mean=self.mean.tolist(),
                    scale=self.scale.tolist(),radius=self.radius,
                    coordinate_bound=self.coordinate_bound.tolist(),
                    heads={k:encode(v) for k,v in self.heads.items()},
                    audit=self.audit)

    @classmethod
    def from_state(cls,state):
        """Load validated JSON numeric state; trust provenance is caller's job."""
        expected={"version","schema_sha","view_names","policy","scalar_ablation",
                  "fit_digest","calibration_digest","mean","scale","radius",
                  "coordinate_bound","heads","audit"}
        if (type(state) is not dict or set(state)!=expected or
                state["version"]!="vsa2.projector.v1" or state["schema_sha"]!=SCHEMA_SHA or
                type(state["scalar_ablation"]) is not bool):
            raise ValueError("state schema mismatch")
        p=dict(state["policy"])
        p["presence_thresholds"]=tuple(p["presence_thresholds"])
        m=cls(state["view_names"],Policy(**p),scalar_ablation=state["scalar_ablation"])
        d=len(m.views)*64
        def array(v,shape):
            a=np.asarray(v,dtype=float)
            if a.shape!=shape or not np.isfinite(a).all():
                raise ValueError("bad numeric state array")
            return a.copy()
        for k in ("fit_digest","calibration_digest"):
            v=state[k]
            if type(v) is not str or len(v)!=64 or any(c not in "0123456789abcdef" for c in v):
                raise ValueError("bad provenance fingerprint")
            setattr(m,k,v)
        m.mean=array(state["mean"],(d,));m.scale=array(state["scale"],(d,))
        m.coordinate_bound=array(state["coordinate_bound"],(d,))
        m.radius=float(array(state["radius"],()))
        if (m.scale<=0).any() or (m.coordinate_bound<0).any() or m.radius<=0:
            raise ValueError("invalid support geometry")
        heads=state["heads"]
        if type(heads) is not dict or not set(heads)<=set(LABELS) or set(state["audit"])!=set(LABELS):
            raise ValueError("state label inventory")
        m.heads={}
        for k,h in heads.items():
            if not {"presence","triad"}<=set(h) or not set(h)<={"presence","triad","threshold","risk","level"}:
                raise ValueError("invalid head fields")
            admitted="threshold" in h
            if admitted != ("risk" in h) or ("level" in h and not admitted):
                raise ValueError("mismatched admission state")
            def reg(name,output):
                a,b=h[name]
                return array(a,(d,)+output),array(b,output)
            x={"presence":reg("presence",()),
               "triad":reg("triad",() if m.scalar_ablation else (3,))}
            if admitted:
                t,r=h["threshold"],h["risk"]
                if t not in m.policy.presence_thresholds or not (0<=r<=m.policy.max_empirical_risk):
                    raise ValueError("invalid admission gate")
                x.update(threshold=float(t),risk=float(r))
                if "level" in h: x["level"]=reg("level",())
            m.heads[k]=x
        m.audit=json.loads(json.dumps(state["audit"],allow_nan=False))
        m._fitted=True
        return m
