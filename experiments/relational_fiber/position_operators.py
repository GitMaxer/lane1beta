"""RFC20 detached orthogonal action/position factorization; no live authority."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np

MAX_POS = 5
MAX_DIM = 64
MAX_BATCH = 128
MAX_BATCHES = 256
CAL_LIMIT = .1
PATH_LIMIT = .5


def frozen(a):
    a = np.ascontiguousarray(a, dtype=np.float64)
    return np.frombuffer(a.tobytes(), dtype=np.float64).reshape(a.shape)


def matrix(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("invalid matrix")
    return a


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class HopBatch:
    world: str
    group: str
    action: str
    position: int
    sources: tuple
    events: tuple
    source_digest: str
    x: np.ndarray
    y: np.ndarray

    def __post_init__(self):
        x, y = matrix(self.x), matrix(self.y)
        if (x.shape != y.shape or not 1 <= x.shape[1] <= MAX_DIM
                or len(x) > MAX_BATCH or not 0 <= self.position <= MAX_POS
                or type(self.position) is not int):
            raise ValueError("invalid hop shape/position")
        for value in (self.world, self.group, self.action):
            if type(value) is not str or not value or len(value) > 256:
                raise ValueError("invalid hop labels")
        for field in ("sources", "events"):
            values = tuple(getattr(self, field))
            if len(values) != len(x) or len(set(values)) != len(values) or any(
                type(v) is not str or not v or len(v) > 256 for v in values
            ):
                raise ValueError("invalid hop identity")
            object.__setattr__(self, field, values)
        if (type(self.source_digest) is not str or len(self.source_digest) != 64
                or any(c not in "0123456789abcdef" for c in self.source_digest)):
            raise ValueError("invalid source digest")
        if min(np.linalg.norm(x, axis=1)) < 1e-8 or max(np.linalg.norm(x, axis=1).max(), np.linalg.norm(y, axis=1).max()) > 4:
            raise ValueError("invalid magnitude")
        object.__setattr__(self, "x", frozen(x))
        object.__setattr__(self, "y", frozen(y))

    def record(self):
        return {k: getattr(self, k) for k in ("world", "group", "action", "position", "sources", "events", "source_digest")} | {"x": self.x.tolist(), "y": self.y.tolist()}


def _validate(splits):
    all_batches = sum(splits, ())
    if not all(splits) or len(all_batches) > MAX_BATCHES:
        raise ValueError("missing or oversized splits")
    d = all_batches[0].x.shape[1]
    seen_sources, seen_groups, seen_worlds, seen_events = set(), set(), set(), set()
    for batches in splits:
        src, groups, worlds, events = set(), set(), set(), set()
        for b in batches:
            if type(b) is not HopBatch or b.x.shape[1] != d:
                raise ValueError("inconsistent batch")
            if events.intersection(b.events):
                raise ValueError("replayed event")
            src.update(b.sources)
            groups.add(b.group)
            worlds.add(b.world)
            events.update(b.events)
        if any(a & b for a,b in zip((src,groups,worlds,events),(seen_sources,seen_groups,seen_worlds,seen_events))):
            raise ValueError("split identity leakage")
        seen_sources.update(src); seen_groups.update(groups); seen_worlds.update(worlds); seen_events.update(events)
    return d


def _polar(m, check=False):
    u,s,vt = np.linalg.svd(m, full_matrices=False)
    if check and (s[0] <= 0 or s[-1] <= s[0]*1e-6):
        raise ValueError("unidentifiable or ill-conditioned operator")
    return u @ vt


def _solve(pairs):
    # Equal weight per world, then per batch, then per vector.
    by_world = {}
    for b,x,y in pairs:
        by_world.setdefault(b.world, []).append(x.T @ y / len(x))
    if not by_world:
        raise ValueError("no fit evidence")
    return _polar(np.mean([np.mean(ms, axis=0) for ms in by_world.values()], axis=0), True)


@dataclass(frozen=True)
class OrthoMap:
    kind: str
    d: int
    basis: np.ndarray
    local: np.ndarray

    @classmethod
    def encode(cls, m):
        m = matrix(m)
        d = len(m); eye = np.eye(d)
        if m.shape != (d,d) or np.linalg.norm(m.T @ m-eye) > 1e-7:
            raise ValueError("nonorthogonal map")
        delta = m-eye
        norm = np.linalg.norm(delta)
        if norm <= 1e-10:
            return cls("identity", d, frozen(np.empty((d,0))), frozen(np.empty((0,0))))
        u,_,_ = np.linalg.svd(delta)
        for r in range(2,min(8,d-1)+1,2):
            if d*r+r*r >= d*d or 2*d*r+r*r >= d*d:
                continue
            b = u[:,:r]
            l = _polar(b.T @ m @ b)
            if np.linalg.norm(eye+b@(l-np.eye(r))@b.T-m) <= max(1e-8,.01*norm):
                return cls("compact", d, frozen(b), frozen(l-np.eye(r)))
        return cls("dense", d, frozen(np.empty((d,0))), frozen(m))

    def apply(self,x):
        if self.kind == "identity":
            return x.copy()
        if self.kind == "compact":
            return x + ((x @ self.basis) @ self.local) @ self.basis.T
        return x @ self.local

    @property
    def coefficients(self):
        return self.basis.size+self.local.size

    @property
    def multiplies(self):
        r=self.basis.shape[1]
        return 2*self.d*r+r*r if self.kind=="compact" else self.local.size


class OperatorModel:
    """Immutable matrices, selected using independent paired observations."""
    def __init__(self, kind, actions, positions, d):
        from types import MappingProxyType
        self.kind, self.d = kind, d
        self.actions = MappingProxyType({k:OrthoMap.encode(v) for k,v in actions.items()})
        self.positions = MappingProxyType({k:OrthoMap.encode(v) for k,v in positions.items()})
        # The same invariant basis is reused; cache only tiny local powers.
        # Count every cached coefficient, not just the generator.
        self.local_powers = ()
        if kind=="power" and self.positions[1].kind=="compact":
            op=self.positions[1]; eye=np.eye(op.local.shape[0])
            self.local_powers=tuple(frozen(np.linalg.matrix_power(eye+op.local,p)-eye)
                                    for p in range(2,MAX_POS+1))

    def supports(self, action, p):
        if self.kind == "cell":
            return (action,p) in self.actions
        return action in self.actions and (self.kind=="static" or
                (self.kind=="power" and 0<=p<=MAX_POS) or p in self.positions)

    def hop(self,x,action,p):
        if not self.supports(action,p):
            raise ValueError("unsupported action/position")
        if self.kind=="cell":
            op=self.actions[action,p]; return op.apply(x),op.multiplies
        op=self.actions[action]; y=op.apply(x); work=op.multiplies
        if self.kind=="power":
            op=self.positions[1]
            if p>=2 and self.local_powers:
                y=y+((y@op.basis)@self.local_powers[p-2])@op.basis.T
                work+=op.multiplies
            else:
                for _ in range(p):
                    y=op.apply(y); work+=op.multiplies
        elif self.kind=="indexed":
            op=self.positions[p]; y=op.apply(y); work+=op.multiplies
        return y,work

    @property
    def coefficients(self):
        return sum(m.coefficients for m in (*self.actions.values(), *self.positions.values()))+sum(m.size for m in self.local_powers)


def _fit_models(fit,d):
    actions=sorted({b.action for b in fit})
    simple=lambda bs: _solve([(b,b.x,b.y) for b in bs])
    static=OperatorModel("static",{a:simple([b for b in fit if b.action==a]) for a in actions},{},d)
    cells={}
    for key in sorted({(b.action,b.position) for b in fit}):
        try:
            cells[key]=simple([b for b in fit if (b.action,b.position)==key])
        except ValueError:
            pass
    models={"static":static,"cell":OperatorModel("cell",cells,{},d)}
    try:
        base={a:simple([b for b in fit if b.action==a and b.position==0]) for a in actions}
    except ValueError:
        return models
    pos={}
    for p in sorted({b.position for b in fit}-{0}):
        bs=[b for b in fit if b.position==p]
        if len({b.action for b in bs})<2:
            continue
        try:
            pos[p]=_solve([(b,b.x@base[b.action],b.y) for b in bs])
        except ValueError:
            pass
    if pos:
        models["indexed"]=OperatorModel("indexed",base,{0:np.eye(d),**pos},d)
    if 1 in pos:
        models["power"]=OperatorModel("power",base,{1:pos[1]},d)
    return models


def evaluate(model,batches,upto=MAX_POS):
    worlds={}; covered=0; total=0
    for b in batches:
        ok=model is not None and b.position<=upto and model.supports(b.action,b.position)
        y=model.hop(b.x,b.action,b.position)[0] if ok else b.x
        error=float(np.mean(np.sum((y-b.y)**2,axis=1)))
        worlds.setdefault(b.world,[]).append(error)
        covered+=len(b.x)*int(ok); total+=len(b.x)
    means={k:float(np.mean(v)) for k,v in sorted(worlds.items())}
    return {"mse":float(np.mean(list(means.values()))),"worlds":means,"coverage":covered/total}


class PositionBank:
    def __init__(self,fit,select,cal):
        splits=tuple(map(tuple,(fit,select,cal)))
        self.d=_validate(splits); self.models=_fit_models(splits[0],self.d)
        self._splits=splits
        self.accepted=False; self.kind=None; self.max_position=-1; self.radius=None
        self.selection={k:evaluate(v,splits[1]) for k,v in self.models.items()}
        null=evaluate(None,splits[1]); self.selection["persistence"]=null
        candidates=[k for k in ("indexed","power") if k in self.selection and self.selection[k]["coverage"]==1]
        self.calibration={}
        self.reason="no covered positional hypothesis"
        if candidates:
            best=min(self.selection[k]["mse"] for k in candidates)
            # Prefer fewer actually stored coefficients only within predefined tolerance.
            chosen=min((k for k in candidates if self.selection[k]["mse"]<=best+.01*null["mse"]),
                       key=lambda k:(self.models[k].coefficients,k))
            self.kind=chosen
            model=self.models[chosen]; fits_max=max(b.position for b in splits[0])
            cal_max=max(b.position for b in splits[2])
            self.max_position=max(model.positions) if chosen=="indexed" else fits_max
            if (chosen=="power" and min(b.position for b in splits[1])>fits_max
                    and min(b.position for b in splits[2])>max(b.position for b in splits[1])):
                self.max_position=min(MAX_POS,cal_max+1)
            self.calibration={k:evaluate(v,splits[2],self.max_position if k==chosen else MAX_POS)
                              for k,v in self.models.items()}
            self.calibration["persistence"]=evaluate(None,splits[2])
            result=self.calibration[chosen]
            self.radius=float(np.sqrt(max(result["worlds"].values())))
            self.reason="independent calibration rejected"
            if (result["coverage"]==1 and self.radius<=CAL_LIMIT
                    and all(result["worlds"][w] < .9*min(self.calibration["static"]["worlds"][w],
                        self.calibration["persistence"]["worlds"][w])-1e-12 for w in result["worlds"])):
                self.accepted=True; self.reason="calibrated detached candidate"
        self.fit_max=max(b.position for b in splits[0])
        self.cal_max=max(b.position for b in splits[2])

    def predict(self,x,actions):
        x=matrix(x); actions=tuple(actions)
        if x.shape[1]!=self.d or len(x)>MAX_BATCH or np.linalg.norm(x,axis=1).max()>4:
            raise ValueError("invalid path start")
        reason=self.reason
        path_radius=None if self.radius is None else self.radius*sum(2 if p>self.fit_max else 1 for p in range(len(actions)))
        if self.accepted:
            model=self.models[self.kind]
            if not actions or len(actions)-1>self.max_position or not all(model.supports(a,p) for p,a in enumerate(actions)):
                reason="unsupported path"
            elif path_radius>PATH_LIMIT:
                reason="path radius exceeded"
            else:
                y=x; trace=[]; work=0
                for p,a in enumerate(actions):
                    y,c=model.hop(y,a,p); trace.append(frozen(y)); work+=c
                return frozen(y),{"accepted":True,"reason":reason,"radius_proxy":path_radius,
                    "multiplies_per_vector":work,"trace":tuple(trace)}
        return frozen(x),{"accepted":False,"reason":reason,"radius_proxy":path_radius,
                           "multiplies_per_vector":0,"trace":()}

    def receipt(self):
        return {"accepted":self.accepted,"kind":self.kind,"reason":self.reason,"max_position":self.max_position,
                "fit_max":self.fit_max,"cal_max":self.cal_max,"radius_proxy":self.radius,
                "selection":self.selection,"calibration":self.calibration,
                "coefficients":{k:m.coefficients for k,m in self.models.items()},
                "storage_kinds":{k:[m.kind for m in (*v.actions.values(),*v.positions.values())] for k,v in self.models.items()}}

    def checkpoint(self):
        # Observation-only replay, never serializes live authority or trusted matrices.
        payload={"schema":1,"splits":[[b.record() for b in s] for s in self._splits]}
        return {"payload":payload,"sha256":digest(payload)}

    @classmethod
    def replay(cls,checkpoint,expected_digest):
        p=checkpoint["payload"]
        if checkpoint["sha256"]!=expected_digest or digest(p)!=expected_digest or p["schema"]!=1:
            raise ValueError("checkpoint integrity")
        if len(p["splits"])!=3 or sum(map(len,p["splits"]))>MAX_BATCHES:
            raise ValueError("checkpoint bounds")
        return cls(*[tuple(HopBatch(**b) for b in split) for split in p["splits"]])
