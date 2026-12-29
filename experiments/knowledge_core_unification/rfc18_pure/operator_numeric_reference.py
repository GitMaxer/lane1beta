"""Detached exact pure fragments of RFC18 f398bc48, no live operator memory.
Source Git blob f9ef5a9d4a91854611193b9df8f3866fb9d1a659.
The selected helper/method bodies below are copied verbatim; caller
provides already observed numeric data, never native authority.
"""
from dataclasses import dataclass
import math
import numpy as np
from emergent_roles import _frozen
from semantic_genome import digest
MAX_DIM=16
MAX_HOPS=6
STATE_LIMIT=8.
RISK_LIMIT=.5
GAIN_LIMIT=2.5
RIDGE=1e-6

def _finite(x,shape=None):
    a=np.asarray(x,dtype=float)
    if (shape is not None and a.shape!=shape) or not np.isfinite(a).all():
        raise ValueError("invalid numeric state")
    return a


def _loss(a,b):
    v=float(np.mean((a-b)**2))
    if not math.isfinite(v):raise ValueError("nonfinite loss")
    return v

@dataclass(frozen=True,eq=False)
class Direction:
    id:str
    vector:np.ndarray


def direction(frame,v):
    a=_finite(v,(frame.dim,));norm=float(np.max(np.abs(a)))
    if norm<=1e-10:raise ValueError("degenerate direction")
    a=a/norm
    if a[int(np.argmax(np.abs(a)))]<0:a=-a
    # Canonicalize signed zero for content-addressed shared coordinates.
    a=np.where(a==0.,0.,a)
    return Direction(digest([frame.id,a.tolist()]),_frozen(a))


@dataclass(frozen=True,eq=False)
class Operator:
    id:str
    action:str
    mode:str
    directions:tuple
    decoder:np.ndarray
    offset:np.ndarray
    gain:float
    radius:float
    fit_coefficients:int
    calibration_loss:float

def _fit(x,y):
    # Equally weighted rows (audit worlds use equal row counts); caller
    # applies world weights by square-root weighting the centered data.
    g=x.T@x;lam=max(float(np.trace(g))/max(1,g.shape[0]),1e-12)*RIDGE
    return np.linalg.solve(g+lam*np.eye(g.shape[0]),x.T@y)


def _stack(pairs):
    x=np.vstack([a.values for a,b in pairs]);y=np.vstack([b.values for a,b in pairs])
    w=np.concatenate([np.full(len(a.events),1/(len(pairs)*len(a.events))) for a,b in pairs])
    return x,y,w


def _weighted_loss(pairs,apply):
    return float(np.mean([_loss(apply(a.values),b.values) for a,b in pairs]))


def _cue(value):
    if value is None:return "missing"
    if type(value) not in (int,float) or not math.isfinite(value) or not -1<=value<=1:raise ValueError("invalid context cue")
    return "negative" if value<-.2 else "positive" if value>.2 else "neutral"


class NumericFixture:
    """Pure detached fixture for exact RFC18 math methods, not a live memory.
    No source authentication, training receipt, issue/observe, or promotion.
    """
    def __init__(self,frame,operators,directions,mix_credit=None):
        self.frame=frame;self.operators=dict(operators);self.directions=dict(directions)
        self.mix_credit={} if mix_credit is None else dict(mix_credit)
        if not 1<=frame.dim<=MAX_DIM or len(self.operators)>48 or len(self.directions)>64:raise ValueError("fixture bound")

    def _apply(self,op,x):
        if op.mode=="dense":return x+x@op.decoder+op.offset
        b=np.column_stack([self.directions[k].vector for k in op.directions])
        return x+(x@b)@op.decoder+op.offset

    def _macs(self,op):
        d=self.frame.dim
        return d*d if op.mode=="dense" else 2*d*len(op.directions)

    def _mix_value(self,action,first,second,cell):
        # Discounted endpoint-optimal interpolation, learned ONLY after
        # a matched terminal receipt. Not a calibrated probability.
        n,s=self.mix_credit.get((action,first,second,"all"),(0.,0.))
        prior=(s+1)/(n+2)
        n,s=self.mix_credit.get((action,first,second,cell),(0.,0.))
        return float((s+2*prior)/(n+2))

    def _roll(self,values,versions,radius=0.,*,prefix=None):
        """Actual ordered recurrence. Cached prefixes are used for matched
        counterfactual suffixes. No intermediate ground truth is inserted.
        """
        x=values;macs=0;calls=0
        for key in versions:
            if key is not None:
                op=self.operators[key]
                x=self._apply(op,x);radius=op.gain*radius+op.radius
                macs+=len(values)*self._macs(op);calls+=1
                if (not np.isfinite(x).all() or np.max(np.abs(x))>STATE_LIMIT
                        or not math.isfinite(radius) or radius>RISK_LIMIT):
                    return None,float(min(radius,RISK_LIMIT+1)) if math.isfinite(radius) else RISK_LIMIT+1,macs,calls
            if prefix is not None:prefix.append((x,radius))
        return _frozen(x),radius,macs,calls

def endpoint_weight_first(first,second,observed):
    """Pure detached formula from source observe line570-573. Alpha weights
    canonical FIRST prediction, unlike the reversed convention in prose.
    No update state or prospective authorization.
    """
    u=_finite(first);v=_finite(second,u.shape);future=_finite(observed,u.shape)
    if not u.size or u.size>2048:raise ValueError("bounded endpoint rows")
    delta=u-v;den=float(np.sum(delta*delta))
    return float(np.clip(np.sum((future-v)*delta)/den,0.,1.)) if den>1e-12 else None

