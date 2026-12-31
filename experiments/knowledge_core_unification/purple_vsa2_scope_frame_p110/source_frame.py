"""Separate candidate agency and learned scope; neither can certify a fact."""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import numpy as np
from ..purple_vsa2_scope_role_p108.run import Names,features
from ..purple_vsa2_scope_memory_p109.scope_memory import Memory
from ..purple_vsa2_source_binding_p103.binding import token_ids,MAX_ROWS

def _role_params(width,seed,kind,alpha,confidence,margin,novelty):
    if type(width) is not int or width not in (64,256,512) or type(seed) is not int or not 0<=seed<2**32 or kind not in ("hv","hash") or any(type(v) not in (int,float) or not math.isfinite(v) for v in (alpha,confidence,margin,novelty)) or not 0<alpha<=1e6 or not -16<=confidence<=16 or not 0<=margin<=16 or not -1<=novelty<=1:
        raise ValueError("bounded finite role policy required")


@dataclass(frozen=True)
class RoleProgram:
    width: int
    seed: int
    kind: str
    alpha: float
    confidence: float
    margin: float
    novelty: float
    mean: bytes
    weights: bytes
    intercept: bytes
    positive: bytes
    n_positive: int

    def __post_init__(self):
        _role_params(self.width,self.seed,self.kind,self.alpha,self.confidence,self.margin,self.novelty)
        if type(self.n_positive) is not int or not 1<=self.n_positive<=MAX_ROWS:
            raise ValueError("bounded fit support required")
        for value,n in ((self.mean,self.width),(self.weights,self.width*3),(self.intercept,3),(self.positive,self.n_positive*self.width)):
            if type(value) is not bytes or len(value)!=8*n or not np.isfinite(np.frombuffer(value,'<f8')).all() or np.max(np.abs(np.frombuffer(value,'<f8')))>1e12:
                raise ValueError("exact finite role coefficients required")
    @property
    def digest(self):
        h=sha256(json.dumps((self.width,self.seed,self.kind,self.alpha,self.confidence,
                            self.margin,self.novelty,self.n_positive)).encode())
        for blob in (self.mean,self.weights,self.intercept,self.positive):h.update(blob)
        return h.hexdigest()

    @classmethod
    def fit(cls,x,y,width,seed,kind,params):
        if type(params) is not dict or not {'alpha','confidence','margin','novelty'}<=params.keys():raise ValueError("role calibration required")
        _role_params(width,seed,kind,params['alpha'],params['confidence'],params['margin'],params['novelty'])
        if type(x) is not np.ndarray or x.dtype.kind!='f' or x.ndim!=2 or x.shape[1]!=width or not 1<=len(x)<=MAX_ROWS or not np.isfinite(x).all() or np.max(np.abs(x))>1e6 or type(y) is not np.ndarray or y.dtype.kind not in 'iu' or y.shape!=(len(x),) or np.any((y<0)|(y>2)) or not np.any(y!=2):
            raise ValueError("bounded finite paired role fit required")
        t=np.eye(3)[y];mu=x.mean(0);z=x-mu
        alpha=params["alpha"]
        coef=np.linalg.solve(z.T@z+alpha*np.eye(x.shape[1]),z.T@(t-t.mean(0)))
        pack=lambda v:np.asarray(v,dtype="<f8").tobytes()
        return cls(width,seed,kind,alpha,params["confidence"],params["margin"],params["novelty"],
                   pack(mu),pack(coef),pack(t.mean(0)),pack(x[y!=2]),int(np.sum(y!=2)))

    def read(self,tokens,names):
        if type(names) is not Names:raise ValueError("typed name candidates required")
        tokens=token_ids(tokens)
        spans=names.read(tokens)
        v=None if spans is None else features(tokens,spans,self.width,self.seed,self.kind)
        if v is None:return "unknown",None,()
        mu=np.frombuffer(self.mean,"<f8")
        w=np.frombuffer(self.weights,"<f8").reshape(self.width,3)
        scores=(v-mu)@w+np.frombuffer(self.intercept,"<f8")
        support=float(np.max(np.frombuffer(self.positive,"<f8").reshape(self.n_positive,self.width)@v))
        if not np.isfinite(scores).all() or not math.isfinite(support):raise ValueError("nonfinite role scores")
        p=int(np.argmax(scores));gap=float(np.sort(scores)[-1]-np.sort(scores)[-2])
        result=tuple(map(float,scores))
        if p==2 or scores[p]<self.confidence or gap<self.margin or support<self.novelty:
            return "uncertain",None,result
        # Observed span identities are candidates; role orientation never
        # creates factual proof or supplies a target response.
        return "candidate_only",(spans[p][2],spans[1-p][2]),result


@dataclass(frozen=True)
class SourceFrame:
    role_status: str
    role: tuple | None
    role_scores: tuple
    scope_status: str
    scope_candidate: str | None
    role_theta: str
    scope_theta: str
    name_M: str
    scope_M: str

    @property
    def fact_authority(self):return False
    @property
    def execution_permitted(self):return False

def read(tokens,role,names,scope):
    if type(role) is not RoleProgram or type(names) is not Names or type(scope) is not Memory:raise ValueError("typed candidate frame inputs required")
    tokens=token_ids(tokens)
    status,candidate,scores=role.read(tokens,names)
    context=scope.read(tokens,joint=True)
    return SourceFrame(status,candidate,scores,context.status,context.candidate,
                       role.digest,scope.theta.digest,names.digest,scope.digest)
