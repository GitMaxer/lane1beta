"""Separate candidate agency and learned scope; neither can certify a fact."""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
from ..purple_vsa2_scope_role_p108.run import Names,features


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

    @property
    def digest(self):
        h=sha256(json.dumps((self.width,self.seed,self.kind,self.alpha,self.confidence,
                            self.margin,self.novelty,self.n_positive)).encode())
        for blob in (self.mean,self.weights,self.intercept,self.positive):h.update(blob)
        return h.hexdigest()

    @classmethod
    def fit(cls,x,y,width,seed,kind,params):
        if kind not in ("hv","hash"):raise ValueError("fixed role geometry")
        t=np.eye(3)[y];mu=x.mean(0);z=x-mu
        alpha=params["alpha"]
        coef=np.linalg.solve(z.T@z+alpha*np.eye(x.shape[1]),z.T@(t-t.mean(0)))
        pack=lambda v:np.asarray(v,dtype="<f8").tobytes()
        return cls(width,seed,kind,alpha,params["confidence"],params["margin"],params["novelty"],
                   pack(mu),pack(coef),pack(t.mean(0)),pack(x[y!=2]),int(np.sum(y!=2)))

    def read(self,tokens,names):
        spans=names.read(tokens)
        v=None if spans is None else features(tokens,spans,self.width,self.seed,self.kind)
        if v is None:return "unknown",None,()
        mu=np.frombuffer(self.mean,"<f8")
        w=np.frombuffer(self.weights,"<f8").reshape(self.width,3)
        scores=(v-mu)@w+np.frombuffer(self.intercept,"<f8")
        support=float(np.max(np.frombuffer(self.positive,"<f8").reshape(self.n_positive,self.width)@v))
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
    status,candidate,scores=role.read(tokens,names)
    context=scope.read(tokens,joint=True)
    return SourceFrame(status,candidate,scores,context.status,context.candidate,
                       role.digest,scope.theta.digest,names.digest,scope.digest)
