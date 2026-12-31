"""M46 exact compiled conditional cue batch. Trust current external owner and
cue generation pins; snapshot is not a revocation channel. Preserve numeric
routing, before-state support and exact local model arithmetic/source proofs.
"""
from dataclasses import dataclass,field
import numpy as np
from .intervention_geometry import _pin,_point,Prediction
from .cue_intervention import _cue
from .conditional_chart import ConditionalOwner
from .conditional_cue import ConditionalCue

@dataclass(frozen=True)
class PreparedConditional:
    owner_pin:str
    cue_pin:str
    width:int
    anchors:tuple
    gates:tuple
    cue_evidence:tuple
    charts:tuple
    aliases:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('prepared-conditional.v1',self.owner_pin,self.cue_pin,self.width,self.anchors,self.gates,self.cue_evidence,tuple(c.identity for c in self.charts),self.aliases))
    def read_many(self,queries,*,expected_owner,expected_cue,expected_plan):
        if type(queries)is not tuple or not 1<=len(queries)<=4096:raise ValueError('bounded read batch')
        actual=self.digest()
        if self._seal!=actual or actual!=expected_plan or self.owner_pin!=expected_owner or self.cue_pin!=expected_cue:return tuple(Prediction('foreign_generation',None) for _ in queries)
        keys=tuple(k for k,v in self.anchors);mat=np.asarray([v for k,v in self.anchors]);gates=dict(self.gates);aliases={k:(i,p) for k,i,p in self.aliases};charts={c.identity:(c,np.asarray(c.x),np.asarray(c.meanx),np.asarray(c.delta),np.asarray(c.meand),np.asarray(c.coef)) for c in self.charts};out=[]
        for query in queries:
            if type(query)is not tuple or len(query)!=2:raise ValueError('cue and before-state required')
            cue,before=query;q=_cue(cue)
            if not keys:out.append(Prediction('unknown',None));continue
            scores=mat@q;order=np.argsort(-scores,kind='stable');i=int(order[0]);k=keys[i];gate=gates.get(k)
            if (len(order)>1 and scores[i]-scores[order[1]]<.08) or gate is None or scores[i]<gate or k not in aliases:out.append(Prediction('unknown',None));continue
            _point(before)
            if len(before)!=self.width:raise ValueError('bounded before-state')
            aid,evidence=aliases[k];c,X,mx,D,md,coef=charts[aid];z=np.asarray(before);distance=float(np.min(np.linalg.norm(X-z,axis=1)))
            if distance>c.radius:out.append(Prediction('uncertain',None));continue
            z=z[None,:]
            if c.mode=='mean':p=np.repeat(md[None,:],len(z),axis=0)
            elif c.mode.startswith('ridge'):p=md+(z-mx)@(X-mx).T@coef
            elif c.mode=='nearest':p=D[np.argmin(np.sum((z[:,None,:]-X[None,:,:])**2,axis=-1),axis=1)]
            elif c.mode=='rbf':
                d=np.sum((z[:,None,:]-X[None,:,:])**2,axis=-1);weights=np.exp(-(d-d.min(axis=1,keepdims=True))/c.bandwidth);weights/=weights.sum(axis=1,keepdims=True);p=weights@D
            else:raise ValueError('chart mode')
            out.append(Prediction('candidate',tuple(map(float,p[0])),tuple(sorted(set(evidence+c.evidence+self.cue_evidence)))))
        return tuple(out)


def prepare(owner,cue,*,expected_owner,expected_cue):
    if type(owner)is not ConditionalOwner or not owner.current() or owner.digest()!=expected_owner or type(cue)is not ConditionalCue or not cue.current() or cue.digest()!=expected_cue or cue.numeric.owner_pin!=expected_owner:raise ValueError('trusted current conditional owner and cue')
    p=PreparedConditional(expected_owner,expected_cue,owner.width,cue.numeric.anchors,cue.numeric.gates,cue.numeric.evidence,owner.active_charts(),tuple((a.key,a.chart,a.evidence) for a in owner.active_aliases()));object.__setattr__(p,'_seal',p.digest());return p
