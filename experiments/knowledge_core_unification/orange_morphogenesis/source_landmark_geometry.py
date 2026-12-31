"""M364 source-derived ancestor landmark geometry for unseen lexical cues.
Frequent qualified FIT ancestor endpoints form basis (no held lexeme
membership or audit labels). Nonnegative learned coefficients over these
observed landmarks remain inferred; never admit as observed relation.
"""
from collections import Counter
import numpy as np
from .semantic_geometry_alignment import unit_rows,quality
from .hierarchical_source_field import RELW
def ancestor_weights(receipt):
    # All endpoint contributions come from independently verified observed
    # hypernym path receipts. Distinct sense mixture, not oracle sense.
    out={}
    for h in receipt.hierarchy:
        seen={h.root}
        for depth,x in enumerate((h.evidence[tuple(RELW).index('hypernym')],)+h.evidence[-2:],1):
            ts={p[-1] for p in x.paths}-seen;seen|=ts
            for t in ts:out[t]=out.get(t,0.)+1./(depth*np.sqrt(max(1,len(ts))))
    return out
def landmarks(fit,max_landmarks=128,min_count=3):
    if type(max_landmarks)is not int or not 1<=max_landmarks<=512 or type(min_count)is not int or min_count<1:raise ValueError('bounded FIT landmark policy')
    c=Counter(s for row in fit for s in row);rank=sorted((s for s,n in c.items() if min_count<=n<=.6*len(fit)),key=lambda s:(-c[s],s))[:max_landmarks]
    if not rank:raise ValueError('no observed shared FIT landmarks')
    weights=np.asarray([np.sqrt(np.log1p(len(fit)/c[s])) for s in rank]);return tuple(rank),weights
def target(rows,ids,weights):
    return unit_rows(np.asarray([[row.get(s,0.) for s in ids] for row in rows],float)*weights[None,:])
def fit_nonnegative_landmark(X,Y,C,D):
    X,Y,C,D=map(unit_rows,(X,Y,C,D));G=X.T@X;scale=max(float(np.trace(G))/G.shape[0],1e-12);mat=X.T@Y;models={};scores={}
    for l in (.01,.1,1.,10.):
        w=np.linalg.solve(G+l*scale*np.eye(len(G)),mat);name=f'ridge:{l}';models[name]=w;scores[name]=quality(unit_rows(np.maximum(C@w,0.)),D)
    name=max(scores,key=lambda k:(scores[k]['contrast'],scores[k]['cosine'],k));return models[name],dict(selected=name,cal=scores)

from dataclasses import dataclass
from hashlib import sha256
from .knowledge_numeric_primitives import frozen,digest_array
from .lexical_hierarchy_field import LexicalHierarchyField
@dataclass(frozen=True,eq=False)
class InferredLandmarkField:
    model_pin:str
    lexical_pin:object
    path_pin:str
    cue_pin:str
    raw:np.ndarray
    coefficients:np.ndarray
    field:np.ndarray
    inferred:bool=True
    execution_permitted:bool=False
class LandmarkAlignment:
    def __init__(self,field_owner,fit,cal,*,expected_lexical,expected_paths,max_landmarks=128,width=1024):
        if type(field_owner)is not LexicalHierarchyField or type(width)is not int or not 1<=width<=field_owner.authority.paths.atlas.width:raise ValueError('bounded current source landmark authority')
        a=field_owner.authority;self._authority=a;self._lexical=expected_lexical;self._paths=expected_paths;self._base=a.lexical.base
        def rows(samples):
            x=[];y=[];ids=[];proof=[]
            for cue,r in samples:
                if r is None or not field_owner.verify(r,cue,(),expected_lexical=expected_lexical,expected_paths=expected_paths):raise ValueError('current verified landmark source')
                q=self._base.admit_prepared(cue,expected_pin=expected_lexical.context)
                if q is None or q!=r.lexical.lexical_receipt:raise ValueError('corpus source differs')
                v=self._base.resolve_prefix_prepared(q,cue,self._base.projection_width(),expected_pin=expected_lexical.context)
                if v is None:raise ValueError('current corpus field required')
                x.append(v);y.append(ancestor_weights(r));ids.append(q.row);proof.append((q.row,q.field_pin,r.field_pin))
            if len(set(ids))!=len(ids):raise ValueError('unique FIT/CAL cue rows')
            return np.stack(x),y,set(ids),proof
        with a.lexical._lock,self._base._lock,a.paths._lock:
            X,Y,fi,fp=rows(fit);C,D,ci,cp=rows(cal)
            if fi&ci:raise ValueError('independent landmark FIT/CAL')
            self.ids,w=landmarks(Y,max_landmarks=max_landmarks);Y=target(Y,self.ids,w);D=target(D,self.ids,w);keep=np.linalg.norm(Y,axis=1)>0;hold=np.linalg.norm(D,axis=1)>0
            if int(keep.sum())<8 or int(hold.sum())<4:raise ValueError('insufficient observed FIT/CAL landmark coverage')
            W,info=fit_nonnegative_landmark(X[keep],Y[keep],C[hold],D[hold]);self.W=frozen(W);self.codes=frozen(a.paths.atlas.key_rows([a.paths.atlas.index[s] for s in self.ids],0,width));self.fit_covered=int(keep.sum());self.cal_covered=int(hold.sum());self.cal=info;self._train=fi|ci;self.pin=sha256(repr((expected_lexical,expected_paths,fp,cp,self.ids,digest_array(w),digest_array(self.W),digest_array(self.codes))).encode()).hexdigest()
    def predict(self,cue,*,expected_lexical,expected_paths):
        a=self._authority
        with a.lexical._lock,self._base._lock,a.paths._lock:
            if expected_lexical!=self._lexical or expected_paths!=self._paths or not a.lexical.current(expected_lexical) or a.paths.pin()!=expected_paths:return None
            q=self._base.admit_prepared(cue,expected_pin=expected_lexical.context)
            if q is None or q.row in self._train:return None
            f=self._base.resolve_prefix_prepared(q,cue,self._base.projection_width(),expected_pin=expected_lexical.context)
            if f is None:return None
            x=unit_rows(f[None,:]);z=unit_rows(np.maximum(x@self.W,0.));h=unit_rows(z@self.codes)
            if np.linalg.norm(z)<1e-12 or np.linalg.norm(h)<1e-12:return None
            return InferredLandmarkField(self.pin,expected_lexical,expected_paths,q.cue_pin,frozen(x[0]),frozen(z[0]),frozen(h[0]))
