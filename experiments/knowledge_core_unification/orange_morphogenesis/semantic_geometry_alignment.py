"""M362 inductive source-supervised geometry, not observed fact admission.
Learn an inferred mapping from unlabeled corpus cue geometry to verified
observed hierarchy fields from separate training vocabulary. Prediction
navigates the current corpus only; no lexical membership lookup for target
word. Source generations pinned, stale refusal, no execution permission.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from .knowledge_numeric_primitives import frozen,digest_array
from .lexical_hierarchy_field import LexicalHierarchyField
def unit_rows(x):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or not np.isfinite(a).all():raise ValueError('finite geometry rows')
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
def neighbors(X,Y,Q,k):
    s=Q@X.T;idx=np.argpartition(s,-k,axis=1)[:,-k:];out=[]
    for i,ix in enumerate(idx):
        # Deterministic order, stable soft weighting of observed FIT geometry.
        ix=np.asarray(sorted(ix,key=lambda j:(-float(s[i,j]),int(j))));z=s[i,ix];w=np.exp((z-z.max())/.1);out.append((w/w.sum())@Y[ix])
    return unit_rows(np.stack(out))
def quality(P,Y):
    v=np.sum(P*Y,axis=1);other=np.sum(P*np.roll(Y,1,axis=0),axis=1);return dict(cosine=float(np.mean(v)),contrast=float(np.mean(v-other)))
def fit_alignment(X,Y,C,D):
    X,Y,C,D=map(unit_rows,(X,Y,C,D))
    if len(X)<8 or len(C)<4 or len(X)!=len(Y) or len(C)!=len(D) or X.shape[1]!=C.shape[1] or Y.shape[1]!=D.shape[1]:raise ValueError('independent source geometry panels')
    G=X.T@X;scale=max(float(np.trace(G))/G.shape[0],1e-12);mat=X.T@Y;models={};scores={}
    for l in (.001,.01,.1,1.):
        w=np.linalg.solve(G+l*scale*np.eye(len(G)),mat);name=f'ridge:{l}';models[name]=w;scores[name]=quality(unit_rows(C@w),D)
    for k in (4,16,64):
        if k<=len(X):name=f'neighbors:{k}';models[name]=k;scores[name]=quality(neighbors(X,Y,C,k),D)
    ridge=max((k for k in scores if k.startswith('ridge:')),key=lambda k:(scores[k]['contrast'],scores[k]['cosine'],k));near=max((k for k in scores if k.startswith('neighbors:')),key=lambda k:(scores[k]['contrast'],scores[k]['cosine'],k));return X,Y,models[ridge],models[near],dict(ridge=ridge,neighbors=near,cal=scores)
@dataclass(frozen=True,eq=False)
class InferredSemanticGeometry:
    model_pin:str
    corpus_pin:str
    lexical_pin:object
    path_pin:str
    cue_pin:str
    raw_field:np.ndarray
    ridge_field:np.ndarray
    neighbor_field:np.ndarray
    inferred:bool=True
    execution_permitted:bool=False
class SemanticGeometryAlignment:
    def __init__(self,field_owner,fit,cal,*,expected_lexical,expected_paths):
        if type(field_owner)is not LexicalHierarchyField:raise ValueError('current lexical hierarchy authority')
        a=field_owner.authority;self._authority=a;self._lexical=expected_lexical;self._paths=expected_paths;self._base=a.lexical.base
        def rows(samples):
            X=[];Y=[];ids=[];proof=[]
            for cue,r in samples:
                if r is None or not field_owner.verify(r,cue,(),expected_lexical=expected_lexical,expected_paths=expected_paths):raise ValueError('current verified training geometry required')
                q=self._base.admit_prepared(cue,expected_pin=expected_lexical.context)
                if q is None or q!=r.lexical.lexical_receipt:raise ValueError('corpus source mismatch')
                x=self._base.resolve_prefix_prepared(q,cue,self._base.projection_width(),expected_pin=expected_lexical.context)
                if x is None:raise ValueError('current corpus field required')
                X.append(x);Y.append(r.field);ids.append(q.row);proof.append((q.row,q.field_pin,r.field_pin))
            if len(set(ids))!=len(ids):raise ValueError('unique training cue rows')
            return np.stack(X),np.stack(Y),set(ids),proof
        with a.lexical._lock,self._base._lock,a.paths._lock:
            X,Y,fi,fp=rows(fit);C,D,ci,cp=rows(cal)
            if fi&ci:raise ValueError('FIT/CAL cue overlap')
            self.X,self.Y,self.W,self.k,self.cal=fit_alignment(X,Y,C,D);self._train=fi|ci;self.X=frozen(self.X);self.Y=frozen(self.Y);self.W=frozen(self.W);self.pin=sha256(repr((expected_lexical,expected_paths,fp,cp,digest_array(self.W),self.k)).encode()).hexdigest()
    def predict(self,cue,*,expected_lexical,expected_paths):
        a=self._authority
        with a.lexical._lock,self._base._lock,a.paths._lock:
            if expected_lexical!=self._lexical or expected_paths!=self._paths or not a.lexical.current(expected_lexical) or a.paths.pin()!=expected_paths:return None
            q=self._base.admit_prepared(cue,expected_pin=expected_lexical.context)
            if q is None or q.row in self._train:return None
            f=self._base.resolve_prefix_prepared(q,cue,self._base.projection_width(),expected_pin=expected_lexical.context)
            if f is None:return None
            x=unit_rows(f[None,:]);ridge=unit_rows(x@self.W)[0];near=neighbors(self.X,self.Y,x,self.k)[0]
            if np.linalg.norm(ridge)<1e-12 or np.linalg.norm(near)<1e-12:return None
            return InferredSemanticGeometry(self.pin,expected_lexical.context,expected_lexical,expected_paths,q.cue_pin,frozen(x[0]),frozen(ridge),frozen(near))
