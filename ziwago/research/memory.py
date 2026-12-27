"""Deep Research V A-D: read-only proposals and isolated memory oracles."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import math
import numpy as np


def array(value, ndim, name):
    a = np.asarray(value)
    if a.ndim != ndim or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError(f'{name} must be finite real {ndim}D array')
    a = a.astype(np.float64, copy=True)
    if not np.isfinite(a).all():
        raise ValueError(f'{name} overflows float64')
    return a


def scalar(value, name, lo=None, hi=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f'invalid {name}')
    v = float(value)
    if not math.isfinite(v) or (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ValueError(f'invalid {name}')
    return v


def digest(value):
    a = np.ascontiguousarray(value, dtype='<f8')
    return hashlib.sha256(str(a.shape).encode()+b':'+a.tobytes()).hexdigest()


def _simplex(v):
    ordered = np.sort(v)[::-1]
    offsets = (np.cumsum(ordered)-1)/np.arange(1,len(v)+1)
    return np.maximum(v-offsets[np.flatnonzero(ordered>offsets)[-1]],0)


def provenance_fusion(cues, covariance, ancestry, *, shrinkage=.05, iterations=2000):
    """Conservative transitive ancestry clustering, then nonnegative GLS.

    Covariance must be calibrated residuals from disjoint families, not gold
    for the current query or cue cosine. Missing provenance abstains.
    """
    x,sigma=array(cues,2,'cues'),array(covariance,2,'covariance')
    n=len(x)
    if not n or not x.shape[1] or sigma.shape!=(n,n) or len(ancestry)!=n:
        raise ValueError('incompatible source geometry')
    shrinkage=scalar(shrinkage,'shrinkage',0,1)
    if type(iterations) is not int or iterations<1: raise ValueError('invalid iterations')
    if not np.allclose(sigma,sigma.T,atol=1e-10,rtol=0): raise ValueError('asymmetric covariance')
    ev=np.linalg.eigvalsh(sigma)
    if ev[0]<-1e-10*max(1.,abs(ev[-1])): raise ValueError('non-PSD covariance')
    groups=[]
    for i,ids in enumerate(ancestry):
        if not isinstance(ids,(set,frozenset,list,tuple)) or not ids or any(not isinstance(v,str) or not v for v in ids):
            return {'status':'unverified_ancestry','weights':None,'cue':None,'execution_permitted':False}
        ids=set(ids)
        touching=[(members,ancestors) for members,ancestors in groups if ids&ancestors]
        members=[i]
        for group,ancestors in touching:
            groups.remove((group,ancestors)); members.extend(group); ids|=ancestors
        groups.append((sorted(members),ids))
    groups.sort(key=lambda t:t[0][0])
    t=np.zeros((len(groups),n))
    for j,(members,_) in enumerate(groups): t[j,members]=1/len(members)
    reduced=t@sigma@t.T
    reduced=(1-shrinkage)*reduced+shrinkage*np.diag(np.diag(reduced))
    lip=max(float(np.linalg.eigvalsh(reduced)[-1]),1e-12)
    w=np.full(len(groups),1/len(groups)); converged=False
    for _ in range(iterations):
        new=_simplex(w-(reduced@w)/lip)
        if np.max(np.abs(w-new))<=1e-12:
            w,converged=new,True; break
        w=new
    weights=t.T@w; cue=weights@x; variance=float(weights@sigma@weights)
    if not np.isfinite(cue).all() or not math.isfinite(variance): raise ValueError('nonfinite proposal')
    return {'status':'shadow_proposal' if converged else 'iteration_limit',
            'weights':weights,'cue':cue,'groups':[m for m,_ in groups],
            'variance':variance,'converged':converged,'execution_permitted':False}


def _association(W,key,target,protected):
    w,k,v,a=array(W,2,'W'),array(key,1,'key'),array(target,1,'target'),array(protected,2,'protected')
    n=k.size
    if n<2 or w.shape!=(n,n) or v.shape!=(n,) or a.shape[1]!=n or np.any(np.diag(w)!=0) or np.any(np.abs(w)>1):
        raise ValueError('association geometry or native diagonal/box violated')
    return w,k,v,a


def constrained_ca3_delta(W,key,target,protected,*,min_novelty=1e-8,max_delta_norm=math.inf,tolerance=1e-8):
    """Minimum-norm per-row projection; fail atomically on clip/novelty."""
    w,k,v,a=_association(W,key,target,protected); n=k.size
    min_novelty=scalar(min_novelty,'min_novelty',0,1)
    tolerance=scalar(tolerance,'tolerance',np.finfo(float).eps)
    if max_delta_norm!=math.inf: max_delta_norm=scalar(max_delta_norm,'max_delta_norm',0)
    residual=v-w@k; delta=np.zeros_like(w); novelty=np.zeros(n); blocked=[]
    for i in range(n):
        mask=np.arange(n)!=i; row=k[mask]; u=row.copy()
        if len(a):
            _,s,vh=np.linalg.svd(a[:,mask],full_matrices=False)
            if s.size:
                basis=vh[s>max(a.shape)*np.finfo(float).eps*s[0]]
                u-=basis.T@(basis@u)
        energy=float(row@row); den=float(u@u)
        novelty[i]=den/energy if energy else 0
        if abs(residual[i])<=tolerance: continue
        if energy==0 or den<=tolerance**2 or novelty[i]<min_novelty:
            blocked.append(i); continue
        delta[i,mask]=residual[i]*u/den
    c=w+delta
    err=float(np.max(np.abs(c@k-v)))
    spill=float(np.max(np.abs(delta@a.T))) if len(a) else 0.
    norm=float(np.linalg.norm(delta))
    finite=bool(np.isfinite(c).all() and all(map(math.isfinite,(err,spill,norm))))
    reasons=[]
    if blocked: reasons.append('unresolvable_or_low_novelty')
    if not finite: reasons.append('nonfinite')
    if np.any(np.abs(c)>1): reasons.append('box_violation')
    if norm>max_delta_norm: reasons.append('delta_budget')
    if err>tolerance or spill>tolerance: reasons.append('residual_or_spill')
    return {'admitted_in_reference':not reasons,'reasons':reasons,'blocked_rows':blocked,'novelty':novelty,
            'edit_max_error':err,'protected_max_spill':spill,'delta_norm':norm,
            'candidate':c if finite else None,'before_sha256':digest(w),
            'candidate_sha256':digest(c) if finite else None,'execution_permitted':False}


def bounded_ca3_delta(W,key,target,protected,*,anchor_penalty=1.,ridge=1e-3,iterations=1000):
    """Projected gradient soft alternative, not exact retention."""
    w,k,v,a=_association(W,key,target,protected); n=k.size
    anchor_penalty=scalar(anchor_penalty,'anchor_penalty',0)
    ridge=scalar(ridge,'ridge',np.finfo(float).eps)
    if type(iterations) is not int or iterations<1: raise ValueError('invalid iterations')
    rhs=np.outer(v-w@k,k); h=np.outer(k,k)+anchor_penalty*(a.T@a)+ridge*np.eye(n)
    lip=float(np.linalg.eigvalsh(h)[-1]); d=np.zeros_like(w)
    for _ in range(iterations):
        d=np.clip(d-(d@h-rhs)/lip,-1-w,1-w); np.fill_diagonal(d,0)
    c=w+d
    if not np.isfinite(c).all(): raise ValueError('nonfinite proposal')
    return {'candidate':c,'edit_max_error':float(np.max(np.abs(c@k-v))),
            'protected_max_spill':float(np.max(np.abs(d@a.T))) if len(a) else 0.,
            'delta_norm':float(np.linalg.norm(d)),'execution_permitted':False}


@dataclass(frozen=True)
class EpisodeVersion:
    semantic_key: tuple[str,str,str]
    version_id: str
    episode_id: str
    source_id: str
    valid_from: int
    valid_to: int | None
    recorded_at: int
    supersedes: str | None=None

    def __post_init__(self):
        if not isinstance(self.semantic_key,tuple) or len(self.semantic_key)!=3 or any(not isinstance(x,str) or not x for x in self.semantic_key):
            raise ValueError('directed semantic key required')
        for field in ('version_id','episode_id','source_id'):
            if not isinstance(getattr(self,field),str) or not getattr(self,field): raise ValueError(f'invalid {field}')
        if type(self.valid_from) is not int or type(self.recorded_at) is not int or (self.valid_to is not None and (type(self.valid_to) is not int or self.valid_to<=self.valid_from)):
            raise ValueError('invalid bitemporal interval')
        if self.supersedes is not None and (not isinstance(self.supersedes,str) or not self.supersedes): raise ValueError('invalid supersedes')


class VersionLedger:
    """Metadata-only oracle; no fact value or answer text."""
    def __init__(self): self._rows={}
    def append(self,row):
        if not isinstance(row,EpisodeVersion) or row.version_id in self._rows: raise ValueError('invalid or duplicate version')
        if row.supersedes is not None:
            prior=self._rows.get(row.supersedes)
            if prior is None or prior.semantic_key!=row.semantic_key or prior.recorded_at>=row.recorded_at:
                raise ValueError('invalid supersession receipt')
        self._rows[row.version_id]=row

    def lookup(self,semantic_key,*,valid_at,known_at):
        if type(valid_at) is not int or type(known_at) is not int: raise ValueError('integer valid and knowledge clocks required')
        active={r.version_id:r for r in self._rows.values() if r.semantic_key==semantic_key and r.recorded_at<=known_at and r.valid_from<=valid_at and (r.valid_to is None or valid_at<r.valid_to)}
        hidden=set()
        for row in active.values():
            ancestor=row.supersedes
            while ancestor is not None:
                hidden.add(ancestor); ancestor=self._rows[ancestor].supersedes
        rows=sorted((r for i,r in active.items() if i not in hidden),key=lambda r:r.version_id)
        return {'status':'unknown' if not rows else 'current' if len(rows)==1 else 'contested',
                'episode_ids':tuple(r.episode_id for r in rows),'version_ids':tuple(r.version_id for r in rows),'execution_permitted':False}


def dual_address_scores(semantic_refs,identity_refs,semantic_query,identity_query,*,semantic_gain=.5):
    semantic_gain=scalar(semantic_gain,'semantic_gain',0,1)
    s,i,q,r=array(semantic_refs,2,'semantic_refs'),array(identity_refs,2,'identity_refs'),array(semantic_query,1,'semantic_query'),array(identity_query,1,'identity_query')
    if len(s)!=len(i) or not len(s) or s.shape[1]!=len(q) or i.shape[1]!=len(r): raise ValueError('address geometry mismatch')
    def cos(m,x):
        norms=np.linalg.norm(m,axis=1)*np.linalg.norm(x)
        if np.any(norms<=0) or not np.isfinite(norms).all(): raise ValueError('unobservable address')
        return (m@x)/norms
    a,b=cos(s,q),cos(i,r)
    return {'semantic':a,'identity':b,'combined':semantic_gain*a+(1-semantic_gain)*b,'execution_permitted':False}


class RetractableRidge:
    """Isolated transactional ledger, not a live CA3 owner.

    Rebuilds small sufficient statistics from immutable active receipts to
    avoid downdate drift. Rank-one factor update is a later optimization.
    """
    def __init__(self,width,*,ridge=.1,max_receipts=512,max_receipt_ids=4096):
        if (type(width) is not int or width<2 or type(max_receipts) is not int or max_receipts<1
                or type(max_receipt_ids) is not int or max_receipt_ids<max_receipts):
            raise ValueError('invalid capacity')
        self.width=width; self.ridge=scalar(ridge,'ridge',np.finfo(float).eps)
        self.max_receipts=max_receipts; self.max_receipt_ids=max_receipt_ids
        self._active={}; self._used=set()
        self._c=self.ridge*np.eye(width); self._m=np.zeros((width,width))

    def transact(self,receipt_id,*,remove=None,key=None,value=None,weight=1.):
        if not isinstance(receipt_id,str) or not receipt_id or receipt_id in self._used: raise ValueError('invalid or consumed receipt')
        if len(self._used)>=self.max_receipt_ids: raise ValueError('receipt history capacity exceeded')
        active=dict(self._active)
        if remove is not None:
            if remove not in active: raise ValueError('unknown or retracted receipt')
            del active[remove]
        if (key is None)!=(value is None) or (key is None and remove is None): raise ValueError('empty or partial transaction')
        if key is not None:
            k,v=array(key,1,'key'),array(value,1,'value'); a=scalar(weight,'weight',np.finfo(float).eps)
            if k.shape!=(self.width,) or v.shape!=k.shape or not np.any(k): raise ValueError('invalid receipt geometry')
            active[receipt_id]=(k,v,a)
        if len(active)>self.max_receipts: raise ValueError('receipt capacity exceeded')
        c=self.ridge*np.eye(self.width); m=np.zeros_like(c)
        for ident in sorted(active):
            k,v,a=active[ident]; c+=a*np.outer(k,k); m+=a*np.outer(v,k)
        if not np.isfinite(c).all() or not np.isfinite(m).all(): raise ValueError('nonfinite statistics')
        np.linalg.cholesky(c)
        before=self.snapshot_digest()
        self._active,self._c,self._m=active,c,m; self._used.add(receipt_id)
        return {'before_sha256':before,'after_sha256':self.snapshot_digest(),'active_count':len(active),'execution_permitted':False}

    def state_dict(self):
        return {'schema':'ziwago.research.retractable_ridge.v1','width':self.width,'ridge':self.ridge,
                'max_receipts':self.max_receipts,'max_receipt_ids':self.max_receipt_ids,
                'used':sorted(self._used),'active':[
                    {'id':ident,'key':k.tolist(),'value':v.tolist(),'weight':a}
                    for ident,(k,v,a) in sorted(self._active.items())],
                'statistics_sha256':self.snapshot_digest()}

    @classmethod
    def from_state_dict(cls,state):
        if not isinstance(state,dict) or state.get('schema')!='ziwago.research.retractable_ridge.v1':
            raise ValueError('invalid ridge snapshot')
        out=cls(state['width'],ridge=state['ridge'],max_receipts=state['max_receipts'],
                max_receipt_ids=state['max_receipt_ids'])
        used=state.get('used'); active=state.get('active')
        if (not isinstance(used,list) or not isinstance(active,list)
                or len(used)>out.max_receipt_ids or len(active)>out.max_receipts
                or any(not isinstance(i,str) or not i for i in used)
                or len(set(used))!=len(used)):
            raise ValueError('invalid receipt snapshot')
        for r in active:
            if not isinstance(r,dict) or r.get('id') not in used: raise ValueError('unbound active receipt')
            out.transact(r['id'],key=r['key'],value=r['value'],weight=r['weight'])
        if out.snapshot_digest()!=state.get('statistics_sha256'):
            raise ValueError('statistics digest mismatch')
        out._used=set(used)
        return out

    def statistics(self): return self._c.copy(),self._m.copy()
    def snapshot_digest(self): return digest(np.stack((self._c,self._m)))
    def solve(self,*,zero_diagonal=True):
        if not zero_diagonal: return np.linalg.solve(self._c,self._m.T).T
        out=np.zeros_like(self._m)
        for i in range(self.width):
            keep=np.arange(self.width)!=i
            out[i,keep]=np.linalg.solve(self._c[np.ix_(keep,keep)],self._m[i,keep])
        return out
