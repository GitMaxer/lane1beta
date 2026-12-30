"""Detached real hyperdimensional residual operators; no factual or native authority.

Theta is a frozen residual subspace learned on separate calibration witnesses.
M is the source-qualified, mutable projected regression for each context/role.
The model is linear on the shared subspace, identity on its complement, and
must pass new validation after a data change. It is not a universal operator.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np


def freeze(a):
    a=np.ascontiguousarray(a,dtype='<f8')
    return np.frombuffer(a.tobytes(),dtype='<f8').reshape(a.shape)


def hashparts(*parts):
    h=sha256()
    for part in parts:
        b=part.tobytes() if isinstance(part,np.ndarray) else repr(part).encode()
        h.update(len(b).to_bytes(8,'little'))
        h.update(b)
    return h.hexdigest()


def name(v):
    if type(v) is not str or not v or len(v)>256:
        raise ValueError('bounded string identity required')
    return v


def vector(x,width):
    x=np.asarray(x)
    if x.shape!=(width,) or x.dtype.kind not in 'iuf' or not np.isfinite(x).all():
        raise ValueError('finite real vector of exact width required')
    x=x.astype(np.float64)
    if np.max(np.abs(x))>1.e6:
        raise ValueError('vector outside bounded numeric envelope')
    return freeze(x)


@dataclass(frozen=True)
class Pair:
    context:str
    role:str
    group:str
    source:str
    revision:int
    x:np.ndarray
    y:np.ndarray
    origin:str='external'

    @property
    def pin(self):
        return hashparts('residual-pair.v1',self.context,self.role,self.group,
                         self.source,self.revision,self.origin,self.x,self.y)

    @property
    def cue_pin(self):
        return hashparts(self.x)

    @property
    def content_pin(self):
        return hashparts(self.x,self.y)


def canonical(p,width):
    if type(p) is not Pair or p.origin!='external':
        raise ValueError('declared external witness required')
    for s in (p.context,p.role,p.group,p.source): name(s)
    if type(p.revision) is not int or not 0<=p.revision<=2**53-1:
        raise ValueError('safe integer revision required')
    return Pair(p.context,p.role,p.group,p.source,p.revision,
                vector(p.x,width),vector(p.y,width),p.origin)


@dataclass(frozen=True,eq=False)
class Theta:
    width:int
    basis:np.ndarray
    groups:tuple
    sources:tuple
    cue_pins:tuple

    def __post_init__(self):
        if type(self.width) is not int or self.width not in (256,512):
            raise ValueError('exact real working width')
        u=np.asarray(self.basis)
        if (u.ndim!=2 or u.shape[0]!=self.width or not 1<=u.shape[1]<=32
                or u.dtype.kind not in 'iuf' or not np.isfinite(u).all()
                or np.max(np.abs(u.astype(np.float64)))>1.+1e-10):
            raise ValueError('real orthonormal residual basis')
        u=u.astype(np.float64)
        if not np.allclose(u.T@u,np.eye(u.shape[1]),atol=1e-10,rtol=0):
            raise ValueError('real orthonormal residual basis')
        object.__setattr__(self,'basis',freeze(u))
        for field in ('groups','sources','cue_pins'):
            vals=tuple(getattr(self,field))
            if len(vals)!=len(set(vals)):
                raise ValueError('duplicate calibration receipt')
            for v in vals: name(v)
            object.__setattr__(self,field,tuple(sorted(vals)))
        if not len(self.groups)==len(self.sources)==len(self.cue_pins) or len(self.groups)<self.rank+1:
            raise ValueError('basis requires disjoint calibration pairs')

    @property
    def rank(self): return self.basis.shape[1]

    @property
    def pin(self):
        return hashparts('residual-theta.v1',self.width,self.basis,
                         self.groups,self.sources,self.cue_pins)


def learn_theta(width,rank,pairs):
    if type(width) is not int or width not in (256,512) or type(rank) is not int or not 1<=rank<=32:
        raise ValueError('fixed supported width/rank required')
    if type(pairs) not in (tuple,list) or not rank+1<=len(pairs)<=4096:
        raise ValueError('bounded calibration rows required')
    rows=tuple(canonical(p,width) for p in pairs)
    groups=tuple(p.group for p in rows); sources=tuple(p.source for p in rows)
    cue_pins=tuple(p.cue_pin for p in rows)
    if any(len(set(v))!=len(rows) for v in (groups,sources,cue_pins)):
        raise ValueError('basis calibration must be source/group/cue-disjoint')
    rows=sorted(rows,key=lambda p:p.pin)
    delta=np.stack([p.y-p.x for p in rows])
    _,s,v=np.linalg.svd(delta,full_matrices=False)
    if s[0]<=1e-12 or s[rank-1]<=s[0]*1e-6:
        raise ValueError('residual basis rank unsupported')
    u=v[:rank].T.copy()
    # Deterministic signs; a degenerate subspace is identified by its pin.
    for i in range(rank):
        if u[np.argmax(np.abs(u[:,i])),i]<0: u[:,i]*=-1
    return Theta(width,u,groups,sources,cue_pins)


@dataclass(frozen=True,eq=False)
class Certificate:
    memory_pin:str
    theta_pin:str
    matrix:np.ndarray
    inv_gram:np.ndarray
    fit_n:int
    validation_n:int
    fit_relative:float
    validation_relative:float
    worst_relative:float
    max_norm:float
    max_leverage:float
    passed:bool


@dataclass(frozen=True,eq=False)
class Read:
    status:str
    vector:np.ndarray|None
    theta_pin:str
    memory_pin:str
    cue_origin:str
    support:int
    execution_permitted:bool=False

    @property
    def witnessed(self): return None


class Memory:
    """One writer; numerical prediction only. All source labels are declarations."""
    def __init__(self,theta):
        if type(theta) is not Theta: raise TypeError('exact Theta required')
        self._theta=theta
        self._theta_pin=theta.pin
        self._active_by_key={}
        self._revoked_by_key={}
        self._pin_by_key={}
        self._events={}
        self._revoked=set()
        self._cert={}
        self._fit_groups=set()
        self._fit_sources=set()
        self._fit_cues=set()
        self._valid_groups=set()
        self._valid_sources=set()
        self._valid_cues=set()
        self._latest={}
        self._group_owner={}
        self._source_owner={}

    @property
    def theta(self): return self._theta

    def active(self,context,role):
        return tuple(self._events[p] for p in sorted(self._active_by_key.get((context,role),())))

    def _refresh_pin(self,key):
        # The same ordered canonical event/revocation identities as the
        # exhaustive digest. Only successful mutations call this method.
        self._pin_by_key[key]=hashparts('residual-memory.v1',self._theta_pin,*key,
                            tuple(sorted(self._active_by_key.get(key,()))),
                            tuple(sorted(self._revoked_by_key.get(key,()))))

    def memory_pin(self,context,role):
        key=(context,role)
        known=self._pin_by_key.get(key)
        if known is not None:return known
        return hashparts('residual-memory.v1',self._theta_pin,*key,(),())

    def acquire(self,pair):
        p=canonical(pair,self.theta.width)
        key=(p.context,p.role); sk=key+(p.source,)
        if len(self._events)>=4096: return None
        if (p.group in self.theta.groups or p.source in self.theta.sources or
                p.cue_pin in self.theta.cue_pins or p.group in self._valid_groups or
                p.source in self._valid_sources or p.cue_pin in self._valid_cues):
            return None
        old=self._latest.get(sk)
        if old is not None:
            op=self._events[old]
            if old not in self._revoked or p.revision<=op.revision or p.group!=op.group:
                return None
        # A group cannot be recycled under a different source. Sources/groups
        # also cannot move to another context/role under an independent label.
        if (self._group_owner.get(p.group,sk)!=sk or
                self._source_owner.get(p.source,sk)!=sk):
            return None
        current=self.active(*key)
        if p.pin in self._events or any(q.content_pin==p.content_pin or q.cue_pin==p.cue_pin for q in current):
            return None
        self._events[p.pin]=p
        self._active_by_key.setdefault(key,set()).add(p.pin)
        self._refresh_pin(key)
        self._latest[sk]=p.pin
        self._group_owner[p.group]=sk
        self._source_owner[p.source]=sk
        self._fit_groups.add(p.group);self._fit_sources.add(p.source);self._fit_cues.add(p.cue_pin)
        self._cert.pop(key,None)
        return p.pin

    def revoke(self,pin):
        if pin not in self._events or pin in self._revoked: return False
        p=self._events[pin];self._revoked.add(pin);key=(p.context,p.role)
        self._active_by_key[key].remove(pin)
        self._revoked_by_key.setdefault(key,set()).add(pin)
        self._refresh_pin(key)
        self._cert.pop(key,None)
        return True

    def _fit(self,rows):
        u=self.theta.basis; r=self.theta.rank
        x=np.stack([p.x for p in rows]);y=np.stack([p.y for p in rows]);a=x@u
        gram=a.T@a
        e=np.linalg.eigvalsh(gram)
        if e[-1]<=1e-12 or e[0]<=e[-1]*1e-6: return None
        cross=a.T@((y-x)@u)
        reg=gram+1e-8*np.eye(r)
        return np.linalg.solve(reg,cross),np.linalg.inv(reg),x,y

    def certify(self,context,role,pairs):
        key=(name(context),name(role))
        self._cert.pop(key,None) # failed revalidation cannot keep stale admission
        rows=self.active(*key)
        if len(rows)<max(8,2*self.theta.rank): return None
        if type(pairs) not in (tuple,list) or not max(8,self.theta.rank+1)<=len(pairs)<=4096: return None
        val=tuple(canonical(p,self.theta.width) for p in pairs)
        if any((p.context,p.role)!=key for p in val): return None
        groups={p.group for p in val};sources={p.source for p in val};cues={p.cue_pin for p in val}
        if (len(groups)!=len(val) or len(sources)!=len(val) or len(cues)!=len(val)
                or groups&(set(self.theta.groups)|self._fit_groups)
                or sources&(set(self.theta.sources)|self._fit_sources)
                or cues&(set(self.theta.cue_pins)|self._fit_cues)):
            return None
        self._valid_groups.update(groups);self._valid_sources.update(sources);self._valid_cues.update(cues)
        fit=self._fit(rows)
        if fit is None:return None
        m,ig,x,y=fit;u=self.theta.basis
        vx=np.stack([p.x for p in val]);vy=np.stack([p.y for p in val])
        def errors(a,b):
            target=b-a; pred=((a@u)@m)@u.T
            num=np.square(pred-target).sum(1)
            den=np.square(target).sum(1)
            base=float(den.sum())
            if base<=1e-12:return float('inf'),float('inf')
            worst=float(np.max(num/np.maximum(den,1e-8*np.square(a).sum(1)+1e-15)))
            return float(num.sum()/base),worst
        ferr,fworst=errors(x,y);verr,vworst=errors(vx,vy)
        allx=np.concatenate((x,vx),axis=0);a=allx@u
        leverage=np.sum((a@ig)*a,axis=1)
        max_norm=float(np.max(np.linalg.norm(allx,axis=1))*1.25)
        max_leverage=float(max(np.max(leverage)*1.5,1e-12))
        passed=bool(ferr<=.1 and verr<=.1 and max(fworst,vworst)<=.4)
        cert=Certificate(self.memory_pin(*key),self._theta_pin,freeze(m),freeze(ig),
                         len(rows),len(val),ferr,verr,max(fworst,vworst),
                         max_norm,max_leverage,passed)
        if passed: self._cert[key]=cert
        return cert

    def read(self,x,context,role,*,cue_origin='observed'):
        q=vector(x,self.theta.width);key=(name(context),name(role))
        if cue_origin not in ('observed','inferred'):raise ValueError('cue origin')
        p=self.memory_pin(*key);cert=self._cert.get(key)
        if cert is None or cert.memory_pin!=p or cert.theta_pin!=self._theta_pin:
            return Read('unqualified',None,self._theta_pin,p,cue_origin,0)
        a=q@self.theta.basis;lev=float((a@cert.inv_gram)@a)
        if np.linalg.norm(q)>cert.max_norm or lev>cert.max_leverage:
            return Read('outside_support',None,self._theta_pin,p,cue_origin,cert.fit_n)
        y=q+(a@cert.matrix)@self.theta.basis.T
        try: y=vector(y,self.theta.width)
        except ValueError:
            return Read('outside_numeric',None,self._theta_pin,p,cue_origin,cert.fit_n)
        return Read('inferred',y,self._theta_pin,p,cue_origin,cert.fit_n)

    def compose(self,x,context,roles):
        trace=[]
        for i,role in enumerate(roles):
            r=self.read(x,context,role,cue_origin='observed' if i==0 else 'inferred')
            trace.append(r)
            if r.vector is None:break
            x=r.vector
        return tuple(trace)

    def accounting(self):
        return {'theta_numeric_bytes':self.theta.basis.nbytes,
                'active_witness_numeric_bytes':sum(p.x.nbytes+p.y.nbytes for k,p in self._events.items() if k not in self._revoked),
                'historical_witness_numeric_bytes':sum(p.x.nbytes+p.y.nbytes for p in self._events.values()),
                'cert_numeric_bytes':sum(c.matrix.nbytes+c.inv_gram.nbytes for c in self._cert.values()),
                'source_metadata_not_counted':True}
