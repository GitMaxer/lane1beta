"""Detached ordered coefficient recurrence for Wave15A mutable residual operators."""
from dataclasses import dataclass,field
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,vector,name,freeze,hashparts

MAX_PATH=64

@dataclass(frozen=True)
class Step:
    status:str
    memory_pin:str
    theta_pin:str
    origin:str
    support:int

@dataclass(frozen=True,eq=False)
class Path:
    status:str
    vector:np.ndarray|None
    steps:tuple
    trace:tuple
    mode:str
    execution_permitted:bool=False

@dataclass(frozen=True,eq=False)
class Program:
    owner:Memory
    context:str
    roles:tuple
    pins:tuple
    certs:tuple
    K:np.ndarray
    norms:tuple
    theta_pin:str
    _seal:str=field(default='',init=False,repr=False)

    def fingerprint(self):
        return hashparts('yellow.recurrence.v1',self.context,self.roles,self.pins,
                         self.theta_pin,self.norms,self.K.shape,self.K.dtype.str,self.K)

    @classmethod
    def compile(cls,memory,context,roles):
        if type(memory) is not Memory or type(roles) is not tuple or not 1<=len(roles)<=MAX_PATH:raise ValueError('bounded ordered path')
        context=name(context);roles=tuple(map(name,roles));u=memory.theta.basis;K=u.T@u
        eig,V=np.linalg.eigh(K);root=(V*np.sqrt(eig))@V.T
        pins=[];certs=[];norms=[];cache={}
        for role in roles:
            if role not in cache:
                key=(context,role);pin=memory.memory_pin(*key);cert=memory._cert.get(key)
                if cert is None or cert.memory_pin!=pin or cert.theta_pin!=memory._theta_pin or not cert.passed:return None
                # Spectral norm on the occupied subspace (plus unchanged complement).
                norm=max(1.,float(np.linalg.norm(np.eye(len(K))+root@cert.matrix@root,2)))
                cache[role]=(pin,cert,(norm,float(np.linalg.norm(cert.matrix,2)),float(np.linalg.norm(cert.inv_gram,2))))
            pin,cert,n=cache[role];pins.append(pin);certs.append(cert);norms.append(n)
        out=cls(memory,context,roles,tuple(pins),tuple(certs),freeze(K),tuple(norms),memory._theta_pin)
        object.__setattr__(out,'_seal',out.fingerprint())
        return out if out.current() else None

    def current(self):
        try:
            if not self._seal or self._seal!=self.fingerprint():return False
        except (TypeError,ValueError,AttributeError,OverflowError):return False
        m=self.owner
        return m._theta_pin==self.theta_pin and all(m.memory_pin(self.context,r)==p and m._cert.get((self.context,r)) is c for r,p,c in zip(self.roles,self.pins,self.certs,strict=True))

    def run(self,x,*,trace=False):
        if not self.current():return Path('stale',None,(),(),'stale')
        m=self.owner;u=m.theta.basis;K=self.K;q=vector(x,m.theta.width);a0=q@u;d=np.zeros(len(K));q2=float(q@q)
        out=[];frames=[];rad=0.;scale=max(1.,np.sqrt(q2));eps=64*np.finfo(float).eps*(m.theta.width+m.theta.rank)
        def fallback():
            if not self.current():return Path('stale',None,(),(),'stale')
            stock=m.compose(q,self.context,self.roles)
            if not self.current():return Path('stale',None,(),(),'stale')
            return Path(stock[-1].status,stock[-1].vector,tuple(Step(r.status,r.memory_pin,r.theta_pin,r.cue_origin,r.support) for r in stock),tuple(r.vector for r in stock) if trace else (), 'stock_fallback')
        for i,(p,c,norms) in enumerate(zip(self.pins,self.certs,self.norms,strict=True)):
            # Actual real-coordinate recurrence includes the *stored* U^TU.
            a=a0+d@K
            norm2=q2+2*float(a0@d)+float((d@K)@d)
            lev=float((a@c.inv_gram)@a)
            if not np.isfinite(norm2+lev) or norm2<=eps*scale*scale:return fallback()
            n=float(np.sqrt(norm2));opnorm,rnorm,ignorm=norms
            # Conservative empirical gate margin. Any near-boundary path uses the original full solver.
            rnorm_gate=rad+eps*(scale+np.linalg.norm(d)+n)
            lev_gate=ignorm*(2*np.linalg.norm(a)*rnorm_gate+rnorm_gate*rnorm_gate)+eps*max(1.,abs(lev))
            if abs(n-c.max_norm)<=max(rnorm_gate,1e-10*max(1.,c.max_norm)) or abs(lev-c.max_leverage)<=max(lev_gate,1e-10*max(1.,c.max_leverage)):
                return fallback()
            origin='observed' if i==0 else 'inferred'
            if n>c.max_norm or lev>c.max_leverage:
                out.append(Step('outside_support',p,self.theta_pin,origin,c.fit_n))
                if trace:frames.append(None)
                return Path('outside_support',None,tuple(out),tuple(frames),'compact') if self.current() else Path('stale',None,(),(),'stale')
            d=d+a@c.matrix
            rad=opnorm*rad+eps*(scale+np.linalg.norm(d))*(1+rnorm)**2
            scale=max(1.,opnorm*scale)
            # If output could exceed the original component envelope, evaluate stock.
            if not np.isfinite(rad+scale) or rad>1e-5 or scale+rad>=1e6:return fallback()
            out.append(Step('inferred',p,self.theta_pin,origin,c.fit_n))
            if trace:frames.append(vector(q+d@u.T,m.theta.width))
        if not self.current():return Path('stale',None,(),(),'stale')
        result=frames[-1] if trace else vector(q+d@u.T,m.theta.width)
        return Path('inferred',result,tuple(out),tuple(frames),'compact')
