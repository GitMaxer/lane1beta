"""Compiled small-coordinate prefix products, with all original per-hop gates."""
from dataclasses import dataclass,field
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import vector,freeze,hashparts
from .recurrence import Program,Step,Path

@dataclass(frozen=True,eq=False)
class PrefixProgram:
    original:Program
    prefixes:np.ndarray
    grams:np.ndarray
    radii:np.ndarray
    scales:np.ndarray
    known_steps:tuple
    unique:tuple
    _seal:str=field(default='',init=False,repr=False)

    def fingerprint(self):
        parts=['yellow.prefix.v1',self.original._seal,self.known_steps,
               tuple((r,p,c.memory_pin,c.theta_pin) for r,p,c in self.unique)]
        for a in (self.prefixes,self.grams,self.radii,self.scales):
            parts.extend((a.shape,a.dtype.str,a))
        return hashparts(*parts)

    @classmethod
    def compile(cls,memory,context,roles):
        p=Program.compile(memory,context,roles)
        if p is None:return None
        K=p.K;r=len(K);D=np.zeros((r,r));prefix=[D.copy()];radii=[0.];scales=[1.]
        eps=64*np.finfo(float).eps*(memory.theta.width+r)
        for c,(opnorm,rnorm,_) in zip(p.certs,p.norms,strict=True):
            D=D+(np.eye(r)+D@K)@c.matrix
            prefix.append(D.copy())
            # Bound normalized scale and guard accumulated arithmetic risk; this is
            # an engineering fallback margin, not formal arbitrary BLAS proof.
            radii.append(opnorm*radii[-1]+eps*(scales[-1]+np.linalg.norm(D,2))*(1+rnorm)**2)
            scales.append(opnorm*scales[-1])
        known=tuple(Step('inferred',pin,p.theta_pin,'observed' if i==0 else 'inferred',c.fit_n)
                    for i,(pin,c) in enumerate(zip(p.pins,p.certs,strict=True)))
        seen=set();unique=[]
        for role,pin,c in zip(p.roles,p.pins,p.certs,strict=True):
            if role not in seen:seen.add(role);unique.append((role,pin,c))
        out=cls(p,freeze(np.stack(prefix)),freeze(np.stack([c.inv_gram for c in p.certs])),
                freeze(radii),freeze(scales),known,tuple(unique))
        object.__setattr__(out,'_seal',out.fingerprint())
        return out if out.current() else None

    def current(self):
        try:
            if not self._seal or self._seal!=self.fingerprint() or not self.original.current():return False
        except (TypeError,ValueError,AttributeError,OverflowError):return False
        m=self.original.owner
        return m._theta_pin==self.original.theta_pin and all(m.memory_pin(self.original.context,r)==p and m._cert.get((self.original.context,r)) is c for r,p,c in self.unique)

    def nbytes(self):return self.prefixes.nbytes+self.grams.nbytes+self.radii.nbytes+self.scales.nbytes

    def run(self,x,*,trace=False):
        p=self.original;m=p.owner
        if not self.current():return Path('stale',None,(),(),'stale')
        q=vector(x,m.theta.width);u=m.theta.basis;K=p.K;a0=q@u;q2=float(q@q);scale=max(1.,np.sqrt(q2))
        def fallback():
            if not self.current():return Path('stale',None,(),(),'stale')
            stock=m.compose(q,p.context,p.roles)
            if not self.current():return Path('stale',None,(),(),'stale')
            return Path(stock[-1].status,stock[-1].vector,tuple(Step(r.status,r.memory_pin,r.theta_pin,r.cue_origin,r.support) for r in stock),tuple(r.vector for r in stock) if trace else (), 'stock_fallback')
        d=np.einsum('r,trk->tk',a0,self.prefixes,optimize=False);a=a0+d@K
        norm2=q2+2*(d@a0)+np.einsum('ti,ij,tj->t',d,K,d,optimize=False)
        lev=np.einsum('ti,tij,tj->t',a[:-1],self.grams,a[:-1],optimize=False)
        if not np.all(np.isfinite(norm2)) or not np.all(np.isfinite(lev)):return fallback()
        eps=64*np.finfo(float).eps*(m.theta.width+m.theta.rank)
        n=np.sqrt(np.maximum(norm2[:-1],0));rad=self.radii*scale;upper=self.scales*scale
        if np.any(norm2[:-1]<=eps*upper[:-1]**2):return fallback()
        rnorm_gate=rad[:-1]+eps*(upper[:-1]+np.linalg.norm(d[:-1],axis=1)+n)
        ignorm=np.array([v[2] for v in p.norms]);lev_gate=ignorm*(2*np.linalg.norm(a[:-1],axis=1)*rnorm_gate+rnorm_gate*rnorm_gate)+eps*np.maximum(1.,np.abs(lev))
        nmax=np.array([c.max_norm for c in p.certs]);lmax=np.array([c.max_leverage for c in p.certs]);
        near=(np.abs(n-nmax)<=np.maximum(rnorm_gate,1e-10*np.maximum(1.,nmax))) | (np.abs(lev-lmax)<=np.maximum(lev_gate,1e-10*np.maximum(1.,lmax)))
        outside=(n>nmax)|(lev>lmax)
        failed=np.flatnonzero(outside);end=int(failed[0]) if len(failed) else len(p.roles)
        if np.any(near[:min(end+1,len(near))]) or np.any(rad[1:end+1]>1e-5) or np.any(upper[1:end+1]+rad[1:end+1]>=1e6):return fallback()
        steps=self.known_steps[:end];frames=()
        if trace:frames=tuple(vector(q+row@u.T,m.theta.width) for row in d[1:end+1])
        if len(failed):
            ss=self.known_steps[end];steps+= (Step('outside_support',ss.memory_pin,ss.theta_pin,ss.origin,ss.support),)
            if trace:frames+=(None,)
            return Path('outside_support',None,steps,frames,'prefix') if self.current() else Path('stale',None,(),(),'stale')
        result=frames[-1] if trace else vector(q+d[-1]@u.T,m.theta.width)
        return Path('inferred',result,steps,frames,'prefix') if self.current() else Path('stale',None,(),(),'stale')
