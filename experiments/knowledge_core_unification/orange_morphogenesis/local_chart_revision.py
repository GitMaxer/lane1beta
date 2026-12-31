"""M30: independently calibrated raw local charts (not globally orthogonal).
Unlike residual atoms, a new direction's numeric value uses only its own raw
observations. Prior charts are novelty comparators, not subtraction parents.
Single dominant effect per raw acquisition batch; multi-effect mixtures are
outside the contract. Source-local revoke, exact protected aliases.
"""
from dataclasses import dataclass,replace
import numpy as np
from .revision_intervention import Owner,Pair,Axis,Alias,_issue
from .intervention_geometry import _pin,_key,Observation
from .lowrank_intervention import _stats


def _aligned_stats(x,v):
    p=x@v;aligned=x*np.where(p<0,-1.,1.)[:,None];mean=aligned.mean(0);e=aligned-mean
    eig=np.linalg.eigvalsh(e@e.T)[1:];lo=float(np.median(eig[:-1]));ratio=float(eig[-1])/max(lo,1e-18)
    variance=float((e*e).sum()/(len(x)*(len(x)-1)))
    return mean,ratio,variance


def _error(mean,pred,noise):return np.sqrt(max(float(np.sum((mean-pred)**2))-noise,0.))

@dataclass(frozen=True)
class LocalChartOwner(Owner):
    def digest(self):return _pin(('source-local-chart.v1',super().digest()))
    def acquire(self,fit,cal,*,expected_digest):
        self._verify(expected_digest);fr,cr=tuple(fit),tuple(cal)
        if min(len(fr),len(cr))<8:raise ValueError('independent geometry groups')
        inv=self._append(fr+cr,Pair);X=np.asarray([r.delta() for r in fr]);Y=np.asarray([r.delta() for r in cr]);_,s,vt=np.linalg.svd(X,full_matrices=False)
        axes=list(self.axes)
        if len(axes)<64 and s[0]>.03 and (len(s)==1 or s[0]>2.5*s[1]):
            v=vt[0];fm,ratio,fn=_aligned_stats(X,v);cm,cratio,cn=_aligned_stats(Y,v);norm=float(np.linalg.norm(fm));csize=float(np.linalg.norm(cm))
            if norm>3*np.sqrt(max(fn,1e-18)) and csize>3*np.sqrt(max(cn,1e-18)) and max(ratio,cratio)<=2.2:
                v=fm/norm;pred=v*float(cm@v);error=_error(cm,pred,cn)
                active=self.active_axes();best_old=min((_error(cm,np.asarray(a.direction)*float(cm@np.asarray(a.direction)),cn) for a in active),default=float('inf'))
                # CAL independent of FIT: novelty must improve full vector
                # residual over every old raw comparator, not only cosine.
                if error<=.12*csize and best_old-error>.10*csize:
                    axes.append(Axis(tuple(map(float,v)),tuple(sorted(r.digest() for r in fr+cr))))
        return _issue(replace(self,axes=tuple(axes),inventory=inv,epoch=self.epoch+1))
    def bind(self,key,fit,cal,*,expected_digest,correction=False):
        self._verify(expected_digest);_key(key);fr,cr=tuple(fit),tuple(cal)
        if type(correction)is not bool or min(len(fr),len(cr))<4:raise ValueError('independent alias groups')
        if any(type(r)is not Observation or r.key!=key for r in fr+cr):raise ValueError('source mismatch')
        inv=self._append(fr+cr,Observation)
        if any(a.key==key for a in self.aliases) and not correction:raise ValueError('explicit correction')
        aliases=[a for a in self.aliases if a.key!=key];axes=self.active_axes()
        if axes:
            fm,ratio,_,fn=_stats(fr);cm,cratio,_,cn=_stats(cr);size=float(np.linalg.norm(fm))
            if max(ratio,cratio)<=2.2 and size>3*np.sqrt(max(fn,1e-18)) and np.linalg.norm(cm)>3*np.sqrt(max(cn,1e-18)):
                mat=np.asarray([a.direction for a in axes]);coef=mat@fm;pred=coef[:,None]*mat;fit_err=np.linalg.norm(pred-fm,axis=1);i=int(np.argmin(fit_err));errors=np.asarray([_error(cm,v,cn) for v in pred]);rivals=np.delete(errors,i);margin=float(np.min(rivals)-errors[i]) if len(rivals) else float('inf')
                if abs(coef[i])>.015 and errors[i]<=.12*size and margin>.08*size:
                    aliases.append(Alias(key,axes[i].identity,1 if coef[i]>0 else -1,float(abs(coef[i])),tuple(sorted(r.digest() for r in fr+cr))))
        return _issue(replace(self,aliases=tuple(sorted(aliases,key=lambda b:b.key)),inventory=inv,epoch=self.epoch+1))
