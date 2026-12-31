"""Anonymous transition directions: candidate roles, never semantic labels."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .intrinsic import Evidence,partition,upper_binomial
from .semantic_atlas import _sha

@dataclass(frozen=True)
class Transition:
    start:Evidence
    end:Evidence
    def __post_init__(self):
        if self.start.group!=self.end.group or self.start.source==self.end.source:
            raise ValueError("paired distinct observations of same group")
    def vector(self):
        d=np.asarray(self.end.point)-np.asarray(self.start.point)
        norm=np.linalg.norm(d)
        if norm<1e-10:raise ValueError("zero transition")
        return d/norm

def _validate(parts):
    partition(tuple(tuple(e for p in rows for e in (p.start,p.end)) for rows in parts))
    if any(len({p.start.group for p in rows})!=len(rows) for rows in parts):
        raise ValueError("one pair per independent group")

def _vectors(rows):
    return np.stack([p.vector() for p in rows])

def _foil(rows):
    # Deterministic mismatched pair control; may contain legitimate
    # transitions. Count as a conservative protocol-specific false admission.
    vectors=[]
    for i,p in enumerate(rows):
        d=np.asarray(rows[i^1].end.point)-np.asarray(p.start.point)
        n=np.linalg.norm(d);vectors.append(d/n if n>1e-10 else np.zeros(64))
    return np.stack(vectors)

def _cluster(x,k):
    centers=[x[0]]
    for _ in range(k-1):centers.append(x[np.argmin(np.max(x@np.stack(centers).T,axis=1))])
    c=np.stack(centers)
    for _ in range(32):
        labels=np.argmax(x@c.T,axis=1);new=c.copy()
        for i in range(k):
            m=x[labels==i].sum(0);n=np.linalg.norm(m)
            if n>0:new[i]=m/n
        if np.max(np.abs(new-c))<1e-10:break
        c=new
    return c

def _strength(x,c):
    s=np.sort(x@c.T,axis=1)
    return s[:,-1],s[:,-1]-s[:,-2]

def discover(fit,select,cal,held,k=4):
    fit,select,cal,held=map(tuple,(fit,select,cal,held));_validate((fit,select,cal,held))
    if not 2<=k<=8 or min(map(len,(fit,select,cal,held)))<8 or any(len(r)%2 for r in (select,cal,held)):raise ValueError("bounded independent pair support")
    c=_cluster(_vectors(fit),k)
    s,g=_strength(_vectors(select),c);fs,fg=_strength(_foil(select),c)
    candidates=[]
    for t in (.4,.55,.7,.8,.9,.95):
        for margin in (.02,.05,.1,.2):
            a=(s>=t)&(g>=margin);b=(fs>=t)&(fg>=margin)
            candidates.append((-int(b.sum()),int(a.sum()),t,margin))
    _,_,t,margin=max(candidates)
    def score(rows):
        a,b=_strength(_vectors(rows),c);fa,fb=_strength(_foil(rows),c)
        yes=(a>=t)&(b>=margin);wrong=(fa>=t)&(fb>=margin)
        # Two original groups form one independent contrast unit. Both
        # cross-foils share endpoints, so never count them independently.
        admitted=(yes|wrong).reshape(-1,2).any(1)
        errors=wrong.reshape(-1,2).any(1)
        return dict(n=len(rows),true=int(yes.sum()),foil=int(wrong.sum()),
                    contrast_units=len(admitted),admitted_groups=int(admitted.sum()),
                    error_groups=int(errors.sum()),upper95=upper_binomial(int(errors.sum()),int(admitted.sum())))
    cv=score(cal);qualified=cv["admitted_groups"]>=12 and cv["upper95"]<=.25
    # Names are opaque versioned identifiers; neither labels nor target roles
    # are used to learn direction prototypes.
    receipt=_sha([[p.start.source,p.end.source] for rows in (fit,select,cal) for p in rows])
    out=score(held)
    assignments=(np.argmax(_vectors(held)@c.T,axis=1)).tolist()
    return dict(qualified=qualified,calibration=cv,held_raw=out,held_admitted=out["true"] if qualified else 0,
                anonymous_role_ids=[_sha([receipt,i]) for i in range(k)],held_clusters=assignments,
                fit_counts=np.bincount(np.argmax(_vectors(fit)@c.T,axis=1),minlength=k).tolist(),
                threshold=t,margin=margin,scope="anonymous paired direction candidates; not semantic role meanings")
