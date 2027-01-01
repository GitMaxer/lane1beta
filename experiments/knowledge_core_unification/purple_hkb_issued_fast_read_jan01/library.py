"""Source-issued library anchored to exact source Issuer identities.

Packed bytes and proof digest unchanged. Library Seal binds exact library
instance; no copy/reseal factory for external bytes. Full digest audit
retained. In-process object capability, not a cryptographic signature.
"""
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter
import numpy as np
from ..hkb.contract import require,encode
from ..purple_hkb_mixed_transfer_jan01.library import Library,ENTRY,payload
from ..purple_hkb_transfer_prior_jan01.prior import source_data,local_spec,admit_source,issue as issue_prior,SOURCE_EPS
from ..purple_hkb_deep_law_jan01.models import errors
from .authority import issued,Issuer

def rebuild_prior(base,axis,issuers):
    """Cold independent numerical requalification of source operator.
    Not enough to present an externally resealed Prior digest. Actual
    independent source fit/cal reconstruct the reusable context slice and
    exact source Law digests; no old Prior/Spec graph retained.
    """
    t=perf_counter();laws=[];metrics=[];work=0
    require(len(issuers)==3 and axis==1 and all(type(a)is Issuer and a.current()for a in issuers),"actual issued source prior family")
    for j,a in enumerate(issuers):
        fx,fy,cx,cy,_=source_data(a.tape)
        if j==0:s=base
        else:s,w=local_spec(base,axis,fx,fy);work+=int(w)
        m,q=errors(s,cx,cy)
        require(np.isfinite(m)and np.isfinite(q)and m<=SOURCE_EPS and q<=SOURCE_EPS,"source prior independent calibration failed")
        l=admit_source(a.tape,s,m,q);laws.append(l);metrics.append(dict(cal_mae=m,cal_max=q,law_digest=l.digest))
    p=issue_prior(base,axis,laws)
    return p,dict(wall_ms=(perf_counter()-t)*1000,work=work,source_laws=metrics)
def _factory():
    auth=object()
    @dataclass(frozen=True,slots=True)
    class Seal:
        library:object
        tapes:tuple
        payload:bytes
        digest:bytes
    class FastLibrary(Library):
        __slots__=()
        def __init__(self,token,tapes,raw,digest):
            require(token is auth,"external/resealed library prohibited")
            super().__init__(tapes,raw,digest,None)
        def __copy__(self):raise TypeError("issued library cannot be copied")
        def __deepcopy__(self,memo):raise TypeError("issued library cannot be copied")
        def __reduce_ex__(self,protocol):raise TypeError("issued library cannot be serialized")
        def audit_prior(self,i):
            require(self.intact()and self.current(i),"unissued prior audit")
            p,m=rebuild_prior(self.base(i),self.axis(i),self.source_tapes(i))
            require(payload(p)==self.entry(i)and p.digest==self.prior_digest(i),"source prior reconstruction mismatch")
            return m
        def intact(self):
            a=self.admission
            return bool(type(a)is Seal and a.library is self and a.tapes is self.tapes and a.payload is self.payload and a.digest is self.digest
                and len(self.payload)==self.n*ENTRY and 0<self.n<=2 and all(type(t)is Issuer for t in self.tapes)
                and sha256(self.packed()).digest()==self.digest)
    def create(tapes,raw):
        h=sha256(encode(["mixed-source-structural-library.v1",[t.owner._owner.namespace for t in tapes]])+raw).digest()
        l=FastLibrary(auth,tapes,raw,h);object.__setattr__(l,"admission",Seal(l,tapes,raw,h));require(l.intact(),"source library issue")
        return l
    def make(priors):
        require(0<len(priors)<=2,"bounded library")
        tapes=tuple(issued(t)for p in priors for t in p.tapes)
        require(len({id(t)for t in tapes})==len(tapes),"independent exact source issuer identities")
        verified=[]
        for i,p in enumerate(priors):
            q,_=rebuild_prior(p.base,p.axis,tapes[3*i:3*i+3])
            require(p.current()and q.pins==p.pins and q.digest==p.digest and payload(q)==payload(p),"unverified/resealed source prior")
            verified.append(payload(q))
        return create(tapes,b"".join(verified))
    def reissue(lib,i,new):
        require(type(lib)is FastLibrary and lib.intact()and 0<=i<lib.n,"old issued library identity")
        require(tuple(issued(t)for t in new.tapes)==lib.source_tapes(i),"not same source issuer identities")
        q,_=rebuild_prior(new.base,new.axis,lib.source_tapes(i))
        require(new.current()and q.pins==new.pins and q.digest==new.digest and payload(q)==payload(new),"unverified/resealed prior revision")
        raw=lib.payload[:i*ENTRY]+payload(q)+lib.payload[(i+1)*ENTRY:]
        return create(lib.tapes,raw)
    return FastLibrary,make,reissue
FastLibrary,make,reissue=_factory()
