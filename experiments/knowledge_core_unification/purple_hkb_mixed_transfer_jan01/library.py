"""Packed source-issued structural prior library, independently current entries.
No retained original Prior, source Law or duplicate core Spec in packed view.
Trusted in-process issuance from current source-qualified Prior only.
"""
from dataclasses import dataclass,replace
from hashlib import sha256
from struct import unpack_from
import numpy as np
from ..hkb.contract import require,encode
from ..purple_hkb_deep_law_jan01.models import Spec,SHAPE,tt_shapes
from ..purple_hkb_transfer_prior_jan01.prior import Prior,PIN
LENS=tuple(8*int(np.prod(s))for s in tt_shapes(SHAPE,2));CORE_BYTES=sum(LENS)
L_PIN=72 # exact source semantic/provenance/version; orig prior digest commits full Law digests
ENTRY=1+CORE_BYTES+3*L_PIN+32
@dataclass(frozen=True,slots=True)
class Seal:
    tapes:tuple
    payload:bytes
    digest:bytes
@dataclass(frozen=True,slots=True)
class Library:
    tapes:tuple
    payload:bytes
    digest:bytes
    admission:object=None
    @property
    def n(self):return len(self.tapes)//3
    def packed(self):return encode(["mixed-source-structural-library.v1",[t.owner._owner.namespace for t in self.tapes]])+self.payload
    def intact(self):
        a=self.admission
        return type(a)is Seal and a.tapes is self.tapes and a.payload is self.payload and a.digest is self.digest and len(self.payload)==self.n*ENTRY and 0<self.n<=2 and sha256(self.packed()).digest()==self.digest
    def entry(self,i):
        require(0<=i<self.n,"prior index");return self.payload[i*ENTRY:(i+1)*ENTRY]
    def source_tapes(self,i):return self.tapes[3*i:3*i+3]
    def prior_digest(self,i):return self.entry(i)[-32:]
    def current(self,i):
        try:
            if not self.intact():return False
            e=self.entry(i);pins=e[1+CORE_BYTES:-32]
            for j,t in enumerate(self.source_tapes(i)):
                p=pins[j*L_PIN:(j+1)*L_PIN]
                if not t.current()or t.roots_for(8)!=(p[:32],p[32:64],unpack_from("<Q",p,64)[0]):return False
            return True
        except (ValueError,TypeError,AttributeError):return False
    def base(self,i):
        e=self.entry(i);pos=1;blobs=[]
        for n in LENS:blobs.append(e[pos:pos+n]);pos+=n
        return Spec("tt",SHAPE,2,tuple(blobs))
    def axis(self,i):return self.entry(i)[0]
def payload(p):
    require(type(p)is Prior and p.current()and p.base.rank==2 and len(p.tapes)==3,"source-issued packed prior")
    require(tuple(map(len,p.base.blobs))==LENS and p.axis==1,"qualified local context axis")
    return bytes([p.axis])+b"".join(p.base.blobs)+b"".join(p.pins[j*PIN:j*PIN+L_PIN]for j in range(3))+p.digest
def make(priors):
    require(0<len(priors)<=2,"bounded library")
    tapes=tuple(t for p in priors for t in p.tapes);require(len({id(t)for t in tapes})==len(tapes),"independent prior families")
    raw=b"".join(payload(p)for p in priors);l=Library(tapes,raw,b"");h=sha256(l.packed()).digest()
    return replace(l,digest=h,admission=Seal(tapes,raw,h))
def reissue(lib,i,new):
    require(lib.intact()and 0<=i<lib.n,"old library identity")
    require(new.tapes==lib.source_tapes(i),"not same source family")
    raw=lib.payload[:i*ENTRY]+payload(new)+lib.payload[(i+1)*ENTRY:]
    l=Library(lib.tapes,raw,b"");h=sha256(l.packed()).digest()
    return replace(l,digest=h,admission=Seal(l.tapes,raw,h))
@dataclass(frozen=True,slots=True)
class ObjectLibrary:
    priors:tuple
    @property
    def n(self):return len(self.priors)
    @property
    def tapes(self):return tuple(t for p in self.priors for t in p.tapes)
    def intact(self):return all(type(p)is Prior for p in self.priors)
    def current(self,i):return self.priors[i].current()
    def source_tapes(self,i):return self.priors[i].tapes
    def prior_digest(self,i):return self.priors[i].digest
    def base(self,i):return self.priors[i].base
    def axis(self,i):return self.priors[i].axis
