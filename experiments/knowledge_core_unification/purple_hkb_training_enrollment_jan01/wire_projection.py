"""One-byte-blob exact scoped operator. Compact full operator is control.
No duplicate Python shape/support/coeff object, no retained raw Spec.
Actual original output equality verified on full declared finite scope.
"""
from dataclasses import dataclass
from hashlib import sha256
import struct,numpy as np
from ..hkb.contract import require
from ..purple_hkb_deep_law_jan01.models import Spec,SHAPE,tt_shapes
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .projection import project,scope_grid,rule_active

FAMILIES=('rule','tt','cp');HEADER=struct.Struct('<3sBB6B32s32s')
@dataclass(frozen=True,slots=True)
class WireOperator:
    raw:bytes
    @classmethod
    def from_spec(cls,raw,support):
        p,m=project(raw,support);masks=tuple(sum(1<<j for j in v)for v in support)
        head=HEADER.pack(b'P31',FAMILIES.index(raw.family),raw.rank,*masks,p.original_sha,p.output_sha)
        out=cls(head+b''.join(p.blobs));grid=scope_grid(raw.shape,support)
        require(out.predict(grid).tobytes()==raw.predict(grid).tobytes() and out.audit()==len(grid),'compact wire exact complete scope')
        return out
    def header(self):
        require(type(self.raw)is bytes and len(self.raw)>=HEADER.size,'bounded compact numerical wire')
        magic,f,r,*z=HEADER.unpack_from(self.raw);require(magic==b'P31'and 0<=f<len(FAMILIES)and 1<=r<=8,'typed operator header')
        masks=z[:6];support=tuple(tuple(i for i in range(n)if mask&(1<<i))for mask,n in zip(masks,SHAPE,strict=True))
        require(all(0<mask<(1<<n)for mask,n in zip(masks,SHAPE,strict=True)),'typed finite support mask')
        return FAMILIES[f],r,support,z[6],z[7]
    @property
    def support(self):return self.header()[2]
    def reconstruct(self):
        fam,r,support,_,_=self.header();pos=HEADER.size;blobs=[]
        def part(n):
            nonlocal pos
            require(0<=n<=len(self.raw)-pos,'truncated projected coefficients');raw=self.raw[pos:pos+n];pos+=n;return raw
        if fam=='rule':
            inds,n=rule_active(SHAPE,support,r);a=np.zeros(n,dtype='<f8');a[inds]=np.frombuffer(part(len(inds)*8),dtype='<f8');blobs.append(a.tobytes())
        elif fam=='tt':
            for vals,shape in zip(support,tt_shapes(SHAPE,r),strict=True):
                a=np.zeros(shape,dtype='<f8');n=shape[0]*len(vals)*shape[2];a[:,list(vals),:]=np.frombuffer(part(n*8),dtype='<f8').reshape(shape[0],len(vals),shape[2]);blobs.append(a.tobytes())
        else:
            for n,vals in zip(SHAPE,support,strict=True):
                a=np.zeros((n,r),dtype='<f8');a[list(vals),:]=np.frombuffer(part(len(vals)*r*8),dtype='<f8').reshape(len(vals),r);blobs.append(a.tobytes())
        require(pos==len(self.raw),'unexpected trailing operator bytes')
        return Spec(fam,SHAPE,r,tuple(blobs))
    def predict(self,x):
        a=np.asarray(x);support=self.support;require(a.ndim==2 and a.shape[1]==len(SHAPE)and all(all(int(z)==z and int(z)in v for z,v in zip(row,support,strict=True))for row in a),'outside exact declared operator scope')
        return self.reconstruct().predict(a)
    def audit(self):
        _,_,support,_,output=self.header();grid=scope_grid(SHAPE,support);z=np.asarray(self.predict(grid),dtype='<f8');require(sha256(grid.astype('<i8').tobytes()+z.tobytes()).digest()==output,'exact complete finite proof');return len(grid)
    def packed(self):return self.raw
    def model_heap(self):return heap(self)
