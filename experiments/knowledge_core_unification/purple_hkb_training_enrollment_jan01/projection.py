"""Lossless declared-scope numerical projection of an actual trained Spec.
Unused coefficient/slice bytes omitted; reconstruct temporary same-shaped
operator with zero in provably inactive positions. Exact finite scope
outputs independently checked; never claims global operator equality.
"""
from dataclasses import dataclass
from hashlib import sha256
import itertools,numpy as np
from ..hkb.contract import encode,require
from ..purple_hkb_deep_law_jan01.models import Spec,SHAPE,tt_shapes,design,spec_bytes
from ..purple_hkb_compact_issuance_jan01.accounting import heap

def scope_grid(shape,support):
    require(type(support)is tuple and len(support)==len(shape)and all(type(v)is tuple and len(v)>0 and tuple(sorted(set(v)))==v and all(type(x)is int and 0<=x<n for x in v)for n,v in zip(shape,support,strict=True)),'typed exact finite support')
    return np.array(list(itertools.product(*support)),dtype=np.int64)
def rule_active(shape,support,degree):
    cols=[True]
    for i,n in enumerate(shape):cols.extend(j in support[i]for j in range(1,n))
    if degree>=2:
        for i,j in itertools.combinations(range(len(shape)),2):
            cols.extend(a in support[i]and b in support[j]for a in range(1,shape[i])for b in range(1,shape[j]))
    return np.flatnonzero(cols),len(cols)
@dataclass(frozen=True,slots=True)
class ProjectedSpec:
    family:str
    shape:tuple
    rank:int
    support:tuple
    blobs:tuple
    original_sha:bytes
    output_sha:bytes
    def reconstruct(self):
        if self.family=='rule':
            inds,n=rule_active(self.shape,self.support,self.rank);v=np.zeros(n,dtype='<f8');q=np.frombuffer(self.blobs[0],dtype='<f8');require(len(q)==len(inds),'exact projected active coefficient roster');v[inds]=q
            return Spec(self.family,self.shape,self.rank,(v.tobytes(),))
        blobs=[]
        if self.family=='tt':
            for n,vals,shape in zip(self.shape,self.support,tt_shapes(self.shape,self.rank),strict=True):
                # whole selected categorical indices in exact original core order
                a=np.zeros(shape,dtype='<f8');src=np.frombuffer(self.blobs[len(blobs)],dtype='<f8').reshape(shape[0],len(vals),shape[2]);a[:,list(vals),:]=src;blobs.append(a.tobytes())
        elif self.family=='cp':
            for n,vals,raw in zip(self.shape,self.support,self.blobs,strict=True):
                a=np.zeros((n,self.rank),dtype='<f8');a[list(vals),:]=np.frombuffer(raw,dtype='<f8').reshape(len(vals),self.rank);blobs.append(a.tobytes())
        else:raise ValueError('unsupported scoped operator family')
        return Spec(self.family,self.shape,self.rank,tuple(blobs))
    def supports(self,cell):return len(cell)==len(self.support)and all(int(x)==x and int(x)in v for x,v in zip(cell,self.support))
    def predict(self,x):
        a=np.asarray(x);require(a.ndim==2 and all(self.supports(z)for z in a),'outside exact declared projection domain');return self.reconstruct().predict(a)
    def packed(self):return encode([self.family,self.shape,self.rank,self.support,[len(x)for x in self.blobs]])+b''.join(self.blobs)+self.original_sha+self.output_sha
    def audit(self):
        grid=scope_grid(self.shape,self.support);z=np.asarray(self.predict(grid),dtype='<f8');require(np.isfinite(z).all()and sha256(grid.astype('<i8').tobytes()+z.tobytes()).digest()==self.output_sha,'complete exact scoped output certificate');return len(z)

def project(spec,support):
    require(type(spec)is Spec and spec.shape==SHAPE and spec.family in ('rule','tt','cp'),'explicit eligible full actual operator')
    grid=scope_grid(spec.shape,support);outputs=np.asarray(spec.predict(grid),dtype='<f8')
    require(np.isfinite(outputs).all(),'finite true scope')
    if spec.family=='rule':
        ids,n=rule_active(spec.shape,support,spec.rank);a=spec.arrays()[0]
        require(len(a)==n and np.array_equal(ids,np.flatnonzero(np.any(design(grid,spec.shape,spec.rank)!=0,axis=0))),'exact complete active design columns')
        blobs=(np.asarray(a[ids],dtype='<f8').tobytes(),)
    elif spec.family=='tt':blobs=tuple(np.asarray(a[:,list(vals),:],dtype='<f8').tobytes()for a,vals in zip(spec.arrays(),support,strict=True))
    else:blobs=tuple(np.asarray(a[list(vals),:],dtype='<f8').tobytes()for a,vals in zip(spec.arrays(),support,strict=True))
    p=ProjectedSpec(spec.family,spec.shape,spec.rank,support,blobs,sha256(spec.packed()).digest(),sha256(grid.astype('<i8').tobytes()+outputs.tobytes()).digest())
    got=np.asarray(p.predict(grid),dtype='<f8');require(got.tobytes()==outputs.tobytes()and p.audit()==len(outputs),'projected operator changed actual finite scoped output bits')
    return p,dict(cells=len(grid),original_blob_bytes=sum(map(len,spec.blobs)),projected_blob_bytes=sum(map(len,p.blobs)),original_model_heap=heap(spec),projected_model_heap=heap(p),original_with_operating_overhead=spec_bytes(spec),projected_with_operating_overhead=max(heap(p)+512,len(p.packed())+512),exact=True)
