"""M380 exact packed learned bipolar context projection.
One bit per +/-1 FP64 coefficient. Canonical dense digest preserved; strict
immutable bytes, decode only used CSR context rows for each projection block.
Not a lossy quantizer or claim that all learned projections are bipolar.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from .knowledge_numeric_primitives import digest_array
@dataclass(frozen=True)
class PackedBipolarProjection:
    rows:int
    width:int
    data:bytes
    dense_pin:str
    @classmethod
    def observe(cls,projection):
        x=np.asarray(projection,dtype=np.float64)
        if x.ndim!=2 or min(x.shape)<1 or not np.isin(x,[-1.,1.]).all():raise ValueError('exact bipolar projection required')
        b=np.packbits((x>0).astype(np.uint8),axis=1,bitorder='little').tobytes();return cls(x.shape[0],x.shape[1],b,digest_array(x))
    @property
    def shape(self):return (self.rows,self.width)
    @property
    def ndim(self):return 2
    @property
    def nbytes(self):return len(self.data)
    def decode_rows(self,indices):
        if isinstance(indices,slice):
            if any(v is not None and type(v)is not int for v in (indices.start,indices.stop,indices.step))or indices.step not in (None,1)or any(v is not None and not 0<=v<=self.rows for v in (indices.start,indices.stop)):
                raise ValueError('bounded packed row slice')
        else:
            ix=np.asarray(indices)
            if ix.ndim!=1 or ix.dtype.kind not in 'iu' or np.any(ix<0)or np.any(ix>=self.rows):raise ValueError('bounded packed row indices')
            indices=ix
        z=np.frombuffer(self.data,dtype=np.uint8).reshape(self.rows,(self.width+7)//8)
        out=np.unpackbits(z[indices],axis=-1,bitorder='little')[...,:self.width].astype(np.float64);out*=2;out-=1;return out
    def valid(self):
        if type(self.rows)is not int or type(self.width)is not int or min(self.rows,self.width)<1 or type(self.data)is not bytes or len(self.data)!=self.rows*((self.width+7)//8):return False
        # Canonical zero padding. Validate dense hash in bounded tiles.
        b=np.frombuffer(self.data,dtype=np.uint8).reshape(self.rows,(self.width+7)//8)
        if self.width%8 and np.any(b[:,-1]>> (self.width%8)):return False
        h=sha256(b'float64\0'+str(self.shape).encode()+b'\0')
        for i in range(0,self.rows,2048):h.update(self.decode_rows(slice(i,min(i+2048,self.rows))).tobytes())
        return h.hexdigest()==self.dense_pin
def projection_digest(projection):
    return projection.dense_pin if type(projection)is PackedBipolarProjection else digest_array(projection)
def compact_sparse_project(z,projection):
    from scipy import sparse
    if type(projection)is not PackedBipolarProjection or not sparse.isspmatrix_csr(z) or z.shape[1]!=projection.rows:raise ValueError('packed source projection shape')
    ids,remap=np.unique(z.indices,return_inverse=True)
    if not len(ids):return np.zeros((z.shape[0],projection.width),dtype=np.float64)
    local=sparse.csr_matrix((z.data,remap,z.indptr),shape=(z.shape[0],len(ids)))
    return local@projection.decode_rows(ids)
