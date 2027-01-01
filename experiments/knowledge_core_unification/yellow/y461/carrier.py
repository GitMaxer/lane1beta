"""Independent continuous event-derived source/context carrier.
No known-source dictionary or answer/token lookup. 32D context and 32D
structured factual projections remain orthogonal in a 64D navigation vector;
full 256D qualified field stays separately in receipt, never overwritten.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.yellow.y456.lane import Receipt
SEED=2764601
@dataclass(frozen=True)
class Carrier:
    context:bytes
    fact:bytes
    sha:str
    @classmethod
    def fixed(cls):
        rng=np.random.default_rng(SEED);c,_=np.linalg.qr(rng.normal(size=(64,32)));f,_=np.linalg.qr(rng.normal(size=(256,32)))
        b=np.asarray(c.T,dtype='<f8').tobytes();d=np.asarray(f.T,dtype='<f8').tobytes();return cls(b,d,sha256(b+d).hexdigest())
    def matrices(self):
        if sha256(self.context+self.fact).hexdigest()!=self.sha:raise ValueError('carrier altered')
        c=np.frombuffer(self.context,'<f8').reshape(32,64);f=np.frombuffer(self.fact,'<f8').reshape(32,256)
        if np.max(abs(c@c.T-np.eye(32)))>1e-10 or np.max(abs(f@f.T-np.eye(32)))>1e-10:raise ValueError('orthogonal carrier altered')
        return c,f

def combine(carrier,receipt,context,*,source_pin,packet_sha,generation,native_sha,alpha=2**-.5):
    if type(carrier) is not Carrier or type(receipt) is not Receipt or receipt.status!='qualified_observation' or receipt.values is None or receipt.delivery_permitted:raise ValueError('actual qualified observational lane required')
    if (receipt.source_pin,receipt.packet_sha,receipt.generation,receipt.native_sha)!=(source_pin,packet_sha,generation,native_sha):raise ValueError('receipt identity mismatch')
    if not 0<alpha<1:raise ValueError('bounded source/context allocation')
    c,f=carrier.matrices();p=np.asarray(context,dtype=float);v=np.frombuffer(receipt.values,dtype='<f8')
    if p.shape!=(64,) or v.shape!=(256,) or not np.isfinite(p).all() or not np.isfinite(v).all():raise ValueError('finite source/context geometry')
    x=c@p;y=f@v;nx=np.linalg.norm(x);ny=np.linalg.norm(y)
    if min(nx,ny)<=1e-8:raise ValueError('degenerate source/context projection')
    q=np.concatenate((np.sqrt(1-alpha*alpha)*x/nx,alpha*y/ny));assert abs(np.linalg.norm(q)-1)<1e-12
    return q,dict(context_norm=float(nx),fact_norm=float(ny),alpha=alpha,carrier_sha=carrier.sha,source_pin=source_pin,native_sha=native_sha,field_sha=sha256(receipt.values).hexdigest())
