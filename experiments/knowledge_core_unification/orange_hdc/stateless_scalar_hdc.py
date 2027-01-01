"""Non-cryptographic stateless Feistel permutation, exact balanced level geometry."""
import hashlib
import numpy as np
from balanced_scalar_hdc import ScalarPairCode

def mix(x):
    with np.errstate(over='ignore'):
        z=(x+np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
        z=(z^(z>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
        z=(z^(z>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
        return z^(z>>np.uint64(31))
class StatelessScalarCode:
    def __init__(self,d,q,seed):
        if type(d)is not int or d<4 or d%4 or d>65536 or type(q)is not int or not 1<=q<=65535:raise ValueError('bounded scalar code')
        self.d=d;self.q=q;self.n=d//4;self.seed=seed;bits=(d-1).bit_length();self.half=(bits+1)//2;self.mask=np.uint64((1<<self.half)-1)
        self.domain=1<<(2*self.half);self.keys=np.random.default_rng(seed).integers(0,2**64,6,dtype=np.uint64)
    def feistel(self,x):
        l=x>>np.uint64(self.half);r=x&self.mask
        for key in self.keys:l,r=r,l^(mix(r^key)&self.mask)
        return (l<<np.uint64(self.half))|r
    def permute(self,x):
        x=np.asarray(x,dtype=np.uint64)
        if np.any(x>=self.d):raise ValueError('bounded permutation input')
        z=self.feistel(x);i=1
        while np.any(z>=self.d):
            bad=z>=self.d;z[bad]=self.feistel(z[bad]);i+=1
            if i>self.domain:raise AssertionError('bijection cycle exceeded domain')
        return z.astype(np.int32)
    def count(self,l):
        if type(l)is not int or not 0<=l<=self.q:raise ValueError('bounded scalar level')
        return self.n*l//self.q
    def positions(self,a,b):return self.permute(np.arange(2*min(a,b),2*max(a,b),dtype=np.uint64))
    def encode(self,l):
        k=self.count(l);x=np.empty(self.d,np.int8);idx=self.permute(np.arange(self.d,dtype=np.uint64))
        signs=np.where(np.arange(self.d)%2==0,1,-1).astype(np.int8);signs[:2*k]*=-1;x[idx]=signs
        return x
    def packed(self,l):return np.packbits(self.encode(l)>0,bitorder='little')
    @property
    def persistent_bytes(self):return self.keys.nbytes+24

def config_pin(code):
    if type(code)is ScalarPairCode:
        raw=code.order.tobytes()+code.initial.tobytes()
        meta=(code.d,code.q,code.seed,code.n,code.antipodal)
    elif type(code)is StatelessScalarCode:
        raw=code.keys.tobytes();meta=(code.d,code.q,code.seed,code.n,code.half,code.domain,int(code.mask))
    else:raise ValueError('exact declared scalar code type')
    return hashlib.sha256(repr(meta).encode()+b'\0'+raw).hexdigest()

def digest(x,config,level,revision):
    return hashlib.sha256(b'lane.hdc.scalar-state.v1\0'+config.encode()+repr((level,revision)).encode()+x.tobytes()).hexdigest()
class ScalarState:
    def __init__(self,code,level,revision=0):
        if type(revision)is not int or revision<0:raise ValueError('monotonic revision')
        self.code=code;self._code=code;self.config=config_pin(code)
        self.level=level;self.revision=revision;self.packed=code.packed(level)
        self.pin=digest(self.packed,self.config,level,revision)
    def advance(self,revision,level,previous_pin):
        if (self.code is not self._code or config_pin(self.code)!=self.config or type(revision)is not int
            or revision<=self.revision or previous_pin!=self.pin
            or digest(self.packed,self.config,self.level,self.revision)!=self.pin):
            raise ValueError('stale or foreign exact scalar state')
        a,b=self.code.count(self.level),self.code.count(level)
        if type(self.code)is ScalarPairCode:pos=self.code.order[min(a,b):max(a,b)].ravel()
        else:pos=self.code.positions(a,b)
        z=self.packed.copy()
        np.bitwise_xor.at(z,pos//8,(1<<(pos%8)).astype(np.uint8))
        self.packed=z;self.pin=digest(z,self.config,level,revision);self.level=level;self.revision=revision
        return z.copy()
