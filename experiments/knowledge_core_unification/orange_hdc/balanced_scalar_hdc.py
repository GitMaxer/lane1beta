"""Balanced opposite-sign pair scalar code with exact integer transition count."""
import numpy as np
class ScalarPairCode:
    def __init__(self,d,q,seed,antipodal=False):
        if type(d)is not int or d<4 or d%4 or d>65536 or type(q)is not int or not 1<=q<=65535 or type(antipodal)is not bool:
            raise ValueError('bounded even balanced scalar geometry')
        self.d=d;self.q=q;self.seed=seed;self.n=d//2 if antipodal else d//4
        self.antipodal=antipodal;self.order=np.random.default_rng(seed).permutation(d).reshape(-1,2).astype(np.int32)
        self.initial=np.empty(d,dtype=np.int8);self.initial[self.order[:,0]]=1;self.initial[self.order[:,1]]=-1
    def count(self,level):
        if type(level)is not int or not 0<=level<=self.q:raise ValueError('bounded discrete scalar level')
        return (self.n*level)//self.q
    def encode(self,level):
        k=self.count(level);x=self.initial.copy();x[self.order[:k].ravel()]*=-1;return x
    def packed(self,level):return np.packbits(self.encode(level)>0,bitorder='little')
    def transition(self,packed,old,new):
        a,b=self.count(old),self.count(new)
        if type(packed)is not np.ndarray or packed.dtype!=np.uint8 or packed.shape!=((self.d+7)//8,):raise ValueError('exact packed level width')
        if self.d%8 and int(packed[-1])>>self.d%8:raise ValueError('nonzero padding')
        if not np.array_equal(packed,self.packed(old)):raise ValueError('foreign or stale packed old scalar level')
        z=packed.copy()
        for k in self.order[min(a,b):max(a,b)].ravel():
            z[k//8]^=np.uint8(1<<(int(k)%8))
        return z
    def exact_cos(self,a,b):return 1-4*abs(self.count(a)-self.count(b))/self.d
    @property
    def logical_bytes(self):return self.order.nbytes+self.initial.nbytes
    @property
    def generating_parameters_bytes(self):return 8+4+4+1 # seed/d/q/mode, fixed algorithm version excluded
def random_endpoints(d,q,seed):
    r=np.random.default_rng(seed);a=r.choice([-1,1],d).astype(np.int8);b=r.choice([-1,1],d).astype(np.int8)
    threshold=r.random(d);return np.stack([np.where(threshold<k/q,b,a) for k in range(q+1)]).astype(np.int8)
