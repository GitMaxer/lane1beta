"""Explicit independent role evidence + conditional joint composition."""
import numpy as np
from ..purple_vsa2_resonator_p192.resonator import bipolar
from ..purple_vsa2_fine_grain_checksum_p213.native import fine_code

class Roles:
    def __init__(self,arrays,width,seed):
        self.width=width;self.j=width//2;self.r=width//4;self.seed=seed;rng=np.random.default_rng(seed+width+3029);self.J=tuple(rng.normal(size=(64,self.j*3//4)) for _ in arrays);self.R=tuple(rng.normal(size=(64,self.r*3//4)) for _ in arrays[:2]);self.jbook=tuple(np.stack([self.code(x,m,self.j,k) for x in a]) for k,(a,m) in enumerate(zip(arrays,self.J)));self.rbook=tuple(np.stack([self.code(x,m,self.r,k+10) for x in a]) for k,(a,m) in enumerate(zip(arrays,self.R)));self.right=(self.jbook[2][:,None,None,:]*self.jbook[3][None,:,None,:]*self.jbook[4][None,None,:,:]).reshape(-1,self.j);self.shape=tuple(map(len,arrays[2:]))
    def code(self,x,R,width,k):return np.concatenate((bipolar(x@R),fine_code(x,width//4,self.seed,k)))
    def encode(self,v):return np.concatenate((np.prod(np.stack([self.code(x,R,self.j,k) for k,(x,R) in enumerate(zip(v,self.J))]),axis=0,dtype=np.int16),*(self.code(v[k],R,self.r,k+10) for k,R in enumerate(self.R))))
    @staticmethod
    def select(q,book):
        D=len(q);scores=book.astype(np.int32)@q.astype(np.int32);i=int(scores.argmax());top=int(scores[i]);second=int(np.partition(scores,-2)[-2]) if len(scores)>1 else -D;g=D*3//4
        # All three independent conditions; no inferred actor from factual target.
        if top<.5*D or top-second<.15*D or int(book[i,:g]@q[:g])<.5*g or int(book[i,g:]@q[g:])<.5*(D-g):return None,top,top-second
        return i,top,top-second
    def solve(self,q):
        if q.shape!=(self.width,) or not np.isin(q,[-2,-1,0,1,2]).all():raise ValueError('invalid bound query')
        a,ai,am=self.select(q[self.j:self.j+self.r],self.rbook[0]);b,bi,bm=self.select(q[-self.r:],self.rbook[1]);meta=dict(actor=(ai,am),patient=(bi,bm),joint=None)
        if a is None or b is None:return None,meta
        joint_q=q[:self.j]*self.jbook[0][a]*self.jbook[1][b];i,hi,margin=self.select(joint_q,self.right);meta['joint']=(hi,margin)
        if i is None:return None,meta
        c,r=divmod(i,self.shape[1]*self.shape[2]);d,e=divmod(r,self.shape[2]);return (a,b,c,d,e),meta
