"""Certified candidate search with safe bound on unscored dimensions."""
import itertools
import numpy as np
from ..purple_vsa2_resonator_p192.resonator import product
class Search:
    def __init__(self,books):
        self.left=tuple(itertools.product(*[range(len(b)) for b in books[:2]]));self.right=tuple(itertools.product(*[range(len(b)) for b in books[2:]]));self.A=np.stack([product(books[:2],x) for x in self.left]).astype(np.float32);self.B=np.stack([product(books[2:],x) for x in self.right]).astype(np.float32);self.n=len(self.right)
    def decode(self,i):return self.left[i//self.n]+self.right[i%self.n]
    def full(self,q):
        D=len(q);v=((self.A*q)@self.B.T).reshape(-1);assert np.array_equal(v,np.rint(v));i=int(np.argmax(v));a=float(v[i]);b=float(np.partition(v,-2)[-2]);return self.decode(i) if a>=.5*D and a-b>=.15*D else None
    def certified(self,q):
        D=len(q);m=D//4;threshold=.5*D;margin=.15*D;partial=((self.A[:,:m]*q[:m])@self.B[:,:m].T).reshape(-1);assert np.array_equal(partial,np.rint(partial));N=len(partial)
        top=np.argpartition(partial,-min(16,N))[-min(16,N):];ri=top//self.n;ci=top%self.n;exact=(self.A[ri]*self.B[ci]*q).sum(1);inc=float(exact.max());known=dict(zip(map(int,top),map(float,exact)))
        # A future acceptable winner is at least threshold and at least the
        # incumbent; any candidate below this lower bound minus margin is
        # irrelevant to accepted/ambiguous decision. No unseen-score guessing.
        ids=np.arange(N,dtype=np.int32);values=partial;work=N*m;max_pruned=float('-inf')
        for start in range(m,D+1,m):
            bound=values+float(np.abs(q[start:]).sum());cut=max(threshold,inc)-margin;keep=bound>=cut
            if np.any(~keep):max_pruned=max(max_pruned,float(bound[~keep].max()))
            ids=ids[keep];values=values[keep]
            if start==D or not len(ids):break
            stop=min(D,start+m);nexts=np.empty(len(ids),np.float32)
            for i in range(0,len(ids),8192):
                b=ids[i:i+8192];ri=b//self.n;ci=b%self.n;nexts[i:i+8192]=(self.A[ri,start:stop]*self.B[ci,start:stop]*q[start:stop]).sum(1)
            values=values+nexts;work+=len(ids)*(stop-start)
        for i,v in zip(ids,values):known[int(i)]=float(v)
        ranks=sorted(((v,i) for i,v in known.items()),reverse=True);a,b=ranks[0][0],ranks[1][0] if len(ranks)>1 else float('-inf');competitor=max(b,max_pruned);result=self.decode(ranks[0][1]) if a>=threshold and a-competitor>=margin else None
        return result,dict(work_fraction=work/(N*D),remaining=len(ids),pairs=N,pruned_upper=max_pruned if np.isfinite(max_pruned) else None)
