"""A50 local factor + shared coherent band, exact reader factorial A49.
C remains a single 64D value; independent factors retain their exact bytes
when another role changes. The shared band is deliberately nonlocal.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from ziwago.core import harmonic_microzones as h
from .benchmark_crossed_readers import run,verify,unit,BLUE_SHA,FAST

class Hybrid:
    def __init__(self,name,local,bridge,lengths,meta):
        self.name=name;self.local=tuple(local);self.bridge=tuple(bridge);self.T=self.local+self.bridge
        self.lengths=tuple(lengths);self.meta=meta
    def encode(self,ids):
        z=[self.local[k][ids[:,k]]*np.sqrt(self.lengths[k]/64)for k in range(3)]
        mix=unit(sum(self.bridge[k][ids[:,k]]for k in range(3)))*np.sqrt(self.lengths[3]/64)
        return np.concatenate(z+[mix],axis=1).astype(np.float32)
    def scores(self,C,ids,role):
        start=sum(self.lengths[:role]);end=start+self.lengths[role];bstart=sum(self.lengths[:3])
        # Exact candidate-dependent part of dot(candidate C, query C).
        local=C[:,start:end]@self.local[role].T*np.sqrt(self.lengths[role]/64)
        T=self.bridge[role];b=sum(self.bridge[k][ids[:,k]]for k in range(3)if k!=role)
        den=np.sqrt(np.maximum(np.sum(b*b,axis=1)[:,None]+np.sum(T*T,axis=1)[None,:]+2*b@T.T,1e-24))
        bridge=(C[:,bstart:]@T.T+np.sum(C[:,bstart:]*b,axis=1)[:,None])/den*np.sqrt(self.lengths[3]/64)
        return local+bridge

def charts(V,geo,rng):
    # Same deterministic ordering of all harmonic planes. Every constituent
    # sees same original native64 before projection.
    perm=rng.permutation(32);idx=lambda p:np.ravel(np.column_stack((2*p,2*p+1)))
    out=[]
    for widths in ((20,20,16,8),(16,16,16,16),(12,12,12,28)):
        p=np.split(perm,np.cumsum(widths)[:-1]//2);loc=[unit(V[:,idx(x)])for x in p[:3]]
        d=idx(p[3]);bridge=[h.rotate(V.reshape(-1,8,8),s).reshape(-1,64)[:,d]for s in geo.shifts]
        z=Hybrid('hybrid_'+str(widths[3]),loc,bridge,widths,perm.nbytes+sum(s.nbytes for s in geo.shifts))
        # Verify exact conditional evaluation against actual candidate frames.
        q=rng.integers(0,len(V),size=(2,3));C=z.encode(q)
        for role in range(3):
            s=z.scores(C,q,role)
            for i in range(len(q)):
                for j in rng.integers(0,len(V),size=4):
                    t=q[i:i+1].copy();t[0,role]=j
                    actual=float(C[i]@z.encode(t)[0])
                    constant=sum(float(C[i,sum(widths[:k]):sum(widths[:k+1])]@z.encode(t)[0,sum(widths[:k]):sum(widths[:k+1])])for k in range(3)if k!=role)
                    assert abs(actual-constant-s[i,j])<2e-6
        out.append(z)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--blue',type=Path,required=True);a=p.parse_args()
    verify(a.blue/'geometry.py',BLUE_SHA);verify(a.blue/'fast.py',FAST)
    sys.path.insert(0,str(a.blue.parent.resolve()));from blue_pinned.geometry import Geometry
    from blue_pinned.fast import WalshGeometry
    class Blue:pass
    Blue.Geometry=Geometry;Blue.WalshGeometry=WalshGeometry
    torch.set_num_threads(1);out=[]
    for seed in (11001,11002,11003):
        r=run(seed,a.assets,Blue,extra=charts,include={'orange_local','blue_walsh','hmt64','dense64','hybrid_8','hybrid_16','hybrid_28'})
        out.append(r);Path(__file__).with_name('A50_RESULTS.json').write_text(json.dumps(dict(scope='same 64D budget, local+shared band, A49 crossed readers, no native ticks',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
