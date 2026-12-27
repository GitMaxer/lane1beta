"""Wave44 local C/NumPy tests; not a substitute for native Torch qualification."""
import unittest
import numpy as np
from synaptic_kernel import kernel, KernelUnavailable


def ptr(a):
    return int(a.ctypes.data)


def bits(a):
    return a.view(np.uint32)


def index_rows(head,nxt):
    rows=[]
    for h in head:
        r=[]
        while h>=0:
            r.append(int(h))
            if len(r)>len(nxt):
                raise AssertionError("cycle")
            h=nxt[h]
        rows.append(r)
    return rows


class KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try: cls.lib,_=kernel()
        except KernelUnavailable as exc: raise unittest.SkipTest(str(exc)) from exc

    def test_reverse_index_stable_order_duplicate_targets_and_moves(self):
        n,k=32,4
        rng=np.random.default_rng(440)
        targets=rng.integers(0,n,(n,k),dtype=np.int64)
        targets[:,1]=targets[:,0]
        head=np.empty(n,np.int64); nxt=np.empty(n*k,np.int64); deg=np.empty(n,np.int64)
        self.assertEqual(self.lib.zano_index(n,k,*map(ptr,(targets,head,nxt,deg))),0)
        for i in range(80):
            flat=targets.reshape(-1)
            ref=[np.flatnonzero(flat==d).tolist() for d in range(n)]
            self.assertEqual(index_rows(head,nxt),ref)
            np.testing.assert_array_equal(deg,[len(r) for r in ref])
            e=int(rng.integers(n*k)); old=int(flat[e]); new=int(rng.integers(n))
            self.assertEqual(self.lib.zano_move(n,k,e,old,new,*map(ptr,(head,nxt,deg))),0)
            flat[e]=new

    def test_index_rejects_bad_target_and_bad_move_without_corruption(self):
        n,k=8,2
        t=np.repeat(np.arange(n,dtype=np.int64),k)
        head=np.empty(n,np.int64); nxt=np.empty(n*k,np.int64); deg=np.empty(n,np.int64)
        self.assertEqual(self.lib.zano_index(n,k,*map(ptr,(t,head,nxt,deg))),0)
        before=index_rows(head,nxt)
        self.assertNotEqual(self.lib.zano_move(n,k,0,1,2,*map(ptr,(head,nxt,deg))),0)
        self.assertEqual(index_rows(head,nxt),before)
        t[0]=n
        self.assertNotEqual(self.lib.zano_index(n,k,*map(ptr,(t,head,nxt,deg))),0)
        self.assertEqual(index_rows(head,nxt),before)

    def test_projection_partial_dense_reuse_with_exact_order(self):
        n,k=128,4
        rng=np.random.default_rng(441)
        targets=np.repeat(np.arange(n,dtype=np.int64),k).reshape(n,k)
        targets[:8,0]=0
        w=rng.uniform(0,1,(n,k)).astype(np.float32)
        x=np.ones(n,np.float32)
        head=np.empty(n,np.int64); nxt=np.empty(n*k,np.int64); deg=np.empty(n,np.int64)
        prev=np.empty(n,np.float32); scratch=np.zeros(n,np.float32)
        marks=np.zeros(n,np.uint8); dirty=np.empty(n,np.int64); stats=np.zeros(5,np.int64)
        self.assertEqual(self.lib.zano_index(n,k,*map(ptr,(targets,head,nxt,deg))),0)
        seen=set()
        for i in range(60):
            if i%7==0:x=rng.uniform(0,2,n).astype(np.float32)
            elif i%7!=1:x[i%n]=np.float32((i%5)*.11)
            code=self.lib.zano_project(n,k,1,int(i>0),*map(ptr,(x,targets,w,head,nxt,deg,prev,scratch,marks,dirty,stats)))
            self.assertEqual(code,0)
            ref=np.zeros(n,np.float32)
            for s in range(n):
                for j in range(k):
                    d=targets[s,j]
                    ref[d]=np.float32(ref[d]+np.float32(x[s]*w[s,j]))
            np.testing.assert_array_equal(bits(scratch),bits(ref))
            self.assertFalse(marks.any())
            seen.add(int(stats[0]))
        self.assertEqual(seen,{0,1,2})

    def test_fused_positive_binary32_scalar_reference(self):
        n,z,k=19,3,4
        rng=np.random.default_rng(442)
        x=rng.uniform(0,2,n).astype(np.float32)
        p=rng.uniform(0,2,n).astype(np.float32)
        winner=rng.uniform(0,2,n).astype(np.float32)
        winner[0]=0.;x[0]=0.;p[0]=0.
        win=rng.integers(0,z,n,dtype=np.int64);win[0]=-1
        zt=rng.integers(0,n,(z,n,k),dtype=np.int64)
        rt=rng.integers(0,n,(n,k),dtype=np.int64)
        rw=rng.uniform(0,1,(n,k)).astype(np.float32)
        on=rng.uniform(0,1,(z,n,k)).astype(np.float32)
        off=np.zeros_like(on)
        ze=rng.uniform(0,8,(z,n,k)).astype(np.float32)
        re=rng.uniform(0,8,(n,k)).astype(np.float32)
        ze0,re0=ze.copy(),re.copy()
        a=np.empty(n,np.float32);tag=np.empty(n,np.int64)
        retention=np.float32(.83)
        self.assertEqual(self.lib.zano_fuse(n,z,k,float(retention),*map(ptr,(x,p,winner,win,zt,on,off,rt,rw,ze,re,a,tag))),0)
        f=np.float32
        clip=lambda x,m:f(max(f(0),min(f(m),x)))
        a0=np.empty_like(a);tag0=np.empty_like(tag)
        for d in range(n):
            rec=f(retention*f(f(f(.85)*x[d])+f(f(.15)*p[d])))
            a0[d]=clip(max(rec,winner[d]),2)
            tag0[d]=(-2 if rec>winner[d] else win[d]) if a0[d]>0 else -1
        for zone in range(z):
            for s in range(n):
                for j in range(k):
                    drive=on[zone,s,j] if tag0[zt[zone,s,j]]==zone else off[zone,s,j]
                    ze0[zone,s,j]=clip(f(f(ze0[zone,s,j]*f(.85))+drive),8)
        for s in range(n):
            for j in range(k):
                d=rt[s,j]
                drive=f(f(f(clip(x[s],1)*a0[d])*f(tag0[d]==-2))*rw[s,j])
                re0[s,j]=clip(f(f(re0[s,j]*f(.85))+drive),8)
        for actual,ref in ((a,a0),(ze,ze0),(re,re0)):
            np.testing.assert_array_equal(bits(actual),bits(ref))
        np.testing.assert_array_equal(tag,tag0)


if __name__=="__main__":
    unittest.main()
