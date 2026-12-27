"""Wave45 local C/NumPy checks, distinct from native Torch qualification."""
import unittest
import numpy as np
from neurochemical_kernel import kernel,KernelUnavailable
from field_cost_policy import FieldCostPolicy


def ptr(a):
    return None if a is None else int(a.ctypes.data)


class FieldKernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:cls.lib,_=kernel()
        except KernelUnavailable as exc:raise unittest.SkipTest(str(exc)) from exc

    def test_gain_candidates_scalar_fp32(self):
        f=np.float32
        chem=np.array([[0,0,0],[1,.35,1],[.7,.12345,2],[4,2,1],[.4,1e-20,0]],np.float32)
        for mode in (0,1):
            actual=np.empty(len(chem),np.float32)
            self.assertEqual(self.lib.zano_gain_probe(len(chem),mode,ptr(chem),ptr(actual)),0)
            ref=[]
            for a,d,_ in chem:
                ratio=f(d/f(.35)) if mode==0 else f(d*f(f(1)/f(.35)))
                ref.append(f(min(a,f(1))/f(f(1)+f(ratio*ratio))))
            np.testing.assert_array_equal(actual.view(np.uint32),np.array(ref,np.float32).view(np.uint32))

    def test_incremental_field_matches_scalar_reference_and_dirty_columns(self):
        n,z,k=64,3,2
        f=np.float32
        rng=np.random.default_rng(451)
        spikes=rng.uniform(0,1.5,(z,n)).astype(np.float32)
        weights=np.ones(z,np.float32)
        chem=np.array([[1,.1,0],[.5,.2,0],[.8,.01,0]],np.float32)
        targets=np.broadcast_to(np.arange(n,dtype=np.int64)[None,:,None],(z,n,k)).copy()
        ew=rng.uniform(0,1,(z,n,k)).astype(np.float32)
        head=np.empty((z,n),np.int64);nxt=np.empty((z,n*k),np.int64);degree=np.empty((z,n),np.int64)
        self.assertEqual(self.lib.zano_zonal_index(n,z,k,*map(ptr,(targets,head,nxt,degree))),0)
        prev=np.empty_like(spikes);oldw=np.empty_like(weights);oldc=np.empty((z,2),np.float32)
        projected=np.empty_like(spikes);qualified=np.empty_like(spikes);local=np.empty(z,np.float32)
        on=np.empty_like(ew);winner=np.empty(n,np.float32);tag=np.empty(n,np.int64)
        marks=np.zeros(n,np.uint8);dirty=np.empty(n,np.int64);wm=np.zeros(n,np.uint8);wd=np.empty(n,np.int64)
        stats=np.zeros(13,np.int64)
        old_release=0.;release=1.
        for i in range(10):
            if i==1:spikes[1,3]=f(.123)
            if i==2:chem[0,2]=f(.9) # load ignored
            if i==3:chem[2,0]=f(.2)
            if i==4:release=.73
            if i==5:weights[1]=f(.52)
            if i==6:spikes[0]=rng.uniform(0,1, n)
            if i==7:spikes[0,7]=f(.77)
            if i==8:spikes[2,12]=f(.9)
            # Alternate dense and indexed to exercise cache continuity.
            indexed=i!=8
            args=(spikes,weights,chem,None,targets,ew,head,nxt,degree,prev,oldw,oldc,
                  projected,qualified,local,on,winner,tag,marks,dirty,wm,wd,stats)
            self.assertEqual(self.lib.zano_field_prepare(n,z,k,indexed,int(i>0),1,0,release,old_release,*map(ptr,args)),0)
            ref=np.zeros_like(spikes);qref=np.empty_like(spikes)
            for q in range(z):
                for s in range(n):
                    for j in range(k):
                        d=targets[q,s,j];ref[q,d]=f(ref[q,d]+f(spikes[q,s]*ew[q,s,j]))
                a,d,_=chem[q]
                ratio=f(d/f(.35));g=f(min(a,f(1))/f(f(1)+f(ratio*ratio)))
                np.testing.assert_equal(local[q].view(np.uint32),g.view(np.uint32))
                for d in range(n):qref[q,d]=f(f(f(ref[q,d]*weights[q])*g)*f(release))
            np.testing.assert_array_equal(projected.view(np.uint32),ref.view(np.uint32))
            np.testing.assert_array_equal(qualified.view(np.uint32),qref.view(np.uint32))
            np.testing.assert_array_equal(winner.view(np.uint32),qref.max(axis=0).view(np.uint32))
            np.testing.assert_array_equal(tag,np.where(qref.max(axis=0)>0,qref.argmax(axis=0),-1))
            np.testing.assert_array_equal(on.view(np.uint32),(np.minimum(spikes,1)[:,:,None]*ew).view(np.uint32))
            if i in (1,7):
                self.assertEqual((stats[1],stats[2],stats[8],stats[9]),(k,1,1,1))
            if i==2:self.assertEqual((stats[0],stats[6],stats[8],stats[9]),(0,0,0,0))
            if i==4:self.assertEqual((stats[0],stats[8],stats[9]),(0,z*n,n))
            self.assertFalse(marks.any());self.assertFalse(wm.any())
            old_release=release
        self.assertEqual(self.lib.zano_changed_rows(n,z,1,ptr(spikes),ptr(prev)),0)


class FieldPolicyTests(unittest.TestCase):
    def test_causal_exploration_measured_refresh(self):
        p=FieldCostPolicy()
        self.assertEqual(p.choose(0,8),(None,"dense","unchanged"))
        key,mode,reason=p.choose(1,8)
        self.assertEqual((mode,reason),("indexed","explore_indexed"))
        p.observe(key,mode,10)
        key,mode,reason=p.choose(1,8)
        self.assertEqual((mode,reason),("dense","explore_dense"))
        p.observe(key,mode,30)
        for _ in range(6):
            key,mode,reason=p.choose(1,8)
            self.assertEqual((mode,reason),("indexed","measured"))
            p.observe(key,mode,10)
        self.assertEqual(p.choose(1,8)[1:],("dense","refresh"))
        self.assertEqual(p.choose(8,8)[1],"indexed")
        with self.assertRaises(ValueError):p.choose(4,3)


if __name__=="__main__":unittest.main()
