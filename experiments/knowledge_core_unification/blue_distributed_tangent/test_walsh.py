import unittest
from dataclasses import replace
import numpy as np
from ..hkb.bound_world import world,record,HOME,PATHS
from ..hkb.contract import Query,LABELS
from ..hkb.superposition import address,values
from .memory import TangentMemory,design
from .walsh import GramPlan,gram,layout_of,synthesis,adjoint,conjugate_gradient
from .compiled import PathPlan,VerifiedPage,read
from .coupled_world import calibration,held
from .coupled import freeze,read as reference

class WalshTests(unittest.TestCase):
    def test_exact_algebra_fresh_layouts(self):
        for seed in (9731,9733):
            for width in (256,512):
                w=world(seed,24);m=TangentMemory.acquire(w.body,("sense",),width=width,seed=seed)
                for page in m.pages:
                    layout=layout_of(page);a=design(page.slots,width,seed);rng=np.random.default_rng(seed)
                    x=rng.normal(size=a.shape[1]);v=rng.normal(size=width)
                    np.testing.assert_allclose(synthesis(x,width,seed,layout),a@x,atol=1e-12,rtol=0)
                    np.testing.assert_allclose(adjoint(v,width,seed,layout),a.T@v,atol=1e-12,rtol=0)
                    np.testing.assert_allclose(gram(width,seed,layout),a.T@a,atol=1e-12,rtol=0)
                    self.assertAlmostEqual(float(synthesis(x,width,seed,layout)@v),float(x@adjoint(v,width,seed,layout)),places=10)
    def test_gram_and_no_factor_cg(self):
        for seed in (9731,9733):
            for width in (256,512):
                w=world(seed,32);m=TangentMemory.acquire(w.body,("sense",),width=width,seed=seed)
                for page in m.pages:
                    ref=page.decode(seed);p=GramPlan.compile(m,page);status,actual=p.recover(m,page)
                    self.assertEqual(status,"recovered")
                    status,cg,iters=conjugate_gradient(m,page);self.assertEqual(status,"recovered")
                    for k in ref:
                        np.testing.assert_allclose(values(actual[k]),values(ref[k]),atol=1e-10,rtol=0)
                        np.testing.assert_allclose(values(cg[k]),values(ref[k]),atol=1e-10,rtol=0)
                    self.assertLessEqual(iters,2*sum(3*s.mask.bit_count() for s in page.slots))
    def test_corruption_and_reuse(self):
        w=world(9731,16);m=TangentMemory.acquire(w.body,("sense",));page=m.pages[0];plan=GramPlan.compile(m,page)
        self.assertEqual(replace(plan,lower=bytes(len(plan.lower))).recover(m,page)[0],"bad_plan")
        state={i:tuple(np.roll(v,1)) for i,v in w.states["held-0"].items()};record(w.body,"obs-held-0","held-0",state,1)
        self.assertEqual(plan.recover(m,page)[0],"stale")
        n=m.refresh();new=n.pages[0];self.assertEqual(plan.recover(n,new)[0],"recovered")
    def test_compiled_path_via_structured_gram(self):
        b,_,_=calibration(9731);p=freeze(b,HOME,("a","b"));b,_,q=held(9731,8)
        m=TangentMemory.acquire(b,("sense",));page=m.pages[0];plan=GramPlan.compile(m,page)
        cert=VerifiedPage.certify(m,page,plan);path=PathPlan.compile(p,PATHS[0],page.slots[0].mask)
        for packet in q.values():
            a=read(m,p,packet,path,plan,cert);r=reference(m,p,packet,PATHS[0]);self.assertEqual(a[:2],r[:2])
            np.testing.assert_allclose([v for _,v in a[2]],[v for _,v in r[2]],atol=1e-10,rtol=0)
if __name__=="__main__":unittest.main()
