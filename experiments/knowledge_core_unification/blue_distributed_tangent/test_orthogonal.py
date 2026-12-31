import unittest
from dataclasses import replace
import numpy as np
from ..hkb.bound_world import world,record,HOME,PATHS
from ..hkb.contract import Query,LABELS
from ..hkb.superposition import address,values
from .memory import TangentMemory
from .orthogonal import OrthoMemory,OrthoPage,assignment
from .coupled_world import calibration,held,truth
from .coupled import freeze,read

class OrthogonalTests(unittest.TestCase):
    def test_exact_capacity_and_no_interference(self):
        for width in (256,512):
            w=world(9751,40);m=OrthoMemory.acquire(w.body,("sense",),width=width,seed=9751)
            t=TangentMemory.acquire(w.body,("sense",),width=width,seed=9751)
            for page in m.pages:
                a=page.design(m.seed);np.testing.assert_allclose(a.T@a,np.eye(a.shape[1]),atol=1e-12)
                self.assertEqual(len(set(assignment(width,m.seed,tuple((s.key,s.mask) for s in page.slots)))),a.shape[1])
                for s in page.slots:
                    np.testing.assert_allclose(values(m.recover(s.key)[1]),values(t.recover(s.key)[1]),atol=1e-10)
    def test_local_delta_and_integrity(self):
        w=world(9751,32);m=OrthoMemory.acquire(w.body,("sense",))
        k=address(Query.parse(w.queries["held-0"]));keys=tuple(address(Query.parse(p)) for p in w.queries.values())
        pre=m.read_batch(keys);state={i:tuple(np.roll(v,1)) for i,v in w.states["held-0"].items()};record(w.body,"obs-held-0","held-0",state,1)
        self.assertEqual(m.recover(k)[0],"stale")
        n=m.refresh();after=n.read_batch(keys)
        self.assertEqual(sum(r[1] for r in n.updates),1)
        for j in keys:
            if j!=k:np.testing.assert_allclose(values(pre[j][1]),values(after[j][1]),atol=1e-12)
        p=n.pages[0];bad=replace(n,pages=(OrthoPage(p.slots,bytes(len(p.signal))),)+n.pages[1:])
        self.assertEqual(bad.recover(k)[0],"interference")
    def test_actual_coupled_operators_unchanged(self):
        b,maps,_=calibration(9751);theta=freeze(b,HOME,("a","b"));b,states,queries=held(9751,8)
        m=OrthoMemory.acquire(b,("sense",))
        for who,q in queries.items():
            for path in PATHS:
                s,_,r=read(m,theta,q,path);self.assertEqual(s,"inferred")
                for i,v in truth(states[who],maps,path).items():np.testing.assert_allclose(dict(r)[LABELS[i]],v,atol=1e-10)
if __name__=="__main__":unittest.main()
