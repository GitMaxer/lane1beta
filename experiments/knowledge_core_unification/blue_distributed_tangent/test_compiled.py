import unittest
from dataclasses import replace
import numpy as np
from ..hkb.bound_world import HOME,PATHS,record
from ..hkb.contract import Query,decode,encode,LABELS
from ..hkb.superposition import address
from .coupled_world import calibration,held,truth
from .coupled import freeze,read as reference
from .memory import TangentMemory
from .plan import PagePlan
from .compiled import PathPlan,VerifiedPage,read

class CompiledTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        b,cls.maps,_=calibration(9683)
        cls.theta=freeze(b,HOME,("a","b"))
    def test_exact_parity_lean_and_dense(self):
        b,states,q=held(9683,16)
        m=TangentMemory.acquire(b,("sense",),width=256)
        plans={};certs={}
        for page in m.pages:
            full=PagePlan.compile(m,page);plan=PagePlan.compile(m,page,lean=True)
            self.assertLess(plan.nbytes(),full.nbytes())
            cert=VerifiedPage.certify(m,page,plan)
            for s in page.slots:plans[s.key]=plan;certs[s.key]=cert
        for who,p in q.items():
            k=address(Query.parse(p));mask=next(s.mask for page in m.pages for s in page.slots if s.key==k)
            for path in PATHS:
                pp=PathPlan.compile(self.theta,path,mask)
                a=read(m,self.theta,p,pp,plans[k],certs[k]);r=reference(m,self.theta,p,path)
                self.assertEqual(a[:2],r[:2]);self.assertEqual(a[0],"inferred")
                np.testing.assert_allclose([v for _,v in a[2]],[v for _,v in r[2]],atol=1e-10,rtol=0)
    def test_reuse_operator_but_reject_stale_certificate(self):
        b,states,q=held(9683,8);p=q["held-0"];k=address(Query.parse(p))
        m=TangentMemory.acquire(b,("sense",));page=next(x for x in m.pages if any(s.key==k for s in x.slots))
        plan=PagePlan.compile(m,page,lean=True);cert=VerifiedPage.certify(m,page,plan)
        mask=next(s.mask for s in page.slots if s.key==k);path=PathPlan.compile(self.theta,PATHS[0],mask)
        a=read(m,self.theta,p,path,plan,cert)
        state={i:tuple(np.roll(v,1)) for i,v in states["held-0"].items()};record(b,"obs-held-0","held-0",state,1)
        self.assertEqual(read(m,self.theta,p,path,plan,cert)[0],"stale")
        m=m.refresh();newpage=next(x for x in m.pages if any(s.key==k for s in x.slots))
        self.assertEqual(read(m,self.theta,p,path,plan,cert)[0],"stale_certificate")
        fresh=VerifiedPage.certify(m,newpage,plan);r=read(m,self.theta,p,path,plan,fresh)
        self.assertEqual(r[0],"inferred");self.assertNotEqual(a[2],r[2])
        for i,v in truth(state,self.maps,PATHS[0]).items():np.testing.assert_allclose(dict(r[2])[LABELS[i]],v,atol=1e-10)
    def test_bad_path_and_nonlinear_hint(self):
        b,states,q=held(9683,4);p=q["held-0"];k=address(Query.parse(p))
        m=TangentMemory.acquire(b,("sense",));page=m.pages[0];plan=PagePlan.compile(m,page,lean=True)
        cert=VerifiedPage.certify(m,page,plan);mask=next(s.mask for s in page.slots if s.key==k)
        pp=PathPlan.compile(self.theta,PATHS[0],mask)
        bad=replace(pp,map_bytes=bytes(len(pp.map_bytes)))
        self.assertEqual(read(m,self.theta,p,bad,plan,cert)[0],"stale_path")
        obj=decode(p);i=next(iter(states["held-0"]));obj["micro"]={LABELS[i]:[.2,.3,.5]};obj["levels"]={LABELS[i]:(i*7+1)%64}
        self.assertEqual(read(m,self.theta,encode(obj),pp,plan,cert)[0],"nonlinear_condition_unsupported")
if __name__=="__main__":unittest.main()
