"""Wave15A adversarial controls on experimental M and compiled operators."""
import unittest
from dataclasses import replace
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query
from ..hkb.superposition import address
from ..hkb.lattice import Field
from .coupled_world import calibration,held
from .coupled import freeze,read
from .memory import TangentMemory,TangentPage,design,free,_digest
from .plan import PagePlan
from .compiled import PathPlan,VerifiedPage,read as compiled

class IntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        b,_,_=calibration(9841);cls.p=freeze(b,HOME,("a","b"))
    def test_in_span_rehash_is_not_witness_authority(self):
        b,_,q=held(9841,4);m=TangentMemory.acquire(b,("sense",));packet=q["held-0"];k=address(Query.parse(packet))
        page=m.pages[0];rows=page.decode(m.seed)
        f=rows[k];rows[k]=Field(tuple((i,level,tuple(np.roll(p,1))) for i,level,p in f.rows))
        a=design(page.slots,m.width,m.seed);x=np.concatenate([free(rows[s.key]) for s in page.slots])
        fake=TangentPage(page.slots,(a@x).astype("<f8").tobytes());pages=(fake,)
        corrupt=replace(m,pages=pages,generation=_digest(m.owner,m.predicates,m.width,m.seed,pages))
        self.assertTrue(corrupt.content_current())
        self.assertEqual(corrupt.recover(k)[0],"recovered") # geometric integrity alone passes
        self.assertEqual(read(corrupt,self.p,packet,("a","b"))[0],"interference")
        plan=PagePlan.compile(corrupt,fake,lean=True)
        cert=VerifiedPage.certify(corrupt,fake,plan);path=PathPlan.compile(self.p,("a","b"),f.mask)
        self.assertEqual(compiled(corrupt,self.p,packet,path,plan,cert)[0],"interference")
        repaired=corrupt.refresh()
        self.assertEqual(read(repaired,self.p,packet,("a","b"))[0],"inferred")
        self.assertEqual(repaired.generation,m.generation)
        self.assertIsNot(repaired.pages[0],fake)
    def test_owner_clone_and_rehashed_plan_refuse(self):
        b,_,q=held(9841,4);m=TangentMemory.acquire(b,("sense",));clone=KnowledgeBody.loads(b.dumps())
        self.assertFalse(replace(m,owner=clone).current())
        swapped=replace(self.p,calibration=KnowledgeBody.loads(self.p.calibration.dumps()))
        self.assertFalse(swapped.current())
        k=address(Query.parse(q["held-0"]));page=m.pages[0]
        plan=PagePlan.compile(m,page,lean=True);cert=VerifiedPage.certify(m,page,plan)
        pp=PathPlan.compile(self.p,("a","b"),page.slots[0].mask)
        # Replacing without compile-only seal must not pass even if bytes hash.
        self.assertEqual(compiled(m,self.p,q["held-0"],replace(pp),plan,cert)[0],"stale_path")
        self.assertEqual(compiled(m,self.p,q["held-0"],pp,replace(plan),cert)[0],"bad_plan")
        self.assertEqual(compiled(m,self.p,q["held-0"],pp,plan,replace(cert))[0],"stale_certificate")
if __name__=="__main__":unittest.main()
