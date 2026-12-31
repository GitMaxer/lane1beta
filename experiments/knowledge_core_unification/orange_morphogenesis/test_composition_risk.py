import unittest
from dataclasses import replace
from . import test_revision_intervention as fixtures
from .intervention_geometry import Observation
from .composition_risk import RiskLedger

class RiskTest(unittest.TestCase):
    def test_exact_and_revoke(self):
        f=fixtures.RevisionTest();f.setUp();owner=f.build();pin=owner.digest();r=RiskLedger.start(owner,expected_owner=pin)
        zero=tuple([0.]*256)
        for k,v in (((7,),f.a),((8,),f.b)):
            obs=tuple(Observation(f'uq:{k}:{i}',k,zero,v) for i in range(8));r=r.add(owner,k,obs,expected_owner=pin,expected_ledger=r.digest())
        p=r.digest();a=r.read(owner,((7,),(8,)),expected_owner=pin,expected_ledger=p);self.assertEqual(a.vector,tuple(x+y for x,y in zip(f.a,f.b)))
        g=owner.revoke('af-0',expected_digest=pin);re=r.refresh(owner,g,expected_old=pin,expected_new=g.digest(),expected_ledger=p);self.assertIsNone(re.read(g,((7,),),expected_owner=g.digest(),expected_ledger=re.digest()).vector);self.assertEqual(re.read(g,((8,),),expected_owner=g.digest(),expected_ledger=re.digest()).vector,f.b)
        self.assertEqual(r.read(g,((8,),),expected_owner=g.digest(),expected_ledger=p).status,'foreign_generation')
        forged=replace(r,records=r.records[::-1]);self.assertEqual(forged.read(owner,((7,),),expected_owner=pin,expected_ledger=forged.digest()).status,'foreign_generation')
