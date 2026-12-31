import unittest
from dataclasses import replace
from . import test_revision_intervention as fixtures
from .intervention_geometry import Observation
from .composition_risk import RiskLedger
from .prepared_risk import prepare

class PreparedRiskTest(unittest.TestCase):
    def test_exact_and_forged_stale(self):
        f=fixtures.RevisionTest();f.setUp();owner=f.build();pin=owner.digest();r=RiskLedger.start(owner,expected_owner=pin);zero=tuple([0.]*256)
        for k,v in (((7,),f.a),((8,),f.b)):
            obs=tuple(Observation(f'uq:{k}:{i}',k,zero,tuple(x+(.003*i if j==2 else 0.) for j,x in enumerate(v))) for i in range(8));r=r.add(owner,k,obs,expected_owner=pin,expected_ledger=r.digest())
        lp=r.digest();p=prepare(owner,r,expected_owner=pin,expected_ledger=lp);pp=p.digest();q=(((7,),),((8,),(7,),(8,)),((7,),(8,)),((9,),))
        self.assertEqual(p.measure_many(q,expected_owner=pin,expected_ledger=lp,expected_plan=pp),tuple(r.measure(owner,x,expected_owner=pin,expected_ledger=lp) for x in q))
        g=owner.revoke('af-0',expected_digest=pin);self.assertEqual(p.measure_many(q,expected_owner=g.digest(),expected_ledger=lp,expected_plan=pp),(None,)*len(q));forged=replace(p,records=p.records[::-1]);self.assertEqual(forged.measure_many(q,expected_owner=pin,expected_ledger=lp,expected_plan=forged.digest()),(None,)*len(q))
