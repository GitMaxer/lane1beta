import unittest
from dataclasses import replace
from factored_count_demo import *

class Tests(unittest.TestCase):
    def test_pinned_source(self):self.assertEqual(verify_sources(),6)
    def test_24_calls_actual_parity(self):
        r=run();self.assertEqual(len(r['cases']),24)
        for x in r['cases']:
            self.assertFalse(x['result']['status']=='refused' and x['purpose']!='stale_revision')
    def test_owner_wrong_intent(self):
        w,p,sep=fixture('triangle',4);b=bind_hkb_read(core.read)
        q=CountRequest(p,sep,CountPurpose.COUNT)
        with self.assertRaises(ValueError):dispatch_count(b,w,q,expected_owner='wrong',work_budget=200000,limits=FactorizedBudget(),method='separator',qualification='full_cartesian')
        with self.assertRaises(ValueError):replace(q,purpose=CountPurpose.SELECTED).intent()
        with self.assertRaises(ValueError):replace(q,purpose='count').intent()
    def test_source_filter_cannot_hide_functional_conflict(self):
        # two observations in functional slot, one outside requested source
        w,p,sep=fixture('triangle',4)
        roles=tuple(core.Role(r.name,r.domain,r.target,r.name=='ab') for r in w.roles)
        fs=tuple(f for f in w.facts if f.role!='ab')+(core.Fact('x','scope','a00','ab','b00','source'),core.Fact('y','scope','a00','ab','b01','other'))
        w=core.Map(dict(w.entities),roles,fs)
        p=replace(p,generation=w.version,scope_version=w.scope_versions['scope'],atoms=tuple(replace(a,source_group='source')if a.role=='ab' else a for a in p.atoms))
        q=CountRequest(p,sep,CountPurpose.COUNT)
        r=dispatch_count(bind_hkb_read(core.read),w,q,expected_owner='detached',work_budget=200000,limits=FactorizedBudget(),method='separator',qualification='full_cartesian')
        self.assertTrue(r.count_independently_verified);self.assertEqual(r.pattern_count,0);self.assertEqual(oracle(w,p),{})
if __name__=='__main__':unittest.main()
