import unittest
from dataclasses import replace
from .scope_memory import Theta,Memory,Witness,ScopePages,insertion

class ScopeMemoryTests(unittest.TestCase):
    def setup(self):
        t=Theta(256,123,("fiction","reported"))
        a=Witness("a","g1",(1,2,9),(1,2,6,7,9),"fiction")
        b=Witness("b","g2",(3,4,9),(3,4,6,7,9),"fiction")
        return t,a,b
    def test_acquisition_independence_revision_conflict_revoke(self):
        t,a,b=self.setup()
        empty=Memory(t);m=empty.acquire(a)
        q=(20,21,6,7,9)
        self.assertEqual(empty.read(q).status,"unknown")
        self.assertEqual(m.read(q).status,"insufficient")
        with self.assertRaises(ValueError):m.acquire(replace(a,source="alias",group="alias"))
        full=m.acquire(b)
        self.assertEqual(full.read(q,joint=True).candidate,"fiction")
        changed=full.acquire(replace(a,revision=1,label="reported"),expected_prior=0)
        self.assertEqual(changed.read(q,joint=True).status,"conflict")
        repaired=changed.acquire(replace(b,revision=1,label="reported"),expected_prior=0)
        self.assertEqual(repaired.read(q,joint=True).candidate,"reported")
        self.assertEqual(full.read(q,joint=True).candidate,"fiction")
        cut=repaired.revoke("a",1)
        self.assertEqual(cut.read(q,joint=True).status,"insufficient")
        with self.assertRaises(ValueError):cut.acquire(replace(a,revision=0))
        self.assertFalse(repaired.read(q,joint=True).fact_authority)
    def test_page_layout_integrity_and_fixed_theta(self):
        t,a,b=self.setup()
        m=Memory(t).acquire(a).acquire(b)
        p=ScopePages.build(m)
        q=(20,21,6,7,9)
        self.assertEqual(p.read(m,q).candidate,"fiction")
        self.assertEqual(replace(p,generation="bad").read(m,q).status,"stale_layout")
        revised=m.acquire(replace(a,revision=1,label="reported"),expected_prior=0)
        self.assertFalse(p.current(revised))
        self.assertEqual(p.read(revised,q).status,"conflict")
        self.assertFalse(p.read(m,q).execution_permitted)
    def test_terminal_marker_and_immutability(self):
        t,a,b=self.setup()
        self.assertEqual(insertion(a.plain,a.marked),((6,7),(9,)))
        m=Memory(t).acquire(a).acquire(b)
        self.assertEqual(m.read((1,6,7,2,9)).status,"unknown")
        with self.assertRaises(ValueError):replace(a,plain=[1,2,9])
        with self.assertRaises(ValueError):replace(a,marked=(True,2,9))

if __name__=="__main__":unittest.main()
