import unittest
import numpy as np
from .paired_physical_embedding import PairEmbedding
from .physical_domain_inventory import build_geometry,empty as inventory,add
from .cue_domain_ledger import empty,attach,query
from .prepared_cue_domain_ledger import CueAuthority

class TestObservedCueAuthority(unittest.TestCase):
    def test_acquire_current_exact_pair_atomic(self):
        model=PairEmbedding(np.zeros(4),np.ones(4),np.eye(4),np.ones(4));a=np.array([1.,0,0,0]);b=-a
        cal=[(f'c{i}',f'p{i}',a,a) for i in range(3)]+[(f'd{i}',f'q{i}',b,b) for i in range(3)]
        g=build_geometry('a'*64,('fit-record',),('fit-person',),model,4,np.stack((a,b)),cal);gp=g.digest();o=inventory(g,gp)
        for i,z in enumerate([a,a,b,b]):o=add(g,o,f's{i}',f'u{i}',z,z,expected_geometry=gp,expected_owner=o.digest())
        kw=dict(expected_geometry=gp,expected_owner=o.digest());l=empty(g,o,**kw);x,y,z=np.eye(64)[:3]
        l=attach(g,o,l,'s0',x,**kw,expected_ledger=l.digest());l=attach(g,o,l,'s2',y,**kw,expected_ledger=l.digest())
        ca=CueAuthority(g,o,l,**kw,expected_ledger=l.digest());p=ca.pin();policy=dict(min_support=.9,temp=.05,max_candidates=2)
        old=ca.query(x,expected_pin=p,**policy);self.assertIsNone(ca.query(z,expected_pin=p,**policy))
        good=('s1',a,a,z)
        for invalid in [('s3',a,a,z),('unknown',a,a,z),('s0',a,a,x)]:
            with self.assertRaises(ValueError):ca.observe_batch([good,invalid],expected_pin=p)
            self.assertEqual(p,ca.pin());self.assertEqual(old,ca.query(x,expected_pin=p,**policy));self.assertIsNone(ca.query(z,expected_pin=p,**policy))
        q=ca.observe_batch([good],expected_pin=p)
        self.assertEqual(q.inventory,p.inventory);self.assertEqual(q.geometry,p.geometry);self.assertEqual(q.generation,1)
        canonical=attach(g,o,l,'s1',z,**kw,expected_ledger=l.digest())
        self.assertEqual(q.ledger,canonical.digest())
        self.assertEqual(ca.query(z,expected_pin=q,**policy),query(g,o,canonical,z,**kw,expected_ledger=canonical.digest(),**policy))
        self.assertIsNone(ca.requalify(old,x,expected_pin=p,expected_candidate=old.digest(),**policy))
        with self.assertRaises(ValueError):ca.observe_batch([('s3',b,b,z)],expected_pin=p)
        self.assertEqual(q,ca.pin())
        v=ca.revoke('s1',expected_pin=q);self.assertIsNone(ca.query(z,expected_pin=v,**policy))
        with self.assertRaises(ValueError):ca.observe_batch([good],expected_pin=v)
