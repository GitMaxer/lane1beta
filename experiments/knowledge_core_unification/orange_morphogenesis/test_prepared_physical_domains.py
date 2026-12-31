import unittest,numpy as np
from .paired_physical_embedding import PairEmbedding
from .physical_domain_inventory import build_geometry,empty,add,admit,resolve,revoke
from .prepared_physical_domains import DomainAuthority
class TestPreparedPhysicalDomains(unittest.TestCase):
    def test_exact_parity_and_generation(self):
        model=PairEmbedding(np.zeros(4),np.ones(4),np.eye(4),np.ones(4));a=np.array([1.,0,0,0]);b=-a
        cal=[(f'c{i}',f'p{i}',a,a) for i in range(3)]+[(f'd{i}',f'q{i}',b,b) for i in range(3)]
        g=build_geometry('a'*64,('fit-record',),('fit-person',),model,4,np.stack((a,b)),cal);gp=g.digest();o=empty(g,gp)
        for i,z in enumerate([a,a,b,b]):o=add(g,o,f's{i}',f'u{i}',z,z,expected_geometry=gp,expected_owner=o.digest())
        d=DomainAuthority(g,o,expected_geometry=gp,expected_owner=o.digest());p=d.pin()
        for x,y in ((a,a),(b,b),(a,b)):
            slow=admit(g,o,x,y,expected_geometry=gp,expected_owner=o.digest());fast=d.admit(x,y,expected_pin=p);self.assertEqual(slow,fast)
        q=d.admit(a,a,expected_pin=p);self.assertEqual(d.resolve(q,a,a,expected_pin=p,expected_receipt=q.digest()),q.field)
        p1=d.revoke('s0',expected_pin=p);self.assertIsNone(d.resolve(q,a,a,expected_pin=p,expected_receipt=q.digest()))
        self.assertIsNone(d.admit(a,a,expected_pin=p1));self.assertIsNotNone(d.admit(b,b,expected_pin=p1))
        p2=d.revoke('fit-record',expected_pin=p1);self.assertIsNone(d.admit(b,b,expected_pin=p2))
