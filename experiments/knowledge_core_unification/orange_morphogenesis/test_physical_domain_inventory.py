import unittest,numpy as np
from .paired_physical_embedding import PairEmbedding
from .physical_domain_inventory import build_geometry,empty,add,revoke,admit,resolve

class TestPhysicalInventory(unittest.TestCase):
    def test_receipt_revoke_and_geometry_block(self):
        model=PairEmbedding(np.zeros(4),np.ones(4),np.eye(4),np.ones(4));a=np.array([1.,0,0,0]);b=-a
        cal=[(f'c{i}',f'p{i}',a,a) for i in range(3)]+[(f'd{i}',f'q{i}',b,b) for i in range(3)]
        g=build_geometry('a'*64,('fit-record',),('fit-person',),model,4,np.stack((a,b)),cal);gp=g.digest();o=empty(g,gp)
        for i,z in enumerate([a,a,b,b]):
            o=add(g,o,f's{i}',f'u{i}',z,z,expected_geometry=gp,expected_owner=o.digest());self.assertIsNotNone(o)
        kw=dict(expected_geometry=gp,expected_owner=o.digest())
        x=admit(g,o,a,a,**kw);y=admit(g,o,b,b,**kw);self.assertIsNotNone(x);self.assertIsNotNone(y)
        self.assertIsNone(admit(g,o,a,b,**kw))
        self.assertEqual(resolve(g,o,x,a,a,**kw,expected_receipt=x.digest()),x.field)
        with self.assertRaises(ValueError):add(g,o,'new','p0',a,a,**kw)
        rev=revoke(g,o,'s0',**kw);rk=dict(expected_geometry=gp,expected_owner=rev.digest())
        self.assertIsNone(resolve(g,rev,x,a,a,**rk,expected_receipt=x.digest()));self.assertIsNone(admit(g,rev,a,a,**rk))
        fresh=admit(g,rev,b,b,**rk);self.assertEqual(fresh.field,y.field);self.assertEqual(fresh.proof,y.proof)
        with self.assertRaises(ValueError):add(g,rev,'s0','u0',a,a,**rk)
        invalid=revoke(g,rev,'fit-record',**rk)
        with self.assertRaises(ValueError):admit(g,invalid,b,b,expected_geometry=gp,expected_owner=invalid.digest())
