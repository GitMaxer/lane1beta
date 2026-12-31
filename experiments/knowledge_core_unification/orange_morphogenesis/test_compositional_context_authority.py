import unittest
from dataclasses import replace
import numpy as np
from .corpus_context_bank import Packet,ContextBank
from .compositional_context_authority import ContextComposer,CompositionalAuthority
from .paired_physical_embedding import PairEmbedding
from .physical_domain_inventory import build_geometry,empty,add
from .prepared_physical_domains import DomainAuthority
class TestCompositionalAuthority(unittest.TestCase):
    def test_exact_witness_current_both_sources(self):
        keys=np.eye(64)[:5];proj=np.eye(5);fit=[Packet.observe('textfit',[[0,1,2,3,4,0,1,2]])];a=Packet.observe('a',[[0,1,0,1]]);b=Packet.observe('b',[[0,2,0,1]]);c=Packet.observe('c',[[3,4,3,4]]);d=Packet.observe('d',[[3,4,3,4]])
        bank=ContextBank(keys,proj,fit,[a,b,c,d],min_sources=1,radius=1);comp=ContextComposer(bank,np.ones(5));z=comp.compose([keys[0]],expected_pin=bank.pin());self.assertIsNotNone(z)
        model=PairEmbedding(np.zeros(4),np.ones(4),np.eye(4),np.ones(4));x=np.array([1.,0,0,0]);y=-x
        cal=[(f'c{i}',f'p{i}',x,x) for i in range(3)]+[(f'd{i}',f'q{i}',y,y) for i in range(3)]
        g=build_geometry('a'*64,('fit-record',),('fit-person',),model,4,np.stack((x,y)),cal);gp=g.digest();o=empty(g,gp)
        for i,v in enumerate([x,x,y,y]):o=add(g,o,f's{i}',f'u{i}',v,v,expected_geometry=gp,expected_owner=o.digest())
        da=DomainAuthority(g,o,expected_geometry=gp,expected_owner=o.digest());dp=da.pin()
        self.assertIsNone(da.witness('s0',y,y,expected_pin=dp))
        obs=[('s0',x,x,[keys[0]]),('s2',y,y,[keys[3]])]
        auth=CompositionalAuthority(comp,da,obs);p=auth.pin();q=auth.query([keys[0]],expected_pin=p,min_support=.9,max_candidates=1);rr=da.admit(x,x,expected_pin=da.pin());ss=da.admit(y,y,expected_pin=da.pin())
        self.assertIsNotNone(q);self.assertIsNotNone(auth.qualify(q,[keys[0]],rr,x,x,expected_pin=p));self.assertIsNone(auth.qualify(q,[keys[0]],ss,y,y,expected_pin=p));self.assertIsNone(auth.qualify(replace(q,support=.1),[keys[0]],rr,x,x,expected_pin=p))
        self.assertEqual(auth.qualify_prepared(q,[keys[0]],rr,x,x,expected_pin=p),auth.qualify(q,[keys[0]],rr,x,x,expected_pin=p))
        self.assertIsNone(auth.qualify_prepared(replace(q,support=.1),[keys[0]],rr,x,x,expected_pin=p))
        self.assertIsNone(auth.qualify_prepared(q,[keys[1]],rr,x,x,expected_pin=p))
        self.assertIsNone(auth.qualify_prepared(q,[keys[0]],rr,y,y,expected_pin=p))
        bank.revoke('a',expected_pin=bank.pin());self.assertIsNone(auth.qualify(q,[keys[0]],rr,x,x,expected_pin=p));self.assertIsNone(auth.qualify_prepared(q,[keys[0]],rr,x,x,expected_pin=p))
        pp=auth.refresh(expected_pin=p);qq=auth.query([keys[0]],expected_pin=pp,min_support=.9,max_candidates=1);self.assertIsNotNone(qq);self.assertIsNotNone(auth.qualify(qq,[keys[0]],rr,x,x,expected_pin=pp))
        da.revoke('s0',expected_pin=da.pin());self.assertIsNone(auth.qualify(qq,[keys[0]],rr,x,x,expected_pin=pp));ppp=auth.refresh(expected_pin=pp);self.assertIsNone(auth.query([keys[0]],expected_pin=ppp,min_support=.9,max_candidates=1))
    def test_nested_prefix_same_source_generation(self):
        keys=np.eye(64)[:5];proj=np.concatenate((np.eye(5),2*np.eye(5)),axis=1);fit=[Packet.observe('textfit',[[0,1,2,3,4,0,1,2]])];a=Packet.observe('a',[[0,1,0,1]]);b=Packet.observe('b',[[0,2,0,1]]);c=Packet.observe('c',[[3,4,3,4]])
        bank=ContextBank(keys,proj,fit,[a,b,c],min_sources=1,radius=1);p=bank.pin();r=bank.admit(keys[0],expected_pin=p)
        np.testing.assert_array_equal(bank.resolve_prefix(r,keys[0],5,expected_pin=p),bank.resolve(r,keys[0],expected_pin=p)[:5])
        narrow=ContextComposer(bank,np.ones(5),width=5,block_size=5);wide=ContextComposer(bank,np.ones(5),width=10,block_size=5);cu=[keys[0],keys[1]]
        a0,x=narrow.compose(cu,expected_pin=p);b0,y=wide.compose(cu,expected_pin=p)
        np.testing.assert_allclose(x,y[:5]/np.linalg.norm(y[:5]),atol=1e-14)
        self.assertNotEqual(a0.coordinate_pin,b0.coordinate_pin);self.assertEqual(a0.word_receipts,b0.word_receipts)
        self.assertIsNone(narrow.resolve(b0,cu,expected_pin=p))
        bank.revoke('a',expected_pin=p);self.assertIsNone(narrow.resolve(a0,cu,expected_pin=p));self.assertIsNone(wide.resolve(b0,cu,expected_pin=p))
