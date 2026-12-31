import unittest
from dataclasses import replace
import numpy as np
from .corpus_context_bank import Packet,ContextBank
class TestContextBank(unittest.TestCase):
    def test_receipt_and_source_lifecycle(self):
        keys=np.eye(64)[:5];proj=np.eye(5);fit=[Packet.observe('fit',[[0,1,2,3,4,0,1,2]])];a=Packet.observe('a',[[0,1,0,1]]);b=Packet.observe('b',[[0,2,0,1]]);c=Packet.observe('c',[[3,4,3,4]]);d=Packet.observe('d',[[3,4,3,4]])
        bank=ContextBank(keys,proj,fit,[a,b,c,d],min_sources=1,radius=1);p=bank.pin()
        r=bank.admit(keys[0],expected_pin=p);s=bank.admit(keys[3],expected_pin=p);self.assertIsNotNone(r);self.assertIsNotNone(s);x=bank.resolve(r,keys[0],expected_pin=p);y=bank.resolve(s,keys[3],expected_pin=p)
        self.assertIsNone(bank.admit((keys[0]+keys[1])/2,expected_pin=p));self.assertIsNone(bank.resolve(replace(r,row=1),keys[0],expected_pin=p))
        with self.assertRaises(ValueError):bank.add(replace(Packet.observe('bad',[[0,1]]),pin='wrong'),expected_pin=p)
        self.assertEqual(p,bank.pin());v=bank.revoke('a',expected_pin=p);self.assertIsNone(bank.resolve(r,keys[0],expected_pin=p))
        rr=bank.admit(keys[0],expected_pin=v);ss=bank.admit(keys[3],expected_pin=v);self.assertIsNotNone(rr);self.assertFalse(np.array_equal(x,bank.resolve(rr,keys[0],expected_pin=v)));np.testing.assert_array_equal(y,bank.resolve(ss,keys[3],expected_pin=v))
        ref=ContextBank(keys,proj,fit,[b,c,d],min_sources=1,radius=1);z=ref.admit(keys[0],expected_pin=ref.pin());np.testing.assert_array_equal(bank.resolve(rr,keys[0],expected_pin=v),ref.resolve(z,keys[0],expected_pin=ref.pin()))
        with self.assertRaises(ValueError):bank.add(a,expected_pin=v)
        n=bank.add(Packet.observe('e',[[0,1,0,1]]),expected_pin=v);self.assertNotEqual(v,n)
        t=bank.revoke('fit',expected_pin=n);self.assertIsNone(bank.admit(keys[3],expected_pin=t))
    def test_duplicate_geometry_refuses(self):
        keys=np.eye(64)[:3];keys[1]=keys[0];fit=[Packet.observe('fit',[[0,1,2,1]])];s=Packet.observe('s',[[0,1,2,1]])
        b=ContextBank(keys,np.eye(3),fit,[s],min_sources=1,radius=1)
        self.assertIsNone(b.admit(keys[0],expected_pin=b.pin()))
    def test_atomic_swap_complete_exact(self):
        keys=np.eye(64)[:5];proj=np.eye(5);fit=[Packet.observe('fit',[[0,1,2,3,4,0,1,2]])];a=Packet.observe('a',[[0,1,0,1]]);b=Packet.observe('b',[[0,2,0,1]]);c=Packet.observe('c',[[3,4,3,4]]);d=Packet.observe('d',[[3,4,3,4]])
        bank=ContextBank(keys,proj,fit,[a,b,c],min_sources=1,radius=1);p=bank.pin();before=bank.diagnostic_state()
        for bad,oldpin in [(replace(d,pin='corrupt'),a.pin),(d,'stale')]:
            with self.assertRaises(ValueError):bank.replace('a',bad,expected_pin=p,expected_old=oldpin)
            self.assertEqual(p,bank.pin());self.assertEqual(before,bank.diagnostic_state())
        q=bank.replace('a',d,expected_pin=p,expected_old=a.pin);ref=ContextBank(keys,proj,fit,[b,c,d],min_sources=1,radius=1)
        self.assertNotEqual(p,q);self.assertEqual(bank.diagnostic_state(),ref.diagnostic_state())
        with self.assertRaises(ValueError):bank.add(a,expected_pin=q)
