import unittest
from dataclasses import replace
if __package__:
    from .authority import QualifiedPacket
else:
    from authority import QualifiedPacket
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory

class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w=world(37501,12);cls.m=Memory.acquire(cls.w.body,('sense',),seed=27501)
        cls.key=(*HOME,'sense','agent',sorted(cls.w.states)[0],'patient')
    def test_exact(self):
        q=QualifiedPacket.issue(self.m,self.key);self.assertEqual(q.validate(self.m),q.packet)
        for altered in (replace(q,owner='other'),replace(q,generation='b'*64),replace(q,packet=replace(q.packet,payload=b'0'*len(q.packet.payload))),replace(q,pins=()),replace(q,field_mask=0)):
            with self.assertRaises(ValueError):altered.validate(self.m)
    def test_refused(self):
        for k in (self.key[:5]+('never-observed',)+self.key[6:],self.key[:1]+('never-context',)+self.key[2:]):
            with self.assertRaises(ValueError):QualifiedPacket.issue(self.m,k)
    def test_cross_owner(self):
        q=QualifiedPacket.issue(self.m,self.key);w=world(37503,12);m=Memory.acquire(w.body,('sense',),seed=27501)
        with self.assertRaises(ValueError):q.validate(m)
    def test_z_revocation(self):
        q=QualifiedPacket.issue(self.m,self.key)
        self.w.body.revoke(q.pins[0]);self.assertFalse(self.m.current())
        with self.assertRaises(ValueError):q.validate(self.m)
        with self.assertRaises(ValueError):q.validate(self.m.refresh())
if __name__=='__main__':unittest.main()
