import unittest,numpy as np
from hmce_identity_factor import OpaqueIdentityFactor,ib,tg

def witness(binding,sid,rev,tag,literal,role='giver',group='g',prior=None):
 raw=f'entity[{tag}] name[{literal}] {role}'.encode();loc=raw.index(literal.encode(),raw.index(b'name['));rr=raw.index(role.encode(),loc+len(literal.encode()));p=binding.register(sid,rev,group,raw,prior);o=tg.Observation(sid,rev,raw,tg.Span(loc,loc+len(literal.encode())),role=tg.Span(rr,rr+len(role.encode())));return o,p
class OpaqueTests(unittest.TestCase):
 def test_alias_homonym_and_stale(self):
  b=ib.IdentityBinding();a=OpaqueIdentityFactor(b,9131,516);o,p=witness(b,'s0',0,'a','Alice');a.set_reference(o,p);r=a.issue(o,p);self.assertTrue(np.all(r.vector()==1));u,q=witness(b,'s1',0,'a','Alicia','receiver','h');v,s=witness(b,'s2',0,'b','Alice');z=a.issue(u,q);w=a.issue(v,s);self.assertEqual(z.values,r.values);self.assertNotEqual(w.values,r.values);self.assertIsNone(b.candidates('Alice').authorized_digest);x=np.random.default_rng(42).normal(size=516);self.assertTrue(np.array_equal(a.apply(z,u,q,a.apply(z,u,q,x)),x));b.revoke('s0',p);self.assertFalse(a.current(r,o,p));self.assertTrue(a.current(z,u,q));other=OpaqueIdentityFactor(b,9131,516);self.assertFalse(other.current(z,u,q));self.assertEqual(a.issue(u,q).values,z.values)
  with self.assertRaises(ValueError):a.issue(o,p)
 def test_revision_and_wrong_pin(self):
  b=ib.IdentityBinding();a=OpaqueIdentityFactor(b,9133,64);o,p=witness(b,'s',0,'a','Alex');z=a.issue(o,p);u,q=witness(b,'s',1,'b','Alex',prior=0);self.assertFalse(a.current(z,o,p));self.assertTrue(a.current(a.issue(u,q),u,q));self.assertFalse(a.current(z,u,q));
  with self.assertRaises(ValueError):a.issue(u,p)
  with self.assertRaises(ValueError):a.set_reference(u,q)
if __name__=='__main__':unittest.main()
