import unittest,numpy as np
from identity_binding import *
from typed_geometry import Span,TypedAtlas64
def source(tag,literal,role='giver'):
    raw=f'entity[{tag}] name[{literal}] {role}'.encode();loc=raw.index(literal.encode(),raw.index(b'name['));rr=raw.index(role.encode(),loc+len(literal.encode()))
    return raw,Span(loc,loc+len(literal.encode())),Span(rr,rr+len(role.encode()))
def obs(s,r,raw,span,role):return Observation(s,r,raw,span,role=role)
class Binding(unittest.TestCase):
 def test_same_literal_different_tags_refuse_candidate(self):
    a=IdentityBinding();raw,x,y=source('one','Alice');p=a.register('s1',0,'g1',raw)
    raw2,u,v=source('two','Alice');q=a.register('s2',0,'g2',raw2)
    self.assertEqual(a.candidates('Alice').status,'ambiguous')
    self.assertIsNone(a.candidates('Alice').authorized_digest)
    ar=a.explicit(obs('s1',0,raw,x,y),p);br=a.explicit(obs('s2',0,raw2,u,v),q)
    self.assertNotEqual(ar.authorized_digest,br.authorized_digest)
 def test_explicit_alias_stable_and_role_residual_unchanged(self):
    a=IdentityBinding();t=TypedAtlas64(42);ra,x,y=source('one','Alice','giver');rb,u,v=source('one','Alicia','receiver')
    p=a.register('s1',0,'g1',ra);q=a.register('s2',0,'g2',rb)
    r=a.detached_anchor(t,obs('s1',0,ra,x,y),p);s=a.detached_anchor(t,obs('s2',0,rb,u,v),q)
    self.assertTrue(np.array_equal(r['typed'][:20],s['typed'][:20]))
    self.assertFalse(np.array_equal(r['typed'][20:],s['typed'][20:]));self.assertTrue(r['residual_equal']and s['residual_equal'])
 def test_revision_and_revocation(self):
    a=IdentityBinding();r,x,y=source('one','A');p=a.register('s1',0,'g1',r)
    r2,u,v=source('two','A');q=a.register('s1',1,'g1',r2,0)
    with self.assertRaises(ValueError):a.explicit(obs('s1',0,r,x,y),p)
    a.revoke('s1',q);self.assertEqual(a.candidates('A').status,'unknown')
    with self.assertRaises(ValueError):a.explicit(obs('s1',1,r2,u,v),q)
 def test_same_group_not_independent_and_no_literal_authority(self):
    a=IdentityBinding();r,x,y=source('one','A');p=a.register('s1',0,'g',r);q=a.register('s2',0,'g',r)
    self.assertEqual(a.candidates('A').status,'single_group_candidate');self.assertIsNone(a.candidates('A').authorized_digest)
    a.register('s3',0,'h',r);self.assertEqual(a.candidates('A').status,'unique_candidate')
    self.assertIsNone(a.candidates('A').authorized_digest)
    with self.assertRaises(ValueError):a.explicit(obs('s2',0,r,x,y),p)
 def test_invalid_claims_and_empty_source(self):
    a=IdentityBinding()
    with self.assertRaises(ValueError):a.register('s',0,'g',b'Alice')
    self.assertEqual(a.candidates('Alice').status,'unknown')
if __name__=='__main__':unittest.main(verbosity=2)
