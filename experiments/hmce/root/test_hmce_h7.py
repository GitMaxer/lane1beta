import dataclasses,unittest,numpy as np
from typed_atlas import *
from hmce_h7 import *
def span(raw,s):b=s.encode();i=raw.index(b);return Span(i,i+len(b),b)
def fixture():
 owner=Owner('test');a=Atlas(owner,categories=(CategorySpec('state'),),parameters=(ParameterSpec('p','float64','ratio',0.,1.),));x=a.mint(owner,'x');y=a.mint(owner,'y');s=Schema((ASlot('p','ratio','float64',0.,1.),)+(None,)*63,(BSlot('state','bright'),)+(None,)*63);return owner,a,x,y,s

def source(anchor,source_id,revision=0,value=.3,upper=None,present=True):
 raw=b'thing bright p';return Source(source_id,revision,source_id+'group',raw,(IdentityWitness(anchor,span(raw,'thing')),),(Category(anchor,'state','bright',present,span(raw,'bright')),Parameter(anchor,'p','ratio',value,value if upper is None else upper,span(raw,'p'))))
class Tests(unittest.TestCase):
 def setup(self):
  o,a,x,y,s=fixture();p=a.register(o,source(x,'first'));q=a.register(o,source(x,'second'));b=PackedAtlasBridge(a,o);v=b.admit_identity(x,p,np.ones(42,np.float32));return o,a,x,y,s,p,q,b,v
 def test_exact_status_and_same_unaffected_anchor(self):
  o,a,x,y,s,p,q,b,v=self.setup();before=b.capture(v,s);av,mask,bv=b.read_current(before);self.assertEqual(len(before.payload),256);self.assertTrue(mask[0,0]);self.assertEqual(bv[0,0],2);self.assertFalse(mask[0,1]);a.register(o,source(y,'irrelevant'));self.assertTrue(b.current(before));a.register(o,source(x,'second',1,present=False),expected_prior=0);self.assertFalse(b.current(before));after=b.capture(v,s);self.assertEqual(before.view()['identity'].tobytes(),after.view()['identity'].tobytes());self.assertEqual(b.read_current(after)[2][0,0],3);self.assertFalse(after.execution_permitted)
 def test_same_value_new_provenance(self):
  o,a,x,y,s,p,q,b,v=self.setup();old=b.capture(v,s);a.register(o,source(x,'second',1),expected_prior=0);new=b.capture(v,s);self.assertEqual(old.payload,new.payload);self.assertNotEqual(old.proof,new.proof);self.assertFalse(b.current(old))
 def test_nonpoint_interval_not_fabricated(self):
  o,a,x,y,s=fixture();p=a.register(o,source(x,'x',value=.2,upper=.8));b=PackedAtlasBridge(a,o);v=b.admit_identity(x,p,np.ones(42,np.float32));r=b.capture(v,s);self.assertFalse(b.read_current(r)[1][0,0]);self.assertIn(b'observed_nonpoint_unpacked',r.proof);self.assertIn(b'[0.2,0.8]',r.proof)
 def test_identity_revocation_and_immutable_rebind(self):
  o,a,x,y,s,p,q,b,v=self.setup();old=b.capture(v,s);a.revoke(o,p);self.assertFalse(b.current(old));self.assertRaises(ValueError,b.capture,v,s);self.assertRaises(ValueError,b.admit_identity,x,q,np.ones(42,np.float32)*2);v1=b.admit_identity(x,q,np.ones(42,np.float32));self.assertFalse(b.current(old));self.assertTrue(b.current(b.capture(v1,s)))
 def test_forgery_and_schema(self):
  o,a,x,y,s,p,q,b,v=self.setup();r=b.capture(v,s);self.assertFalse(b.current(dataclasses.replace(r,payload=bytes(256))));bad=Schema((ASlot('p','different','float64',0.,1.),)+(None,)*63,s.b);self.assertRaises(ValueError,b.capture,v,bad);self.assertRaises(ValueError,Schema,(s.a[0],s.a[0])+(None,)*62,s.b);self.assertRaises(ValueError,b.admit_identity,y,q,np.ones(42,np.float32))
if __name__=='__main__':unittest.main()
