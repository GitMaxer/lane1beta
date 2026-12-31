import unittest,numpy as np,torch
from types import SimpleNamespace
from ziwago.core.dendrite import DendriticTree
from .paired_physical_embedding import PairEmbedding
from .physical_domain_inventory import build_geometry,empty,add
from .cue_domain_ledger import empty as empty_ledger,attach
from .prepared_physical_domains import DomainAuthority
from .prepared_cue_domain_ledger import CueAuthority
from .joint_domain_field_lease import begin_joint,qualify
from .live_field_lease import physical_image,equal_image
class TestJointLease(unittest.TestCase):
    def test_exact_joint_generation(self):
        n=256;model=PairEmbedding(np.zeros(n),np.ones(n),np.eye(n)[:,:2],np.ones(2));a=np.eye(n)[0];b=-a
        cal=[(f'c{i}',f'p{i}',a,a) for i in range(3)]+[(f'd{i}',f'q{i}',b,b) for i in range(3)]
        g=build_geometry('a'*64,('fit-record',),('fit-person',),model,2,np.array([[1.,0.],[-1.,0.]]),cal);gp=g.digest();o=empty(g,gp)
        for i,z in enumerate([a,a,a,b,b,b]):o=add(g,o,f's{i}',f'u{i}',z,z,expected_geometry=gp,expected_owner=o.digest())
        op=o.digest();l=empty_ledger(g,o,expected_geometry=gp,expected_owner=op);x=np.eye(64)[0];y=np.eye(64)[1]
        for i in range(6):l=attach(g,o,l,f's{i}',x if i<3 else y,expected_geometry=gp,expected_owner=op,expected_ledger=l.digest())
        d=DomainAuthority(g,o,expected_geometry=gp,expected_owner=op);c=CueAuthority(g,o,l,expected_geometry=gp,expected_owner=op,expected_ledger=l.digest())
        pol=dict(min_support=.5,temp=.1,max_candidates=1);dp=d.pin();cp=c.pin();r=d.admit(a,a,expected_pin=dp);q=c.query(x,expected_pin=cp,**pol)
        self.assertIsNotNone(qualify(d,c,r,q,a,a,x,domain_pin=dp,cue_pin=cp));self.assertIsNone(qualify(d,c,r,c.query(y,expected_pin=cp,**pol),a,a,y,domain_pin=dp,cue_pin=cp))
        stock=DendriticTree(8,64,7,seed=135);col=SimpleNamespace(dendrite=stock)
        lease=begin_joint((col,),d,c,r,q,a,a,x,seed=1351,gain=2.);self.assertIsNotNone(lease);self.assertTrue(lease.enforce(a,a,x))
        col.dendrite.step(torch.as_tensor(x,dtype=torch.float32)[None,:],torch.zeros((1,8)));img=physical_image(col.dendrite);theta=col.dendrite.w_syn.clone()
        dp1=d.revoke('s0',expected_pin=dp);cp1=c.revoke('s0',expected_pin=cp)
        rr=d.admit(a,a,expected_pin=dp1);qq=c.query(x,expected_pin=cp1,**pol)
        self.assertTrue(lease.refresh(rr,qq,a,a,x,gain=2.));self.assertTrue(equal_image(img,physical_image(col.dendrite)));self.assertTrue(torch.equal(theta,col.dendrite.w_syn))
        self.assertFalse(lease.enforce(a,b,x));self.assertIs(col.dendrite,stock);self.assertTrue(equal_image(img,physical_image(stock)))
