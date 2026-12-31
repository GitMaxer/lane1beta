import unittest,numpy as np,torch
from types import SimpleNamespace
from ziwago.core.dendrite import DendriticTree
from .goal_context_owner import state_source,transition_source,negative_source,issue_registry,build
from .goal_field_receipt import admit
from .goal_chart_correction import correct
from .goal_generation_authority import GenerationAuthority
from .source_segment_bank import SegmentBank
from .live_field_lease import physical_image,equal_image

class TestSourceSegmentBank(unittest.TestCase):
    def test_exact_generation_routing(self):
        def f(i):
            x=np.zeros((64,6));x[:,i]=1.;return x
        def q(i):
            x=np.zeros(64);x[i]=1.;return x
        rows=[]
        for role in ('state_fit','state_cal'):
            for i,s in enumerate(('a','b','c')):
                for j in range(3):rows.append(state_source(f'{role}{i}{j}',f'{role}{j}',role,s,f(i),[q(i)]))
        for role in ('transition_fit','transition_cal'):
            for i,j in ((0,1),(0,2),(1,0)):
                for z in range(3):rows.append(transition_source(f'{role}{i}{j}{z}',f'{role}{z}',role,'abc'[i],'abc'[j],f(i),f(j)))
        rows.append(negative_source('unknown',q(7)));r=issue_registry('a'*64,rows);rp=r.digest();o=build(r,rows,256,expected_registry=rp);op=o.digest();kw=dict(expected_owner=op,expected_registry=rp)
        a=GenerationAuthority(o,r,**kw);pin=a.pin();ra=admit(o,r,f(0),q(1),**kw);rb=admit(o,r,f(0),q(2),**kw)
        stock=DendriticTree(8,64,7,seed=138);col=SimpleNamespace(dendrite=stock);m=DendriticTree(8,256,7,seed=1381);e=DendriticTree(8,256,7,seed=1382)
        bank=SegmentBank(a,138,((m.mask,m.w_syn),),(((e.mask,e.w_syn),),),((ra,f(0),q(1),None),(rb,f(0),q(2),0)))
        self.assertIsNone(bank.install((col,),ra,f(0),q(2),seed=1,gain=2.,extra_gain=1.))
        lease=bank.install((col,),rb,f(0),q(2),seed=1,gain=2.,extra_gain=1.);self.assertEqual(lease.slot,0);self.assertTrue(lease.enforce(f(0),q(2)))
        col.dendrite.step(torch.as_tensor(q(2),dtype=torch.float32)[None,:],torch.zeros((1,8)));img=physical_image(col.dendrite);theta=col.dendrite.w_syn.clone();extra=col.dendrite.extra_w.clone()
        old=next(x for x in rows if x.group=='transition_fit020');new=transition_source('repeat',old.participant,old.role,old.state,old.goal,f(0),.7*f(2))
        oo,rr,_,_=correct(o,r,rows,old.group,new,**kw,expected_old_source=old.digest());a.correct(rows,old.group,new,expected_pin=pin,expected_old_source=old.digest())
        nr=admit(oo,rr,f(0),q(2),expected_owner=oo.digest(),expected_registry=rr.digest());self.assertTrue(lease.refresh(nr,f(0),q(2),gain=2.,extra_gain=1.))
        self.assertTrue(equal_image(img,physical_image(col.dendrite)));self.assertTrue(torch.equal(theta,col.dendrite.w_syn));self.assertTrue(torch.equal(extra,col.dendrite.extra_w))
        self.assertFalse(lease.enforce(f(0),q(1)));self.assertIs(col.dendrite,stock);self.assertTrue(equal_image(img,physical_image(stock)))
