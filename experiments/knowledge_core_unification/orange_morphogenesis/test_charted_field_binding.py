import unittest,numpy as np
from dataclasses import replace
from .goal_context_owner import state_source,transition_source,negative_source,issue_registry,build
from .goal_field_receipt import admit
from .goal_chart_correction import correct
from .charted_field_binding import prepare,bind,requalify
class TestBinding(unittest.TestCase):
    def test_isometry_and_revision(self):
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
        rows.append(negative_source('unknown',q(7)));r=issue_registry('a'*64,rows);rp=r.digest();o=build(r,rows,256,expected_registry=rp);op=o.digest()
        kw=dict(expected_owner=op,expected_registry=rp);p=prepare(o,r,**kw,namespace=101)
        rec=admit(o,r,f(0),q(1),**kw);qkw=dict(**kw,expected_plan=p.digest(),expected_receipt=rec.digest())
        b=bind(p,o,r,rec,f(0),q(1),**qkw);self.assertIsNotNone(b)
        m=next(m for m in p.maps if (m.state,m.goal)==b.chart)
        self.assertEqual(m.inverse(b.field),rec.field)
        from .goal_generation_authority import GenerationAuthority
        auth=GenerationAuthority(o,r,**kw);pin=auth.pin();planpin=auth.prepare_binding(101);self.assertEqual(planpin,p.digest())
        fast=auth.bind_field(rec,f(0),q(1),expected_plan=planpin,expected_receipt=rec.digest());self.assertEqual(fast,b)
        ck=dict(installed_pin=pin,expected_plan=planpin,expected_receipt=rec.digest(),expected_bound=b.digest())
        self.assertTrue(auth.check_bound(rec,b,f(0),q(1),**ck))
        self.assertFalse(auth.check_bound(rec,b,f(0),q(2),**ck))
        self.assertFalse(auth.check_bound(rec,replace(b,field=rec.field),f(0),q(1),**ck))
        self.assertEqual(requalify(p,o,r,rec,b,f(0),q(1),**qkw,expected_bound=b.digest()),b.field)
        self.assertIsNone(requalify(p,o,r,rec,replace(b,field=rec.field),f(0),q(1),**qkw,expected_bound=b.digest()))
        old=next(x for x in rows if x.group=='transition_fit010')
        new=transition_source('repeat',old.participant,old.role,old.state,old.goal,f(0),.7*f(1))
        oo,rr,_,_=correct(o,r,rows,old.group,new,**kw,expected_old_source=old.digest());nk=dict(expected_owner=oo.digest(),expected_registry=rr.digest())
        from types import SimpleNamespace
        import torch
        from ziwago.core.dendrite import DendriticTree
        from .bound_field_lease import begin_bound
        from .live_field_lease import physical_image,equal_image
        stock=DendriticTree(8,64,7,seed=108);col=SimpleNamespace(dendrite=stock)
        lease=begin_bound((col,),auth,rec,f(0),q(1),namespace=101,seed=109,gain=2.)
        self.assertTrue(lease.enforce(f(0),q(1)))
        col.dendrite.step(torch.as_tensor(q(1),dtype=torch.float32)[None,:],torch.zeros((1,8)))
        image=physical_image(col.dendrite);theta=col.dendrite.w_syn.clone()
        auth.correct(rows,old.group,new,expected_pin=pin,expected_old_source=old.digest());self.assertFalse(auth.check_bound(rec,b,f(0),q(1),**ck));
        pp=prepare(oo,rr,**nk,namespace=101);self.assertIsNone(bind(p,oo,rr,rec,f(0),q(1),**nk,expected_plan=p.digest(),expected_receipt=rec.digest()))
        mm=next(v for v in pp.maps if (v.state,v.goal)==b.chart);self.assertEqual((m.permutation,m.signs),(mm.permutation,mm.signs))
        newrec=admit(oo,rr,f(0),q(1),**nk);nb=bind(pp,oo,rr,newrec,f(0),q(1),**nk,expected_plan=pp.digest(),expected_receipt=newrec.digest())
        self.assertEqual(mm.inverse(nb.field),newrec.field);self.assertNotEqual(nb.field,b.field)
        self.assertTrue(lease.refresh(newrec,f(0),q(1),gain=2.));self.assertTrue(lease.enforce(f(0),q(1)))
        self.assertTrue(equal_image(image,physical_image(col.dendrite)));self.assertTrue(torch.equal(theta,col.dendrite.w_syn))
        self.assertFalse(lease.enforce(f(0),q(2)));self.assertIs(col.dendrite,stock);self.assertTrue(equal_image(image,physical_image(stock)))
