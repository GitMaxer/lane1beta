import unittest,numpy as np
from dataclasses import replace
from .goal_context_owner import state_source,transition_source,negative_source,issue_registry,build,read
from .goal_chart_correction import correct
from .goal_generation_authority import GenerationAuthority
from .goal_field_receipt import admit
class TestCorrection(unittest.TestCase):
    def test_scoped_replacement(self):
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
        kw=dict(expected_owner=op,expected_registry=rp);before=read(o,r,f(0),q(1),**kw);other=read(o,r,f(0),q(2),**kw)
        old=next(x for x in rows if x.group=='transition_fit010')
        new=transition_source('repeat',old.participant,old.role,old.state,old.goal,f(0),.7*f(1))
        p=dict(**kw,expected_old_source=old.digest())
        for rr,nn in ((rows[:-1],new),(rows,replace(new,participant='foreign')),(rows,replace(new,group=old.group)),(rows,replace(new,goal='c'))):
            with self.assertRaises(ValueError):correct(o,r,rr,old.group,nn,**p)
        no,nr,rs,proof=correct(o,r,rows,old.group,new,**p);nk=dict(expected_owner=no.digest(),expected_registry=nr.digest())
        a=GenerationAuthority(o,r,**kw);oldpin=a.pin();receipt=admit(o,r,f(0),q(1),**kw)
        self.assertIsNotNone(a.resolve(receipt,f(0),q(1),receipt.digest()))
        updated,rec,pin=a.correct(rows,old.group,new,expected_pin=oldpin,expected_old_source=old.digest());self.assertEqual(updated,rs);self.assertEqual(rec,proof)
        self.assertNotEqual(read(no,nr,f(0),q(1),**nk),before);self.assertEqual(read(no,nr,f(0),q(2),**nk),other)
        self.assertFalse(a.check_installed(receipt,f(0),q(1),installed_pin=oldpin,expected_receipt=receipt.digest()))
        fresh=admit(no,nr,f(0),q(1),**nk);self.assertIsNotNone(a.resolve(fresh,f(0),q(1),fresh.digest()))
        with self.assertRaises(ValueError):a.correct(rows,old.group,new,expected_pin=oldpin,expected_old_source=old.digest())
        self.assertEqual(a.pin(),pin)
        local=correct(o,r,rows,old.group,new,**p,local_only=True)
        self.assertEqual(local,(no,nr,rs,proof))
        # Live rebind uses the identical numeric frame/cue and frozen
        # physical owner. Invalid next receipt withdraws to stock.
        from types import SimpleNamespace
        import torch
        from ziwago.core.dendrite import DendriticTree
        from .live_field_lease import begin,physical_image,equal_image
        from .live_field_rebind import rebind
        stock=DendriticTree(8,64,7,seed=11);col=SimpleNamespace(dendrite=stock)
        lease=begin((col,),o,r,receipt,f(0),q(1),**kw,expected_receipt=receipt.digest(),seed=13,gain=2.)
        col.dendrite.step(torch.as_tensor(q(1),dtype=torch.float32)[None,:],torch.zeros((1,8)))
        image=physical_image(col.dendrite);theta=col.dendrite.w_syn.clone()
        self.assertTrue(rebind(lease,no,nr,fresh,f(0),q(1),**nk,expected_receipt=fresh.digest(),gain=2.))
        self.assertTrue(equal_image(image,physical_image(col.dendrite)));self.assertTrue(torch.equal(theta,col.dendrite.w_syn))
        self.assertFalse(rebind(lease,o,r,None,f(0),q(1),**kw,expected_receipt="invalid",gain=2.))
        self.assertIs(col.dendrite,stock);self.assertTrue(equal_image(image,physical_image(stock)))
