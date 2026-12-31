import unittest,numpy as np
from dataclasses import replace
from .goal_context_owner import state_source,transition_source,negative_source,issue_registry,build,read
from .prepared_goal_context import prepare
class TestGoalContextOwner(unittest.TestCase):
    def test_selective_authority_and_batch(self):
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
        kw=dict(expected_owner=op,expected_registry=rp)
        a=read(o,r,f(0),q(1),**kw);b=read(o,r,f(0),q(2),**kw)
        self.assertEqual(a.status,'directed_candidate');self.assertEqual(b.status,'directed_candidate')
        self.assertEqual(read(o,r,f(0),q(0),**kw).status,'same_state')
        self.assertIsNone(read(o,r,f(0),q(7),**kw).vector)
        plan=prepare(o,r,**kw);pp=plan.digest();qs=((f(0),q(1),True),(f(0),q(2),True))
        self.assertEqual(plan.read_many(qs,expected_plan=pp,**kw),(a,b))
        rev=o.revoke('transition_fit010',r,**kw);rkw=dict(expected_owner=rev.digest(),expected_registry=rp)
        self.assertIsNone(read(rev,r,f(0),q(1),**rkw).vector);self.assertEqual(read(rev,r,f(0),q(2),**rkw),b)
        self.assertTrue(all(x.status=='foreign_generation' for x in plan.read_many(qs,expected_plan=pp,**rkw)))
        self.assertFalse(replace(plan,owner=rev)._seal==replace(plan,owner=rev).digest())
        g=rev.revoke('state_fit00',r,**rkw);self.assertIsNone(read(g,r,f(0),q(2),expected_owner=g.digest(),expected_registry=rp).vector)
