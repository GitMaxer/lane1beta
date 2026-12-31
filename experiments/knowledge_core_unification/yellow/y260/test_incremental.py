import unittest
from dataclasses import replace
from experiments.knowledge_core_unification.hkb.contract import LABELS
from ..y254.cohort import Coupling
from ..y254.test_cohort import AXES
from ..y258.test_refresh import fixture,revise
from .incremental import Incremental

class IncrementalTests(unittest.TestCase):
    def test_exact_changed_cohort(self):
        for width in (256,512):
            b,m,c,panels,samples=fixture(21431,width,96)
            newc={k:Incremental.compile(m,*v,*map(LABELS.__getitem__,AXES)) for k,v in panels.items()}
            for k in ('A','B'):
                self.assertEqual(newc[k].plan.joint,c[k].plan.joint);self.assertEqual(newc[k].plan.val_mean_gain,c[k].plan.val_mean_gain)
            x,y=samples['A'][0];revise(b,panels['A'][0][0],(int(x),int((y+1)%3)),1);new=m.refresh()
            for k in ('A','B'):
                d,mode,n=newc[k].refresh(new);f=Coupling.compile(new,*panels[k],*map(LABELS.__getitem__,AXES))
                self.assertEqual(d.plan.counts,f.counts);self.assertEqual(d.plan.val_mean_gain,f.val_mean_gain);self.assertEqual(d.plan.qualified,f.qualified)
                self.assertEqual(d.plan.joint,f.joint);self.assertTrue(d.plan.current());self.assertIsNone(newc[k].plan.inferred_distribution())
                if k=='A':self.assertGreater(n,0);self.assertLess(n,len(d.entries))
                else:self.assertEqual(n,0)
    def test_edited_entry_refuses(self):
        b,m,c,panels,_=fixture(21433,256,32)
        d=Incremental.compile(m,*panels['A'],*map(LABELS.__getitem__,AXES))
        self.assertEqual(replace(d,entries=d.entries[:-1]).refresh(m)[1],'invalid_prior')
        b.revoke(d.entries[0].pins[0]);self.assertEqual(d.refresh(m.refresh())[1],'refused')
if __name__=='__main__':unittest.main()
