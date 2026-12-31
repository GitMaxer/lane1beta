import unittest
from dataclasses import replace
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.bound_world import paired
from experiments.knowledge_core_unification.hkb.contract import LABELS
from experiments.knowledge_core_unification.hkb.superposition import _directory
from ..y254.test_cohort import AXES,state
from ..y258.test_refresh import fixture,revise
from .compact import Compact

class CompactTests(unittest.TestCase):
    def test_exact_selective(self):
        for width in (256,512):
            b,m,c,panels,samples=fixture(21411,width,32)
            cc={k:Compact.compile(m,*v,*map(LABELS.__getitem__,AXES)) for k,v in panels.items()}
            key=panels['A'][0][0];x,y=samples['A'][0];revise(b,key,(int(x),int((y+1)%3)),1)
            new=m.refresh()
            for k in ('A','B'):
                a,sa=c[k].refresh(new);d,sd=cc[k].refresh(new)
                self.assertEqual(sa,sd);self.assertEqual(a.plan.joint,d.plan.joint);self.assertEqual(a.plan.counts,d.plan.counts)
                self.assertEqual(d.plan.val_mean_gain,a.plan.val_mean_gain)
                self.assertEqual(d.plan.qualified,a.plan.qualified)
                self.assertTrue(d.plan.current());self.assertIsNone(cc[k].plan.inferred_distribution())
            who=panels['B'][0][0][5]
            b.write(paired('cross-conflict-'+who,'other-'+who,'fit',who,'sense','sensor',{},state((0,0)),place=panels['B'][0][0][:3]))
            self.assertEqual(d.refresh(new.refresh())[1],'refused')
    def test_forgery(self):
        b,m,c,panels,_=fixture(21413,256,32)
        d=Compact.compile(m,*panels['B'],*map(LABELS.__getitem__,AXES))
        i=next(i for i,p in enumerate(m.pages) if any(s.key==panels['B'][0][0] for s in p.slots))
        page=m.pages[i];changed=replace(page,signal=(page.vector*.9).astype('<f8').tobytes())
        pages=list(m.pages);pages[i]=changed;pages=tuple(pages)
        h=sha256(_directory(b,m.predicates,m.width,m.seed,pages))
        for p in pages:h.update(p.signal)
        fake=replace(m,pages=pages,generation=h.hexdigest());self.assertTrue(fake.content_current())
        self.assertEqual(d.refresh(fake)[1],'refused')
        self.assertEqual(replace(d,manifest='0'*64).refresh(m)[1],'invalid_prior')
if __name__=='__main__':unittest.main()
