import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.bound_world import HOME,paired
from experiments.knowledge_core_unification.hkb.contract import LABELS
from experiments.knowledge_core_unification.hkb.superposition import Memory,_directory
from ..y254.test_cohort import AXES,draw,law,state
from ..y254.cohort import Coupling
from .refresh import Cache

def fixture(seed,width,n):
    rng=np.random.default_rng(seed)
    names=tuple(f'{side}-{part}-{i}' for side in ('A','B') for part,count in (('fit',n),('cal',48)) for i in range(count))
    body=KnowledgeBody('yellow-protected-cohorts',(*names,'sensor'),{'sense':('agent','patient')})
    panels={};samples={}
    for side,place in (('A',HOME),('B',(HOME[0],'south',HOME[2]))):
        data=draw(rng,n+48,law(.85,0 if side=='A' else 1));keys=[]
        for i,row in enumerate(data):
            part='fit' if i<n else 'cal';who=f'{side}-{part}-{i if i<n else i-n}'
            for g in ('red','blue'):
                body.write(paired('obs-'+who,g+'-'+who,'fit' if i<n else 'validate',who,'sense','sensor',{},state(row),place=place))
            keys.append((*place,'sense','agent',who,'patient'))
        panels[side]=(tuple(keys[:n]),tuple(keys[n:]));samples[side]=data
    m=Memory.acquire(body,('sense',),width=width,seed=seed)
    c={k:Cache.compile(m,*v,*map(LABELS.__getitem__,AXES)) for k,v in panels.items()}
    assert all(v is not None for v in c.values())
    return body,m,c,panels,samples

def revise(body,key,pair,rev):
    who=key[5]
    for g in ('red','blue'):
        body.write(paired('obs-'+who,g+'-'+who,'fit',who,'sense','sensor',{},state(pair),place=key[:3],revision=rev),expected_prior=rev-1)

class RefreshTests(unittest.TestCase):
    def test_selective_revalidation_and_conflict(self):
        for width in (256,512):
            b,m,c,panels,samples=fixture(21381,width,64)
            key=panels['A'][0][0];x,y=samples['A'][0];revise(b,key,(int(x),int((y+1)%3)),1)
            new=m.refresh();a,sa=c['A'].refresh(new);z,sz=c['B'].refresh(new)
            self.assertEqual(sa,'full_revalidated');self.assertEqual(sz,'reused')
            self.assertIsNone(c['B'].plan.inferred_distribution())
            self.assertTrue(z.plan.current());self.assertEqual(z.plan.joint,c['B'].plan.joint)
            for k,cache in (('A',a),('B',z)):
                fresh=Coupling.compile(new,*panels[k],*map(LABELS.__getitem__,AXES));self.assertEqual(cache.plan.counts,fresh.counts)
                self.assertEqual(cache.plan.qualified,fresh.qualified);self.assertEqual(cache.plan.joint,fresh.joint)
            # Added event variant at a protected address must invalidate reuse, not blindly trust prior pin.
            who=panels['B'][0][0][5]
            b.write(paired('cross-conflict-'+who,'other-'+who,'fit',who,'sense','sensor',{},state((0,0)),place=panels['B'][0][0][:3]))
            self.assertEqual(z.refresh(new.refresh())[1],'refused')
    def test_rehashed_forgery_not_reused(self):
        b,m,c,panels,_=fixture(21383,256,32)
        i=next(i for i,p in enumerate(m.pages) if any(s.key==panels['B'][0][0] for s in p.slots))
        page=m.pages[i];changed=replace(page,signal=(page.vector*.9).astype('<f8').tobytes())
        pages=list(m.pages);pages[i]=changed;pages=tuple(pages)
        d=sha256(_directory(b,m.predicates,m.width,m.seed,pages))
        for p in pages:d.update(p.signal)
        fake=replace(m,pages=pages,generation=d.hexdigest());self.assertTrue(fake.content_current())
        self.assertEqual(c['B'].refresh(fake)[1],'refused')
        self.assertEqual(replace(c['B'],snapshot=()).refresh(m)[1],'invalid_prior')
if __name__=='__main__':unittest.main()
