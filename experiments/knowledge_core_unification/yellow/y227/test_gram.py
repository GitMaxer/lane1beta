import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,report
from experiments.knowledge_core_unification.hkb.superposition import Memory,Page,values
from ..y225.walsh import layout_arrays,gram
from .exact_gram import GramPlan,_pack,_unpack

class GramTests(unittest.TestCase):
    def test_exact_matrix_and_current_source_values(self):
        w=world(9951,24)
        for width in (256,512):
            m=Memory.acquire(w.body,('sense',),width=width,seed=9951)
            for page in m.pages:
                signs,idx,off=layout_arrays(page,m.seed);G=gram(signs,idx,off);ref=page.unbind(m.seed)
                for mode in ('triangle','xor'):
                    p=GramPlan.compile(m,page,mode);self.assertIsNotNone(p)
                    np.testing.assert_array_equal(p.reconstruct(idx,off,width),G)
                    status,rows,method=p.recover_page(m);self.assertEqual((status,method),('recovered',mode))
                    for key,f in rows.items():
                        self.assertEqual([(i,l) for i,l,_ in f.rows],[(i,l) for i,l,_ in ref[key].rows])
                        np.testing.assert_allclose(values(f),values(ref[key]),atol=1e-10)
                        if key[5] in w.states:
                            for i,l,q in f.rows:np.testing.assert_allclose(q,w.states[key[5]][i],atol=1e-10)
    def test_wide_and_compressed_counts(self):
        for v in (np.array([-128,127]),np.array([-256,256]),np.zeros(11111,dtype=int)):
            dtype,codec,payload,nbytes=_pack(v)
            np.testing.assert_array_equal(_unpack(payload,dtype,codec,nbytes),v)
        self.assertEqual(_pack(np.array([256]))[0],'<i2')
        with self.assertRaises(ValueError):_unpack(bytes(3),'i1','raw',2)
    def test_current_layout_revision_and_integrity(self):
        w=world(9967,4);m=Memory.acquire(w.body,('sense',),seed=9967);page=m.pages[0]
        plan=GramPlan.compile(m,page,'xor')
        self.assertEqual(replace(plan,payload=bytes(len(plan.payload))).recover_page(m)[0],'interference')
        self.assertEqual(plan.recover_page(replace(m,pages=(Page(page.slots,bytes(len(page.signal))),)))[0],'interference')
        new={i:tuple(reversed(p)) for i,p in w.states['held-0'].items()}
        for g in ('red','blue'):w.body.write(report('obs-held-0',g,'held-0',new,1), expected_prior=0)
        self.assertEqual(plan.recover_page(m)[0],'stale')
        m2=m.refresh();status,rows,_=plan.recover_page(m2);self.assertEqual(status,'recovered')
        key=next(k for k in rows if k[5]=='held-0')
        for i,_,p in rows[key].rows:np.testing.assert_allclose(p,new[i],atol=1e-10)
        w.body.revoke(w.receipts['held-1'][0]);self.assertIn(plan.recover_page(m2.refresh())[0],('missing','stale_layout'))

if __name__=='__main__':unittest.main()
