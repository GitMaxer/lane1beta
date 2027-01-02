"""Nonwriting small fresh fixture checks for early SYNARCH A/C experiments."""
import importlib.util,sys
from pathlib import Path
import numpy as np
import unittest
ROOT=Path(__file__).resolve().parent
def load(rel):
    p=ROOT/rel;s=importlib.util.spec_from_file_location(p.stem,p)
    m=importlib.util.module_from_spec(s)
    sys.path.insert(0,str(p.parent))
    sys.modules[p.stem]=m
    try:s.loader.exec_module(m)
    finally:sys.path.pop(0)
    return m
class RootSmoke(unittest.TestCase):
    def test_a01(self):
        m=load('alignment/alignment.py')
        for k in (4,8,16):
            p=m.panel(19001,16,k,1.,0.,n=32,m=64)
            self.assertEqual(p['certified_wrong']+p['interval_violations'],0)
            if k==16:self.assertEqual(p['accepted'],32)
    def test_a02(self):
        m=load('alignment/robust.py')
        for e in (0.,.005,.03):
            p=m.panel(19002,16,8,.75,e,n=32,m=64)
            self.assertEqual(sum(p[z] for z in ('separate_wrong','pair_wrong','interval_violations','pair_violations')),0)
    def test_a03(self):
        m=load('alignment/cascade.py')
        for e in (0.,.005,.03):
            p=m.panel(19003,16,8,.75,e,n=32,m=64)
            self.assertEqual(p['wrong'],0);self.assertLessEqual(p['gated_count'],p['full_count'])
    def test_a04(self):
        m=load('active_anchors/a04.py')
        for kind in ('dense','localized'):
            p=m.panel(19004,16,.005,kind,n=32,m=64)
            self.assertTrue(all(v['wrong']==v['cap_wrong']==0 for v in p['methods'].values()))
    def test_a05(self):
        m=load('active_anchors/a05.py')
        for kind in ('dense','localized'):
            p=m.panel(19005,16,.005,kind,n=32,m=64)
            self.assertTrue(all(v['wrong']==0 for v in p['methods'].values()))
            # Gated heuristic parity is empirical only, not a normative theorem.
            self.assertLessEqual(p['methods']['gated']['pairs'],p['methods']['full']['pairs'])
    def test_a06(self):
        m=load('multipath_a06/a06.py')
        p=m.panel(19006,16,'current','localized',n=32,m=64)
        self.assertEqual(p['arms']['union']['accepted'],32)
        self.assertTrue(all(x['wrong']==x['bound_violations']==0 for x in p['arms'].values()))
        p=m.panel(19006,16,'one_stale','localized',n=32,m=64)
        self.assertTrue(p['arms']['union']['refused'])
    def test_a07(self):
        m=load('witness_a07/a07.py')
        for mode in ('current','structured','shared'):
            p=m.panel(19007,16,'localized',mode,n=32,m=64)
            self.assertTrue(all(x['certwrong']==x['proposal_wrong']==0 for x in p['arms']))
    def test_c02(self):
        self.assertEqual(load('clique_c02/c02.py').tiny(),60)
    def test_c03(self):
        m=load('witness_c03/c03.py')
        f=m.fixture(19009,128,8,16);qs=m.query_batch(f,19010,32)
        for a,b,q,_,gold in qs:
            for mode in ('index_id','index_degree','geo_small'):
                r=m.execute(f,a,b,q,mode,128,np.arange(len(a)))
                self.assertEqual(r['status'],'positive' if gold else 'absent')
                if gold:
                    u,v=r['witness'];self.assertTrue(u in a and v in b and f['adj'][0][u]>>v&1)
if __name__=='__main__':unittest.main()
