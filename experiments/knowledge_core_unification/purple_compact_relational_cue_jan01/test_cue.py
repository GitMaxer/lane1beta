import unittest,numpy as np
from unittest.mock import patch
from .benchmark import setup
from .world import panel,write_packet
from .metric import Cue,Search,scores,choose
from .staged import Staged,MaskAll
from .screen import Screen,signal_bounds,lower_scores,PAD
from ..hkb.lattice import Field
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..hkb.hybrid_benchmark import key
from ..purple_hkb_delta_issuance_jan01.issuance import Revoke
from ..purple_compact_walsh_jan01.walsh import PairCache

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.flat,cls.f,cls.p,cls.r,cls.fc,_=setup(23201,24,'mixed',True)
        cls.geo,_,_,_,cls.gc,_=setup(23201,24,'mixed',False)
        cls.qs=tuple(q for _,q,_ in panel(23201,cls.f,cls.p,8,False))
    def test_invariance(self):
        f=Field(((0,25,(.2,.3,.5)),(1,35,(.3,.3,.4)),(2,30,(.4,.4,.2))))
        q=Field(tuple((i,l+10,(p[0]+.1,p[1]-.1,p[2]))for i,l,p in f.rows))
        s=scores(q,f);self.assertLess(s['relative'],1e-14);self.assertGreater(s['nearest'],.01)
    def test_all_candidates_equal(self):
        a=Search(self.flat.issued).batch(self.qs);b=Search(self.geo.issued,self.gc).batch(self.qs)
        for x,y in zip(a,b,strict=True):
            self.assertEqual(x.status,y.status);self.assertEqual(x.source_seal,y.source_seal);self.assertEqual([k for k,_,_ in x.rows],[k for k,_,_ in y.rows])
            for (_,s,p),(_,t,q)in zip(x.rows,y.rows,strict=True):
                self.assertEqual(p,q);self.assertLess(max(abs(s[m]-t[m])for m in s),1e-8)
    def test_signal_bounds_contain_authoritative_values(self):
        pairs=PairCache(256<<10)
        for p in self.geo.issued.pages:
            bs=signal_bounds(p,pairs)
            for k,rows in bs.items():
                f=factual(self.geo.owner,_probe(k)).paired
                for i,l,q in f.rows:
                    v=np.array((l/63.,*q));lo,hi=rows[i]
                    self.assertTrue(np.all(lo<=v+PAD));self.assertTrue(np.all(hi>=v-PAD))
    def test_screen_lower_metric(self):
        a=Search(self.geo.issued,self.gc).batch(self.qs);b=Screen(self.geo.issued).batch(self.qs)
        for x,y in zip(a,b,strict=True):
            self.assertEqual({k for k,_,_ in x.rows},set(y))
            for k,s,_ in x.rows:
                self.assertTrue(all(y[k][m]<=v+1e-8 for m,v in s.items()))
    def test_staged_exact_same(self):
        a=Search(self.flat.issued).batch(self.qs)
        for mode in ('nearest','relative'):
            for mx,mg in ((.02,.01),(.05,.04),(.001,.12)):
                exp=[choose(z,mode,mx,mg)for z in a]
                for st in (MaskAll(self.flat.issued,None),MaskAll(self.geo.issued,self.gc),Staged(self.flat.issued,None),Staged(self.geo.issued,self.gc),Staged(self.geo.issued,self.gc,True)):
                    got=st.batch(self.qs,mode,mx,mg)
                    self.assertEqual([z.candidate for z in got],exp);self.assertTrue(all(not z.execution_permitted for z in got))
    def test_tie_refusal_and_no_context_leak(self):
        q=self.qs[6];a=Search(self.flat.issued).search(q)
        self.assertIsNone(choose(a,'relative',.02,.01))
        q=self.qs[7];self.assertEqual(Search(self.flat.issued).search(q).status,'unknown')
    def test_missing_screen_competitor_refuses(self):
        s=Staged(self.geo.issued,self.gc,True)
        with patch.object(s.screen,'batch',return_value=({},)*len(self.qs)):
            with self.assertRaises(ValueError):s.batch(self.qs,'relative',.02,.01)
    def test_stale_and_revoke(self):
        g,f,p,r,c,_=setup(23203,24,'sparse',False);old=Search(g.issued,c);st=Staged(g.issued,c,True);victim=list(f)[0];qs=tuple(q for _,q,_ in panel(23203,f,p,8,False))
        pending=g.commit(g.prepare(g.issued,tuple(Revoke(x)for x in r[victim])))
        self.assertTrue(all(x.status=='stale'for x in old.batch(qs)));self.assertTrue(all(x.status=='stale'for x in st.batch(qs,'relative',.02,.01)))
        g.issue(g.build_candidate(pending),pending)
        a=Search(g.issued,c).batch(qs)
        self.assertTrue(all(k[5]!=victim for z in a for k,_,_ in z.rows))
if __name__=='__main__':unittest.main()
