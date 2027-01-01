import unittest,numpy as np,json
from pathlib import Path
from .benchmark import setup,BASE,compare,metrics
from .world import panel,SensorCue
from .metric import Search,features,reference,decide,MODES
from .width import admit_width,WidthPolicy
from ..purple_compact_relational_cue_jan01.metric import Cue
from ..hkb.lattice import Field
from ..purple_hkb_delta_issuance_jan01.issuance import Revoke
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.flat,cls.f,cls.p,cls.r,cls.a,_,_=setup(23501,24,'mixed',.4,True)
        cls.geo,_,_,_,_,cls.c,_=setup(23501,24,'mixed',.4,False)
        cls.q=tuple(q for _,q,_,_ in panel(23501,cls.f,cls.p,cls.a,8,False))
    def test_crossfit_nuisance(self):
        f=Field(tuple((i,20+i,(.3,.3,.4))for i in range(6)))
        q=Field(tuple((i,l+10,(.4,.2,.4))for i,l,p in f.rows))
        s=features(SensorCue(Cue('lab',('c',),7,'sense','agent','patient',q),()),f)
        self.assertAlmostEqual(s['relative'],0.);self.assertAlmostEqual(s['crossfit'],0.);self.assertGreater(s['absolute'],.01);self.assertGreater(s['effect'],.08);self.assertFalse(s['ref_valid'])
    def test_reference_independent_invalid(self):
        c=self.q[0].cue
        self.assertFalse(reference(SensorCue(c,()))[0])
        self.assertFalse(reference(SensorCue(c,(((-1.,0.,0.,0.),(0.,0.,0.,0.)),)*3))[0])
    def test_strict_same_features(self):
        a=Search(self.flat.issued).batch(self.q);b=Search(self.geo.issued,self.c).batch(self.q);self.assertLess(compare(a,b)['max_feature_error'],1e-8)
        for x,y in zip(a,b,strict=True):
            for m in MODES:self.assertEqual(decide(x.rows,m,BASE)[0],decide(y.rows,m,BASE)[0])
    def test_indistinguishable_wire(self):
        s=Search(self.flat.issued);q=self.q[0];a,b=s.batch((q,q));self.assertEqual(a.request,b.request);self.assertEqual(a.rows,b.rows)
        for m in MODES:self.assertEqual(decide(a.rows,m,BASE),decide(b.rows,m,BASE))
    def test_margin_guard(self):
        q=self.q[0];x=Search(self.flat.issued).batch((q,))[0]
        if x.rows:
            k,f,p=x.rows[0];v=dict(f);v['absolute']=.01
            self.assertIsNone(decide(((k,v,p),),'absolute',BASE|dict(maximum=.01))[0])
    def test_old_issuance_stale(self):
        g,f,p,r,a,c,_=setup(23503,24,'sparse',.3,False);s=Search(g.issued,c);q=tuple(q for _,q,_,_ in panel(23503,f,p,a,8,False));victim=list(f)[0]
        d=g.commit(g.prepare(g.issued,tuple(Revoke(x)for x in r[victim])));self.assertTrue(all(x.status=='stale'for x in s.batch(q)))
        g.issue(g.build_candidate(d),d);self.assertTrue(all(z[0][5]!=victim for x in Search(g.issued,c).batch(q)for z in x.rows))
    def test_width_source_pin_and_cap(self):
        g,f,p,r,a,c,_=setup(23505,24,'mixed',.3,False);old=g.issued;root=old.source_seal;epoch=old.epoch;source=g.owner.dumps()
        x=admit_width(g,WidthPolicy('256'));self.assertFalse(old.current());self.assertEqual(g.issued.source_seal,root);self.assertEqual(g.issued.epoch,epoch);self.assertEqual(g.owner.dumps(),source);self.assertTrue(all(p.width==256 for p in g.issued.pages))
        old=g.issued;cap=g.combined_budget;g.combined_budget=1
        with self.assertRaises(ValueError):admit_width(g,WidthPolicy('512'))
        self.assertIs(g.issued,old);self.assertTrue(old.current());g.combined_budget=cap
        x=admit_width(g,WidthPolicy('512'));self.assertFalse(old.current());self.assertTrue(all(p.width==512 for p in g.issued.pages));self.assertEqual(g.issued.source_seal,root)
    def test_frozen_held_replay_guard(self):
        p=Path(__file__).parent
        for path in p.glob('held_*.json'):
            x=json.loads(path.read_text())
            for carrier in ('flat','geo'):
                for label,z in x['frozen'].items():
                    for m,v in z.items():self.assertEqual(metrics(x[carrier],m,v['params']),x['results'][carrier][label][m])
if __name__=='__main__':unittest.main()
