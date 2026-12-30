import unittest
from dataclasses import replace
import numpy as np
from adaptive_connectome_consolidation import FactorizedConnectomeStore,MotifConsensus,MotifWitness
from evidence_adaptive_plasticity import CoverageWindow,EvidencePolicy,IndexedConnectomeStore,IndexedMotifConsensus
from self_organizing_context import LifePolicy,LifeEvent
from test_contextual_topological_engrams import base


class EvidenceTests(unittest.TestCase):
    def test_waits_until_two_real_opportunities_and_keeps_all(self):
        w=CoverageWindow(10,.08,2,EvidencePolicy(4,12))
        for i,c,p in [(11,-1,1.),(12,1.,.04),(13,0,1.),(14,1.,.2),(15,-1,1.)]:
            self.assertEqual(w.observe(i,c,p),"collecting")
        self.assertEqual(w.observe(16,1.,.5),"covered")
        self.assertEqual(w.hits,2);self.assertEqual([x.episode_id for x in w.samples],list(range(11,17)))
        self.assertEqual([x.opportunity for x in w.samples],[False,False,False,True,False,True])
        with self.assertRaises(ValueError):w.observe(17,1.,1.)

    def test_timeout_and_no_future_or_duplicate(self):
        w=CoverageWindow(10,.08,2,EvidencePolicy(4,4))
        with self.assertRaises(ValueError):w.observe(10,1.,1.)
        w.observe(11,1.,1.)
        with self.assertRaises(ValueError):w.observe(11,1.,1.)
        for i in (12,13,14):w.observe(i,-1.,1.)
        self.assertEqual(w.status,"coverage_timeout");self.assertEqual(w.hits,1)
        with self.assertRaises(ValueError):w.observe(15,1.,1.)

    def test_exact_index_and_live_witnesses_in_lifecycle(self):
        p=LifePolicy(slots=3)
        a=FactorizedConnectomeStore(base(),5,p);b=IndexedConnectomeStore(base(),5,p)
        c=MotifConsensus();d=IndexedMotifConsensus()
        act={0:0,1:1,2:2}
        for s in (a,b):s.transfer(tuple(LifeEvent("admit",u,u) for u in act),act)
        for u in (0,1,2):
            x=a.materialize(u);x[0][5,0]=4;x[2][5,0]=1;x[1][5]=(.3,.7)
            for s in (a,b):s.commit(u,x)
            w=MotifWitness(u,0,4,0,1,2,6,.1)
            c.observe(w);d.observe(w)
        def check():
            self.assertEqual(c.live(a),d.live(b));self.assertEqual(c.motifs(a),d.motifs(b))
            for u in b.occupants.values():
                t,w,g,_,_=a.materialize(u)
                for i in range(5):
                    for j in range(2):
                        self.assertEqual(b.contact(u,i,j),(int(t[5+i,j]),int(g[5+i,j]),float(w[5+i,j])))
        check()
        x=a.materialize(0);x[2][5,0]=2
        for s in (a,b):s.commit(0,x)
        check()
        for s in (a,b):s.transfer((LifeEvent("retire",1,1),),{0:0,2:2})
        check()
        for s in (a,b):s.transfer((LifeEvent("admit",1,1),),act)
        check()
        self.assertEqual(a.digest(),b.digest());self.assertEqual(a.retained_bytes,b.retained_bytes)
        with self.assertRaises(ValueError):b.contact(2,5,0)
