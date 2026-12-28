import unittest
from dataclasses import replace
import numpy as np
from contextual_topological_engrams import TopologyStore,image_copy,same
from adaptive_connectome_consolidation import FactorizedConnectomeStore,MotifConsensus,MotifWitness
from self_organizing_context import LifePolicy,LifeEvent
from recurrent_neurogenesis import Nomination
from test_contextual_topological_engrams import base


class ConsolidationTests(unittest.TestCase):
    def setup_stores(self):
        p=LifePolicy(slots=3)
        a=TopologyStore(base(),5,p);b=FactorizedConnectomeStore(base(),5,p)
        for s in (a,b):
            s.transfer(tuple(LifeEvent("admit",u,u) for u in (0,1,2)),{0:0,1:1,2:2})
        return a,b

    def test_share_identity_without_sharing_credit(self):
        a,b=self.setup_stores()
        x=a.materialize(0);x[0][5,0]=4;x[2][5,0]=1;x[1][5]=(.4,.6)
        x[3][5]=(.02,-.02);x[4][5]=(.02,.02)
        y=image_copy(x);y[1][5]=(.3,.7);y[3][5]=(-.03,.03);y[4][5]=(.03,.03)
        for s in (a,b):s.commit(0,x);s.commit(1,y)
        self.assertEqual(a.shared_rows,0);self.assertEqual(b.shared_structure_refs,1)
        self.assertGreater(b.shared_component_bytes,0);self.assertEqual(a.digest(),b.digest())
        self.assertTrue(same(b.materialize(0),x));self.assertTrue(same(b.materialize(1),y))
        # Compare to normalized compact row IDs, not inflated SHA index.
        self.assertLess(b.retained_bytes,a.numeric_bytes+16)
        p,i=b.portable_groups()
        self.assertEqual(len(p)+b.base_bytes+len(i),b.retained_bytes)
        x[0][5,0]=3;self.assertEqual(int(b.materialize(0)[0][5,0]),4)
        b.commit(0,b.base);a.commit(0,a.base)
        self.assertEqual(b.shared_structure_refs,0);self.assertEqual(a.digest(),b.digest())

    def test_quarantine_restore_is_exact(self):
        a,b=self.setup_stores()
        x=a.materialize(0);x[0][5,0]=4;x[2][5,0]=1
        for s in (a,b):
            s.commit(0,x)
            s.transfer((LifeEvent("retire",0,0),LifeEvent("admit",3,0)),{0:3,1:1,2:2})
            self.assertTrue(same(s.materialize(3),s.base))
            with self.assertRaises(ValueError):s.commit(0,x)
            s.transfer((LifeEvent("retire",3,0),LifeEvent("admit",0,0)),{0:0,1:1,2:2})
            self.assertTrue(same(s.materialize(0),x))
        self.assertEqual(a.digest(),b.digest())

    def test_consensus_requires_two_distinct_active_independent_witnesses(self):
        _,s=self.setup_stores();c=MotifConsensus()
        n=Nomination(0,4,0,0,0,"replace",1.,3,1.,2)
        w=MotifWitness(0,0,4,0,1,2,6,.1)
        x=s.materialize(0);x[0][5,0]=4;x[2][5,0]=1
        s.commit(0,x);s.commit(1,x)
        c.observe(w);c.observe(w)
        self.assertFalse(c.candidates(2,[n],s))
        c.observe(replace(w,uid=1))
        self.assertEqual(c.motifs(s),((0,4,(0,1)),))
        self.assertEqual(len(c.candidates(2,[n],s)[0][1]),2)
        self.assertFalse(c.candidates(0,[n],s))
        self.assertFalse(c.candidates(2,[replace(n,target=3)],s))
        # Old generation is not a transferable witness, even if target same.
        z=s.materialize(1);z[2][5,0]=2;s.commit(1,z)
        self.assertFalse(c.candidates(2,[n],s))
        c.observe(replace(w,uid=1,generation=2))
        self.assertTrue(c.candidates(2,[n],s))
        s.transfer((LifeEvent("retire",1,1),),{0:0,2:2})
        self.assertFalse(c.candidates(2,[n],s))
        s.transfer((LifeEvent("admit",1,1),),{0:0,1:1,2:2})
        self.assertTrue(c.candidates(2,[n],s))
        c.forget(0);self.assertFalse(c.candidates(2,[n],s))

    def test_invalid_witness_rejected(self):
        c=MotifConsensus();w=MotifWitness(0,0,4,0,1,2,6,.1)
        for x in (replace(w,generation=0),replace(w,validated_at=2),replace(w,mean_gain=-.1)):
            with self.assertRaises(ValueError):c.observe(x)
